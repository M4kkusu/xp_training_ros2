#!/usr/bin/env python3
"""ROS 2 visualizer for YOLO cargo detections.

Subscribes to the Gazebo camera image and /training/yolo/detections, matches
each detection result to its corresponding camera frame by timestamp, draws
class-colored boxes with label + confidence plus a live statistics HUD
(FPS, detection rate, inference time, device, class counts, end-to-end latency), then:
  - publishes /training/yolo/visualization (sensor_msgs/Image, bgr8)
  - serves an HTTP MJPEG stream at http://127.0.0.1:8080 for a Windows browser

This node never runs inference itself; it consumes the detector output.
"""

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

CLASSES = ['food', 'tool', 'instrument', 'medicine']
COLORS = {
    'food': (60, 200, 60),
    'tool': (160, 160, 160),
    'instrument': (40, 150, 230),
    'medicine': (210, 90, 50),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


class YoloVisualizeNode(Node):
    def __init__(self):
        super().__init__('yolo_visualize',
                         parameter_overrides=[Parameter('use_sim_time', value=True)])
        for name, default in (
            ('image_topic', '/training/camera/image'),
            ('detections_topic', '/training/yolo/detections'),
            ('summary_topic', '/training/yolo/summary'),
            ('out_topic', '/training/yolo/visualization'),
            ('http_enabled', True),
            ('http_host', '127.0.0.1'),
            ('http_port', 8080),
            ('jpeg_quality', 85),
            ('window_sec', 1.0),
            ('show_legend', True),
        ):
            self.declare_parameter(name, default)

        self.image_topic = self.get_parameter('image_topic').value
        self.detections_topic = self.get_parameter('detections_topic').value
        self.summary_topic = self.get_parameter('summary_topic').value
        self.out_topic = self.get_parameter('out_topic').value
        self.http_enabled = bool(self.get_parameter('http_enabled').value)
        self.http_host = str(self.get_parameter('http_host').value)
        self.http_port = int(self.get_parameter('http_port').value)
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        self.window_sec = max(0.2, float(self.get_parameter('window_sec').value))
        self.show_legend = bool(self.get_parameter('show_legend').value)

        self._cv_bridge = None
        self._frame_cache = deque(maxlen=60)   # (stamp_ns, frame, header, frame_id)
        self._pending_dets = None              # (stamp_ns, dets) before first frame cached
        self._summary = {}
        self._frame_times = deque()
        self._det_times = deque()
        self._frame_id = 0
        self._jpeg = b''
        self._status = {}
        self._frame_event = threading.Event()
        self._http_server = None

        self.create_subscription(Image, self.image_topic, self.on_image, 10)
        self.create_subscription(Detection2DArray, self.detections_topic, self.on_detections, 10)
        self.create_subscription(String, self.summary_topic, self.on_summary, 10)
        self.out_pub = self.create_publisher(Image, self.out_topic, 10)

        if self.http_enabled:
            self._start_http()
        self.get_logger().info(
            f'ready: image={self.image_topic} detections={self.detections_topic} '
            f'out={self.out_topic} http='
            f'{"http://" + self.http_host + ":" + str(self.http_port) if self.http_enabled else "off"}')

    # ---------- ROS callbacks ----------

    def on_image(self, msg):
        ts = stamp_ns(msg.header)
        frame = self.to_cv2(msg)
        self._frame_id += 1
        self._frame_times.append(time.monotonic())
        self._frame_cache.append((ts, frame, msg.header, self._frame_id))

        if self._pending_dets is not None:
            det_ts, dets = self._pending_dets
            self._pending_dets = None
            self.render_and_publish(det_ts, frame, msg.header, self._frame_id, dets)

    def on_detections(self, msg):
        self._det_times.append(time.monotonic())
        ts = stamp_ns(msg.header)
        dets = []
        for d in msg.detections:
            if not d.results:
                continue
            hyp = d.results[0].hypothesis
            label = hyp.class_id
            score = float(hyp.score)
            cx, cy = float(d.bbox.center.position.x), float(d.bbox.center.position.y)
            w, h = float(d.bbox.size_x), float(d.bbox.size_y)
            dets.append((label, score, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))

        # Detection is usually a few hundred ms behind the camera stream;
        # find the cached camera frame that belongs to this detection.
        best = None
        for item in self._frame_cache:
            diff = abs(item[0] - ts)
            if best is None or diff < best[0]:
                best = (diff, item)
        if best is not None and best[0] <= 2_000_000_000:
            _, (_, frame, header, frame_id) = best
            self.render_and_publish(ts, frame.copy(), header, frame_id, dets)
        else:
            self._pending_dets = (ts, dets)

    def on_summary(self, msg):
        try:
            self._summary = json.loads(msg.data)
        except (ValueError, TypeError):
            pass

    def render_and_publish(self, det_ts, frame, header, frame_id, dets):
        fps, det_hz, latency_ms = self._stats(det_ts)
        counts = {}
        confs = []
        for label, score, *_ in dets:
            counts[label] = counts.get(label, 0) + 1
            confs.append(score)
        summary = self._summary
        status = {
            'fps': round(fps, 1),
            'det_hz': round(det_hz, 1),
            'infer_ms': summary.get('infer_ms'),
            'device': summary.get('device', 'unknown'),
            'backend': summary.get('backend', 'unknown'),
            'counts': counts,
            'num_detections': len(dets),
            'avg_conf': round(sum(confs) / len(confs), 3) if confs else 0.0,
            'latency_ms': round(latency_ms, 1),
            'frame_id': frame_id,
            'http_url': f'http://{self.http_host}:{self.http_port}',
        }
        self._status = status

        vis = self.render(frame, dets, status)
        self.out_pub.publish(self.from_cv2(vis, header))

        ok, jpg = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if ok:
            self._jpeg = jpg.tobytes()
            self._frame_event.set()

    def _stats(self, det_ts):
        cutoff = time.monotonic() - self.window_sec
        while self._frame_times and self._frame_times[0] < cutoff:
            self._frame_times.popleft()
        while self._det_times and self._det_times[0] < cutoff:
            self._det_times.popleft()
        fps = len(self._frame_times) / self.window_sec
        det_hz = len(self._det_times) / self.window_sec
        latency_ms = max(0.0, (self.get_clock().now().nanoseconds - det_ts) / 1e6)
        return fps, det_hz, latency_ms

    # ---------- rendering ----------

    def to_cv2(self, msg):
        if self._cv_bridge is None:
            from cv_bridge import CvBridge
            self._cv_bridge = CvBridge()
        return self._cv_bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def from_cv2(self, frame, header):
        out = Image()
        out.header = header
        out.height, out.width = frame.shape[:2]
        out.encoding = 'bgr8'
        out.is_bigendian = 0
        out.step = frame.shape[1] * 3
        out.data = frame.tobytes()
        return out

    def render(self, frame, dets, status):
        h, w = frame.shape[:2]
        bar_h = 56

        # Boxes and labels
        for label, score, x1, y1, x2, y2 in dets:
            color = COLORS.get(label, (60, 200, 60))
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f'{label} {score:.2f}'
            (tw, th), _ = cv2.getTextSize(text, FONT, 0.45, 1)
            lx1 = max(0, x1)
            ly1 = y1 - th - 10 if y1 - th - 10 >= bar_h else min(y1 + 2, h - th - 10)
            lx2, ly2 = min(w, lx1 + tw + 12), ly1 + th + 8
            cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (20, 22, 28), -1)
            cv2.rectangle(frame, (lx1, ly1), (lx1 + 3, ly2), color, -1)
            cv2.putText(frame, text, (lx1 + 7, ly2 - 5), FONT, 0.45,
                        (245, 245, 245), 1, cv2.LINE_AA)

        # Semi-transparent top HUD
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (16, 18, 24), -1)
        frame = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0)
        infer = status['infer_ms']
        infer_str = f'{infer:.1f}' if infer is not None else '--'
        line1 = (f'FPS {status["fps"]:.1f} | Det {status["det_hz"]:.1f} Hz | '
                 f'Infer {infer_str} ms | Latency {status["latency_ms"]:.0f} ms')
        line2 = (f'Device {status["device"]} | Frame #{status["frame_id"]} | '
                 f'Objects {status["num_detections"]} | '
                 f'Counts {status["counts"] or "none"}')
        cv2.putText(frame, line1, (10, 21), FONT, 0.45, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(frame, line2, (10, 44), FONT, 0.43, (180, 205, 230), 1, cv2.LINE_AA)

        # Class legend at bottom
        if self.show_legend:
            leg_h = 22
            ov = frame.copy()
            cv2.rectangle(ov, (0, h - leg_h), (w, h), (16, 18, 24), -1)
            frame = cv2.addWeighted(ov, 0.72, frame, 0.28, 0)
            x = 10
            for cls in CLASSES:
                c = COLORS[cls]
                cv2.rectangle(frame, (x, h - 16), (x + 10, h - 6), c, -1)
                cv2.putText(frame, cls, (x + 14, h - 6), FONT, 0.38,
                            (225, 230, 235), 1, cv2.LINE_AA)
                x += 14 + len(cls) * 8 + 16
        return frame

    # ---------- HTTP MJPEG ----------

    def _start_http(self):
        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path.startswith('/stream'):
                    self.send_response(200)
                    self.send_header('Content-Type',
                                     'multipart/x-mixed-replace; boundary=frame')
                    self.send_header('Cache-Control', 'no-store, no-cache')
                    self.end_headers()
                    try:
                        while True:
                            node._frame_event.wait(timeout=1.0)
                            node._frame_event.clear()
                            data = node._jpeg
                            if not data:
                                continue
                            self.wfile.write(b'--frame\r\n')
                            self.wfile.write(b'Content-Type: image/jpeg\r\n')
                            self.wfile.write(
                                f'Content-Length: {len(data)}\r\n\r\n'.encode('ascii'))
                            self.wfile.write(data)
                            self.wfile.write(b'\r\n')
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return

                if self.path.startswith('/status'):
                    body = json.dumps(node._status, ensure_ascii=False).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path.startswith('/frame.jpg'):
                    data = node._jpeg
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                html = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>YOLO26n 实时检测</title>
<style>
body{margin:0;background:#11141a;color:#e8edf2;font-family:system-ui,sans-serif}
header{padding:10px 16px;background:#1a1f28;border-bottom:1px solid #2b323d}
h1{font-size:16px;margin:0 0 4px}
#stats{font-size:12px;color:#9fb3c8;font-family:monospace}
main{padding:12px;display:flex;justify-content:center}
img{max-width:100%;border:1px solid #2b323d;border-radius:6px;background:#000}
</style></head><body>
<header><h1>YOLO26n 物资块实时检测 · Gazebo 相机</h1><div id="stats">等待数据...</div></header>
<main><img src="/stream" alt="detection stream"></main>
<script>
setInterval(async()=>{try{const s=await (await fetch('/status')).json();
document.getElementById('stats').textContent=
`FPS ${s.fps} | Det ${s.det_hz} Hz | Infer ${s.infer_ms ?? '--'} ms | `+
`Latency ${s.latency_ms} ms | Device ${s.device} | Frame #${s.frame_id} | `+
`Counts ${JSON.stringify(s.counts)} | AvgConf ${s.avg_conf}`;
}catch(e){}},500);
</script></body></html>""".encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(html)))
                self.end_headers()
                self.wfile.write(html)

        self._http_server = ThreadingHTTPServer((self.http_host, self.http_port), Handler)
        self._http_server.daemon_threads = True
        t = threading.Thread(target=self._http_server.serve_forever, daemon=True)
        t.start()

    def destroy_node(self):
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
        super().destroy_node()


def main():
    rclpy.init()
    node = YoloVisualizeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
