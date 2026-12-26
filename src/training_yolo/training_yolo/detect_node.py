#!/usr/bin/env python3
"""ROS 2 node: detect cargo labels in the Gazebo RGB camera image.

Backends:
  - ultralytics (YOLO .pt): used when available
  - OpenCV DNN (ONNX): zero-torch fallback for WSL, uses weights/best.onnx

Published topics:
  /training/yolo/detections    vision_msgs/Detection2DArray
  /training/yolo/summary       std_msgs/String (JSON: counts per label + best box)
  /training/yolo/debug_image   sensor_msgs/Image (annotated frame)
"""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

CLASSES = ['food', 'tool', 'instrument', 'medicine']


class YoloDetectNode(Node):
    def __init__(self):
        super().__init__('yolo_detect',
                         parameter_overrides=[Parameter('use_sim_time', value=True)])
        for name, default in (
            ('image_topic', '/training/camera/image'),
            ('weights', ''),
            ('backend', 'auto'),
            ('device', 'auto'),       # auto | cuda:0 | cpu
            ('conf', 0.35),
            ('iou', 0.45),
            ('imgsz', 640),
            ('publish_debug', True),
            ('log_detections', True),
        ):
            self.declare_parameter(name, default)

        self.image_topic = self.get_parameter('image_topic').value
        self.conf = float(self.get_parameter('conf').value)
        self.iou = float(self.get_parameter('iou').value)
        self.imgsz = int(self.get_parameter('imgsz').value)
        self.publish_debug = bool(self.get_parameter('publish_debug').value)
        self.log_detections = bool(self.get_parameter('log_detections').value)
        weights = self.get_parameter('weights').value or self.default_weights()
        backend = self.get_parameter('backend').value
        self.device = self.get_parameter('device').value
        self.device_resolved = 'cpu'

        self.model = None
        self.onnx_net = None
        self.backend = None
        self._init_backend(backend, weights)

        self.create_subscription(Image, self.image_topic, self.on_image, 10)
        self.det_pub = self.create_publisher(Detection2DArray, '/training/yolo/detections', 10)
        self.sum_pub = self.create_publisher(String, '/training/yolo/summary', 10)
        self.debug_pub = self.create_publisher(Image, '/training/yolo/debug_image', 10)
        self.get_logger().info(
            f'ready: topic={self.image_topic} backend={self.backend} '
            f'device={self.device_resolved} weights={weights}')

    @staticmethod
    def default_weights():
        from ament_index_python.packages import get_package_share_path
        share = get_package_share_path('training_yolo') / 'weights'
        for name in ('best.pt', 'best.onnx'):
            p = share / name
            if p.is_file():
                return str(p)
        return str(share / 'best.onnx')

    def _init_backend(self, backend, weights):
        if backend in ('auto', 'ultralytics'):
            try:
                from ultralytics import YOLO
                self.model = YOLO(weights)
                if self.device == 'auto':
                    try:
                        import torch
                        dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
                    except Exception:
                        dev = 'cpu'
                else:
                    dev = str(self.device)
                self.model.to(dev)
                self.device_resolved = dev
                self.backend = 'ultralytics'
                return
            except Exception as e:
                if backend == 'ultralytics':
                    raise
                self.get_logger().warn(f'ultralytics unavailable ({e}); falling back to ONNX')
        if not Path(weights).is_file():
            raise FileNotFoundError(f'weights not found: {weights}')
        self.onnx_net = cv2.dnn.readNetFromONNX(weights)
        self.backend = 'onnx'

    @staticmethod
    def to_cv2(msg):
        """Convert sensor_msgs/Image (rgb8 / bgr8) to a BGR numpy array."""
        try:
            from cv_bridge import CvBridge
            return CvBridge().imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            h, w = msg.height, msg.width
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
            if msg.encoding == 'rgb8':
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            return arr.copy()

    def infer_ultralytics(self, frame):
        res = self.model.predict(frame, conf=self.conf, iou=self.iou,
                                 imgsz=self.imgsz, device=self.device_resolved,
                                 verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            out.append((int(b.cls[0]), float(b.conf[0]), x1, y1, x2, y2))
        return out

    def infer_onnx(self, frame):
        """YOLOv8/26 ONNX output: [1, 4+nc, N] or [1, N, 4+nc] (cx,cy,w,h,cls...)."""
        net = self.onnx_net
        size = self.imgsz
        scale = min(size / frame.shape[1], size / frame.shape[0])
        nw, nh = int(frame.shape[1] * scale), int(frame.shape[0] * scale)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        dx, dy = (size - nw) // 2, (size - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (size, size), swapRB=True, crop=False)
        net.setInput(blob)
        raw = net.forward()
        pred = raw[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T                      # -> [N, 4+nc]
        boxes, scores, class_ids = [], [], []
        for row in pred:
            cx, cy, w, h = row[:4]
            cls_scores = row[4:]
            cid = int(np.argmax(cls_scores))
            score = float(cls_scores[cid])
            if score < self.conf:
                continue
            x1 = (cx - w / 2 - dx) / scale
            y1 = (cy - h / 2 - dy) / scale
            x2 = (cx + w / 2 - dx) / scale
            y2 = (cy + h / 2 - dy) / scale
            boxes.append([max(0.0, x1), max(0.0, y1), max(0.0, x2 - x1), max(0.0, y2 - y1)])
            scores.append(score)
            class_ids.append(cid)
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf, self.iou)
        if len(keep) == 0:
            return []
        keep = np.asarray(keep).reshape(-1)
        return [(class_ids[i], scores[i], boxes[i][0], boxes[i][1],
                 boxes[i][0] + boxes[i][2], boxes[i][1] + boxes[i][3]) for i in keep]

    def on_image(self, msg):
        frame = self.to_cv2(msg)
        t0 = time.perf_counter()
        dets = self.infer_ultralytics(frame) if self.backend == 'ultralytics' else self.infer_onnx(frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        out = Detection2DArray()
        out.header = msg.header
        counts = {}
        best = None
        colors = [(60, 200, 60), (110, 110, 110), (200, 130, 40), (50, 50, 210)]
        for cid, score, x1, y1, x2, y2 in dets:
            label = CLASSES[cid] if cid < len(CLASSES) else str(cid)
            counts[label] = counts.get(label, 0) + 1
            area = (x2 - x1) * (y2 - y1)
            if best is None or area > best['area']:
                best = {'label': label, 'conf': round(score, 3), 'area': area,
                        'bbox': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]}
            d = Detection2D()
            d.bbox.center.position.x = (x1 + x2) / 2
            d.bbox.center.position.y = (y1 + y2) / 2
            d.bbox.size_x = x2 - x1
            d.bbox.size_y = y2 - y1
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = label
            hyp.hypothesis.score = score
            d.results.append(hyp)
            out.detections.append(d)
            if self.publish_debug:
                c = colors[cid % len(colors)]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
                cv2.putText(frame, f'{label} {score:.2f}', (int(x1), max(15, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        self.det_pub.publish(out)
        summary = {'counts': counts, 'best': best, 'backend': self.backend,
                   'device': self.device_resolved, 'infer_ms': round(infer_ms, 1),
                   'num_detections': len(dets)}
        self.sum_pub.publish(String(data=json.dumps(summary, ensure_ascii=False)))
        if self.publish_debug:
            dbg = Image()
            dbg.header = msg.header
            dbg.height, dbg.width = frame.shape[:2]
            dbg.encoding = 'bgr8'
            dbg.is_bigendian = 0
            dbg.step = frame.shape[1] * 3
            dbg.data = frame.tobytes()
            self.debug_pub.publish(dbg)
        if self.log_detections:
            self.get_logger().info(f'detections={len(dets)} {counts}')


def main():
    rclpy.init()
    node = YoloDetectNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
