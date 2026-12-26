#!/usr/bin/env python3
"""Capture frames from the Gazebo RGB camera topic into a directory.

Run on WSL with ROS 2 sourced:
  python3 scripts/capture_camera.py --out data/real --count 30
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image


class Capture(Node):
    def __init__(self, out_dir, count, topic):
        super().__init__('capture_camera',
                         parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.count = count
        self.saved = 0
        self.create_subscription(Image, topic, self.on_image, 10)
        self.get_logger().info(f'waiting for {topic} ...')

    def on_image(self, msg):
        if self.saved >= self.count:
            return
        h, w = msg.height, msg.width
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
        frame = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else arr
        path = self.out_dir / f'real_{self.saved:04d}.jpg'
        cv2.imwrite(str(path), frame)
        self.saved += 1
        self.get_logger().info(f'saved {path} ({self.saved}/{self.count})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/real')
    ap.add_argument('--count', type=int, default=20)
    ap.add_argument('--topic', default='/training/camera/image')
    args = ap.parse_args()
    rclpy.init()
    node = Capture(args.out, args.count, args.topic)
    try:
        while node.saved < node.count:
            rclpy.spin_once(node, timeout_sec=0.5)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
