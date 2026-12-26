#!/usr/bin/env python3

"""
启动 ros2 launch training_control control.launch.py spawn:=pickup
拾取 ros2 run training_control pickup.py

拾取+释放 带参数 --release-after 3
"""

import argparse
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSDurabilityPolicy, QoSProfile

from control_msgs.action import FollowJointTrajectory
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectoryPoint

ARM_JOINTS = ['arm_1_joint', 'arm_2_joint', 'arm_3_joint', 'arm_4_joint']   # controller.yaml

"""
    arm_3_joint↘ ---- ↙arm_4_joint
 arm_2_joint↘ ／      ＼
              |          ◤ ←suction_tip
   arm_1_joint↑
"""
# All specified values are in the same order as the joint names in JointTrajectory.msg.

# Single DOF joint positions for each joint relative to their "0" position.
# The units depend on the specific joint type: radians for revolute or
# continuous joints, and meters for prismatic joints.
# RADIAN

# data got at pickup spawnpoint
APPROACH_POSE = [0.0, 0.83, -0.3, 1.05]
LIFTED_POSE = [0.0, 0.2, -0.1, 0.5]
PLACE_POSE = APPROACH_POSE  # place = reverse of pickup
INIT_POSE = [0.0, 0.0, 0.0, 0.0]


class PickUp(Node):
    def __init__(self):
        # self.declare_parameter('use_sim_time', True)  ParameterAlreadyDeclaredException
        super().__init__(
            'pickup',
            parameter_overrides=[Parameter('use_sim_time', value=True)],
        )

        self.arm_client = ActionClient(
            self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.suction_client = self.create_client(SetBool, '/suction/set')  # training_sim SuctionSystem
        self.sealed = False

        qos = QoSProfile(depth=1,
                         durability = QoSDurabilityPolicy.TRANSIENT_LOCAL   # persist the last
        )
        self.create_subscription(Bool, '/suction/sealed', self.on_sealed, qos)

    def on_sealed(self, msg):
        self.sealed = msg.data

    def wait(self, what, predicate, timeout=60.0):
        ddl = time.monotonic() + timeout   # not affected by system clock changes
        while not predicate():
            if time.monotonic() > ddl:
                raise RuntimeError(f'timeout waiting for {what}')
            rclpy.spin_once(self, timeout_sec=0.1)  # manually process callbacks
        self.get_logger().info(f'{what} ready')

    def move_arm(self, positions, seconds):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in positions]
        point.time_from_start = rclpy.duration.Duration(seconds=seconds).to_msg()
        goal.trajectory.points.append(point)

        self.wait('arm controller', self.arm_client.wait_for_server)
        future = self.arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        handle = future.result()
        if not handle.accepted:
            raise RuntimeError('arm goal rejected by controller')
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        code = result_future.result().result.error_code
        if code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise RuntimeError(f'arm goal failed with error_code={code}')
        self.get_logger().info(f'arm reached {positions}')

    def set_suction(self, enabled):
        self.wait('suction service', self.suction_client.wait_for_service)
        request = SetBool.Request()
        request.data = enabled
        future = self.suction_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        if not future.result().success:
            raise RuntimeError('suction service returned not success')
        self.get_logger().info(f'suction set to {enabled}')

    def wait_sealed(self, expected, timeout=10.0):
        ddl = time.monotonic() + timeout
        while self.sealed != expected:
            if time.monotonic() > ddl:
                raise RuntimeError(f'timeout waiting for /suction/sealed == {expected}')
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().info(f'/suction/sealed == {expected}')

    def reset(self):    # called if arguments --release or --release-after are specified, or if pickup fails
        if self.sealed: # if sealed, put back on the floor first
            try:
                self.move_arm(PLACE_POSE, 2.0)
            except Exception as e:
                self.get_logger().warn(f'could not lower block: {e}')

        try:    # release suction
            self.set_suction(False)
        except Exception as e:
            self.get_logger().warn(f'could not disable suction: {e}')

        try:    # arm return to the initial pose
            self.move_arm(INIT_POSE, 2.0)
            self.get_logger().info('arm returned initial pose')
        except Exception as e:
            self.get_logger().warn(f'could not move arm to initial pose: {e}')

    def run(self, release, release_after=None):
        if release is not None:
            self.reset()
            self.get_logger().info('release done')
        else:
            self.move_arm(APPROACH_POSE, 3.0)
            self.get_logger().info('approaching object')
            self.set_suction(True)
            self.get_logger().info('now waiting for sealed')
            self.wait_sealed(True)
            self.get_logger().info('suction sealed, now lifting')
            self.move_arm(LIFTED_POSE, 2.0)
            self.get_logger().info('block lifted')

            if release_after is not None:
                time.sleep(release_after)
                self.reset()


def main(argv=None):
    p = argparse.ArgumentParser(description='pickup')
    p.add_argument('--release', type=bool, default=False,
                        help='release if suction sealed')
    p.add_argument('--release-after', type=float, default=None,
                        help='release after pick up (s)')
    args = p.parse_args(argv)

    rclpy.init(args=[])
    node = PickUp()
    try:
        node.run(args.release, args.release_after)
    except Exception as e:
        node.get_logger().error(f'pickup failed: {e}')
        node.reset()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
