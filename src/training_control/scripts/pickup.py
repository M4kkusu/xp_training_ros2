#!/usr/bin/env python3

"""
启动 ros2 launch training_control control.launch.py spawn:=pickup
拾取 ros2 run training_control pickup.py

拾取+释放 带参数 --release-after 3

指定方块 ros2 run training_control pickup.py --block 1.3,0.5
传入 Gazebo 内车的真实位置（自动校准原点并算朝向）ros2 run training_control pickup.py --gazebo 0.938,0.223
也可带真实朝向 ros2 run training_control pickup.py --gazebo 0.938,0.223,0.653
手动指定朝向 ros2 run training_control pickup.py --yaw 0.653
8 个 storage 方块坐标：x=1.3 或 2.3，y=1.5 / 0.5 / -0.5 / -1.5
默认自动选择离车最近的 storage 方块；需要手动把车停到方块前约 0.445 m 处。
"""

import argparse
import time
import math
import yaml

from ament_index_python.packages import get_package_share_path

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSDurabilityPolicy, QoSProfile

from control_msgs.action import FollowJointTrajectory
# from geometry_msgs.msg import TwistStamped  # 自动泊车兜底用（已注释）
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectoryPoint

from nav_msgs.msg import Odometry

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

# data got at pickup spawnpoint (reference only; approach is solved dynamically)
APPROACH_POSE_ORI = [0.0, 0.84, -0.3, 1.04]
# Lift with arm_1 held at the approach yaw, so a slanted pickup does not swing the block sideways.
LIFTED_ARM = [0.2, -0.1, 0.5]
INIT_POSE = [0.0, 0.0, 0.0, 0.0]
STANDOFF = 0.445          # 车中心到方块中心的目标距离，对应 rho=0.218，在臂展内


class PickUp(Node):
    def __init__(self, block_arg=None, spawn_arg=None, yaw_arg=None, gazebo_arg=None):
        # self.declare_parameter('use_sim_time', True)  ParameterAlreadyDeclaredException
        super().__init__(
            'pickup',
            parameter_overrides=[Parameter('use_sim_time', value=True)],
        )

        self.arm_client = ActionClient(
            self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.suction_client = self.create_client(SetBool, '/suction/set')  # training_sim SuctionSystem
        self.sealed = False
        self.sealed_received = False

        qos = QoSProfile(depth=1,
                         durability = QoSDurabilityPolicy.TRANSIENT_LOCAL   # persist the last
        )
        self.create_subscription(Bool, '/suction/sealed', self.on_sealed, qos)
        try:
            self.wait('/suction/sealed topic', lambda: self.sealed_received, timeout=5.0)
        except RuntimeError:
            self.get_logger().warn('timeout waiting for /suction/sealed topic, assuming not sealed')

        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self._odom_received = False
        self.create_subscription(Odometry, '/diff_drive_controller/odom', self.on_odom, 10)
        # 自动泊车兜底用
        # self.cmd_pub = self.create_publisher(
        #     TwistStamped, '/diff_drive_controller/cmd_vel', 10)

        # /diff_drive_controller/odom starts at (0, 0) relative to the spawn pose,
        # so the world pose is spawn origin + odom displacement.
        cfg = yaml.safe_load(
            (get_package_share_path('training_sim') / 'config' / 'field.yaml').read_text()
        )
        self.blocks = [(x, y) for x in cfg['storage_rows'] for y in cfg['storage_columns']]
        if block_arg:
            self.block_x, self.block_y = (float(v) for v in block_arg.split(','))
            self.fixed_block = True
        else:
            self.block_x, self.block_y = self.blocks[0]
            self.fixed_block = False
        if spawn_arg:
            self.spawn_x, self.spawn_y = (float(v) for v in spawn_arg.split(','))
        else:
            self.spawn_x = cfg['storage_rows'][0] - STANDOFF  # sim.launch.py spawn:=pickup
            self.spawn_y = cfg['storage_columns'][1]
        
        if gazebo_arg:  # for test
            vals = [float(v) for v in gazebo_arg.split(',')]
            if len(vals) not in (2, 3):
                raise ValueError('--gazebo expects x,y or x,y,yaw')
            self.gazebo_xy = (vals[0], vals[1])
            self.gazebo_yaw = vals[2] if len(vals) == 3 else None
        else:
            self.gazebo_xy = None
            self.gazebo_yaw = None

        self.yaw_override = float(yaw_arg) if yaw_arg is not None else None
        self.get_logger().info(f'spawn origin=({self.spawn_x:.3f},{self.spawn_y:.3f})')
        if self.gazebo_xy is not None:
            self.get_logger().info(
                f'gazebo pose=({self.gazebo_xy[0]:.3f},{self.gazebo_xy[1]:.3f})'
                + (f' yaw={self.gazebo_yaw:.3f}' if self.gazebo_yaw is not None else ''))
        if self.yaw_override is not None:
            self.get_logger().info(f'yaw override={self.yaw_override:.3f} rad')
        self.place_pose = None


    def on_sealed(self, msg):
        self.sealed = msg.data
        self.sealed_received = True

    def on_odom(self, msg):
        self.odom_x = msg.pose.pose.position.x
        self.odom_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.odom_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        self._odom_received = True

    def robot_world_pose(self):
        """Convert odom displacement (origin at spawn) into world coordinates."""
        return self.spawn_x + self.odom_x, self.spawn_y + self.odom_y

    def robot_yaw(self):
        """odom 航向有漂移时可用 --yaw 或 --gazebo 覆盖。"""
        return self.odom_yaw if self.yaw_override is None else self.yaw_override

    def calibrate_from_gazebo(self):
        """用 Gazebo 真实位置校准 odom 原点，使 robot_world_pose() 与真实位置一致。"""
        if self.gazebo_xy is None:
            return
        gx, gy = self.gazebo_xy
        self.spawn_x = gx - self.odom_x
        self.spawn_y = gy - self.odom_y
        self.get_logger().info(
            f'calibrated origin=({self.spawn_x:.3f},{self.spawn_y:.3f}) '
            f'from gazebo=({gx:.3f},{gy:.3f}) odom=({self.odom_x:.3f},{self.odom_y:.3f})')

    def apply_gazebo_yaw(self):
        """未显式指定 --yaw 时，用 Gazebo 真实朝向或「车→块」连线方向自动算 yaw。"""
        if self.yaw_override is not None:
            return
        if self.gazebo_yaw is not None:
            self.yaw_override = self.gazebo_yaw
        elif self.gazebo_xy is not None:
            rx, ry = self.robot_world_pose()
            self.yaw_override = math.atan2(self.block_y - ry, self.block_x - rx)
        else:
            return
        self.get_logger().info(f'auto yaw={self.yaw_override:.3f} rad')

    def wait_for_odom(self):
        self.wait('first /diff_drive_controller/odom', lambda: self._odom_received, timeout=10.0)

    def choose_block(self):
        """默认选离车最近的 storage 方块；--block 指定的保持不变。"""
        if self.fixed_block:
            return
        rx, ry = self.robot_world_pose()
        self.block_x, self.block_y = min(
            self.blocks, key=lambda b: math.hypot(b[0] - rx, b[1] - ry))
        dists = ', '.join(
            f'({bx:.1f},{by:.1f})={math.hypot(bx - rx, by - ry):.2f}'
            for bx, by in self.blocks)
        self.get_logger().info(
            f'odom=({self.odom_x:.3f},{self.odom_y:.3f}) world=({rx:.3f},{ry:.3f}) '
            f'odom_yaw={self.odom_yaw:.3f} use_yaw={self.robot_yaw():.3f}')
        self.get_logger().info(f'block dists: {dists}')
        self.get_logger().info(
            f'target block=({self.block_x:.3f},{self.block_y:.3f}), '
            f'dist={math.hypot(self.block_x - rx, self.block_y - ry):.3f}')

    # ===== 自动泊车兜底=====
    # def stop(self):
    #     msg = TwistStamped()
    #     msg.header.stamp = self.get_clock().now().to_msg()
    #     self.cmd_pub.publish(msg)
    #
    # def approach_block(self, timeout=45.0):
    #     """闭环把车停到方块正前方 STANDOFF 米（太近会自动倒车），使臂必在可达范围内。"""
    #     ddl = time.monotonic() + timeout
    #     while True:
    #         rclpy.spin_once(self, timeout_sec=0.05)
    #         rx, ry = self.robot_world_pose()
    #         yaw = self.odom_yaw
    #         heading = math.atan2(self.block_y - ry, self.block_x - rx)
    #         dist = math.hypot(self.block_x - rx, self.block_y - ry)
    #         radial_err = dist - STANDOFF
    #         yaw_err = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
    #         if abs(radial_err) < 0.02 and abs(yaw_err) < 0.06:
    #             self.stop()
    #             self.get_logger().info(f'auto approach done: dist={dist:.3f} yaw={yaw:.3f}')
    #             return
    #         if time.monotonic() > ddl:
    #             self.stop()
    #             raise RuntimeError(
    #                 f'auto approach timeout: robot=({rx:.3f},{ry:.3f}) '
    #                 f'block=({self.block_x:.3f},{self.block_y:.3f}) '
    #                 f'dist={dist:.3f} yaw_err={yaw_err:.3f}')
    #         msg = TwistStamped()
    #         msg.header.stamp = self.get_clock().now().to_msg()
    #         if abs(yaw_err) > 0.25:
    #             msg.twist.angular.z = max(-0.6, min(0.6, 1.5 * yaw_err))
    #             msg.twist.linear.x = 0.0
    #         else:
    #             msg.twist.angular.z = max(-0.6, min(0.6, 2.0 * yaw_err))
    #             speed = (0.6 * radial_err if abs(yaw_err) <= 0.12
    #                      else math.copysign(0.05, radial_err))
    #             msg.twist.linear.x = max(-0.15, min(0.15, speed))
    #         self.cmd_pub.publish(msg)

    def wait(self, what, predicate, timeout=60.0):
        ddl = time.monotonic() + timeout   # not affected by system clock changes
        while not predicate():
            if time.monotonic() > ddl:
                raise RuntimeError(f'timeout waiting for {what}')
            rclpy.spin_once(self, timeout_sec=0.1)  # manually process callbacks
        self.get_logger().info(f'{what} ready')

    def solve_approach(self, robot_x, robot_y, yaw, block_x, block_y):
        """给定车与物资块的世界位姿，返回 [arm_1, arm_2, arm_3, arm_4] (rad)。"""
        wx, wy = block_x - robot_x, block_y - robot_y
        dx =  wx * math.cos(yaw) + wy * math.sin(yaw)   # 块在 base_footprint 系
        dy = -wx * math.sin(yaw) + wy * math.cos(yaw)
        t1 = math.atan2(dy, dx - 0.227)                 # arm_1 绕 Z 回转中心 x=0.227
        rho = math.hypot(dx - 0.227, dy)                # 臂平面内相对肩的水平距离
        V = 0.206 - 0.3195                              # 目标 tip 高度 - 肩高度
        L = 0.124                                       # 小臂长度
        best = None
        for i in range(-1500, 1501):
            a = i / 1000.0                              # theta2
            C = rho - 0.024 * math.cos(a) - 0.128 * math.sin(a)   # = L cos b
            S = V + 0.12 + 0.024 * math.sin(a) - 0.128 * math.cos(a)  # = -L sin b
            err = abs(C * C + S * S - L * L)
            b = math.atan2(-S, C)
            t2, t3, t4 = a, b - a, math.pi / 2 - b      # 累计角 = pi/2 -> 吸盘朝下
            if not (-1.5 <= t2 <= 1.5 and -1.5 <= t3 <= 1.4 and -1.7 <= t4 <= 1.97):
                continue
            if best is None or err < best[0]:
                best = (err, [t1, t2, t3, t4])
        if best is None or best[0] > 1e-4:
            min_err = best[0] if best is not None else float('nan')
            raise RuntimeError(
                f'no reachable approach pose: robot=({robot_x:.3f},{robot_y:.3f},'
                f'yaw={yaw:.3f}) block=({block_x:.3f},{block_y:.3f}) '
                f'dist={math.hypot(wx, wy):.3f} base=({dx:.3f},{dy:.3f}) '
                f'heading={math.atan2(wy, wx):.3f} rho={rho:.3f} (need 0.045..0.254) '
                f'V={V:.3f} min_err={min_err:.3e}'
            )
        return best[1]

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
                place_pose = self.place_pose
                if place_pose is None:
                    self.wait_for_odom()
                    rx, ry = self.robot_world_pose()
                    place_pose = self.solve_approach(
                        rx, ry, self.robot_yaw(), self.block_x, self.block_y)
                    # 自动泊车兜底
                    # try:
                    #     place_pose = self.solve_approach(
                    #         rx, ry, self.odom_yaw, self.block_x, self.block_y)
                    # except RuntimeError:
                    #     self.approach_block()
                    #     rx, ry = self.robot_world_pose()
                    #     place_pose = self.solve_approach(
                    #         rx, ry, self.odom_yaw, self.block_x, self.block_y)
                self.get_logger().info('suction sealed, now lowering')
                self.move_arm(place_pose, 2.0)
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
        self.wait_for_odom()
        self.calibrate_from_gazebo()
        self.choose_block()
        self.apply_gazebo_yaw()
        if release:
            self.reset()
            self.get_logger().info('release done')
        else:
            rx, ry = self.robot_world_pose()
            self.get_logger().info(
                f'odom=({self.odom_x:.3f},{self.odom_y:.3f}) '
                f'world=({rx:.3f},{ry:.3f}) odom_yaw={self.odom_yaw:.3f} '
                f'use_yaw={self.robot_yaw():.3f} block=({self.block_x:.3f},{self.block_y:.3f})'
            )
            pose = self.solve_approach(rx, ry, self.robot_yaw(), self.block_x, self.block_y)
            # 自动泊车兜底
            # try:
            #     pose = self.solve_approach(rx, ry, self.odom_yaw, self.block_x, self.block_y)
            # except RuntimeError as e:
            #     self.get_logger().warn(f'pose unreachable ({e}); auto approaching')
            #     self.approach_block()
            #     rx, ry = self.robot_world_pose()
            #     pose = self.solve_approach(rx, ry, self.odom_yaw, self.block_x, self.block_y)
            self.place_pose = pose

            self.move_arm(pose, 3.0)
            self.get_logger().info('approaching object')
            self.set_suction(True)
            self.get_logger().info('now waiting for sealed')
            self.wait_sealed(True)
            self.get_logger().info('suction sealed, now lifting')
            self.move_arm([pose[0]] + LIFTED_ARM, 2.0)
            self.get_logger().info('block lifted')

            if release_after is not None:
                time.sleep(release_after)
                self.reset()


def main(argv=None):
    p = argparse.ArgumentParser(description='pickup')
    p.add_argument('--release', action='store_true',
                        help='release if suction sealed')
    p.add_argument('--release-after', type=float, default=None,
                        help='release after pick up (s)')
    p.add_argument('--block', default=None,
                        help='target block world x,y (default: nearest storage block)')
    p.add_argument('--spawn', default=None,
                        help='robot spawn world x,y (default: pickup spawn 0.855,0.5)')
    p.add_argument('--yaw', type=float, default=None,
                        help='override robot heading in rad when odom yaw drifts')
    p.add_argument('--gazebo', default=None,
                        help='true robot pose in Gazebo: x,y or x,y,yaw (auto-calibrates odom & yaw)')
    args = p.parse_args(argv)

    rclpy.init(args=[])
    node = PickUp(args.block, args.spawn, args.yaw, args.gazebo)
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
