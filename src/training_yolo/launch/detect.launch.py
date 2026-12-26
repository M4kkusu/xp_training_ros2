"""Launch the YOLO cargo detection node and optional real-time visualizer.

Start Gazebo with sensors first:
  ros2 launch training_control control.launch.py sensors:=true
Then:
  ros2 launch training_yolo detect.launch.py
Open http://127.0.0.1:8080 in a Windows browser for the live annotated view.
"""

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_path('training_yolo')
    cfg = share / 'config' / 'detection.yaml'
    cfg_vis = share / 'config' / 'visualization.yaml'
    visualize = LaunchConfiguration('visualize')
    http_port = LaunchConfiguration('http_port')

    return LaunchDescription([
        DeclareLaunchArgument('visualize', default_value='true',
                              description='Start the visualization / Web MJPEG node'),
        DeclareLaunchArgument('http_port', default_value='8080',
                              description='HTTP port for the live MJPEG preview'),
        Node(
            package='training_yolo',
            executable='detect_node',
            name='yolo_detect',
            parameters=[cfg, {'use_sim_time': True}],
            output='screen',
        ),
        Node(
            package='training_yolo',
            executable='visualize_node',
            name='yolo_visualize',
            parameters=[cfg_vis, {'use_sim_time': True}, {'http_port': http_port}],
            condition=IfCondition(visualize),
            output='screen',
        ),
    ])
