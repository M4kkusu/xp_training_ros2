"""
ros2 launch training_control control.launch.py
ros2 launch training_control control.launch.py spawn:=pickup gui:=false
"""

from ament_index_python.packages import get_package_share_path  # install/.../share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # path
    control_share = get_package_share_path('training_control')
    bringup_share = get_package_share_path('training_bringup')

    robot_xacro = str(control_share / 'urdf' / 'control_robot.urdf.xacro')
    sim_launch = str(bringup_share / 'launch' / 'sim.launch.py')

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(sim_launch),
        launch_arguments={
            'gui': LaunchConfiguration('gui'),
            'sensors': LaunchConfiguration('sensors'),
            'robot_xacro': robot_xacro,                 # cover default
            'spawn': LaunchConfiguration('spawn'),
            'seed': LaunchConfiguration('seed'),
            'bar_gap': LaunchConfiguration('bar_gap'),
            'run_directory': LaunchConfiguration('run_directory'),
        }.items(),
    )

    def spawner(controller_name):
        return Node(
            package='controller_manager',
            executable='spawner',
            arguments=[
                controller_name,
                '--controller-manager', '/controller_manager',
                '--controller-manager-timeout', '60',           # service waiting timeout 60 s
            ],
            output='screen',
        )

    # 错开加载 保证按顺序
    load_joint_states = TimerAction(period=5.0, actions=[spawner('joint_state_broadcaster')])
    load_base = TimerAction(period=8.0, actions=[spawner('diff_drive_controller')])
    load_arm = TimerAction(period=11.0, actions=[spawner('arm_controller')])

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false'],
                              description='launch gazebo gui'),
        DeclareLaunchArgument('sensors', default_value='false', choices=['true', 'false'],
                              description='sensors: camera, lidar'),
        DeclareLaunchArgument('spawn', default_value='start', choices=['start', 'pickup'],
                              description='spawnpoint'),
        DeclareLaunchArgument('seed', default_value='7'),            # defalut value in README.md
        DeclareLaunchArgument('bar_gap', default_value='1.0'),       # ditto, see sim.launch.py
        DeclareLaunchArgument('run_directory', default_value=''),
        LogInfo(msg='training_control'),
        sim,
        load_joint_states,
        load_base,
        load_arm,
    ])
