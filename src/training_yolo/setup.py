from glob import glob
from setuptools import setup

package_name = 'training_yolo'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/weights', glob('weights/*.pt') + glob('weights/*.onnx')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='makkusu',
    maintainer_email='makkusu@example.com',
    description='YOLO cargo label detection for Gazebo camera',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'detect_node = training_yolo.detect_node:main',
            'visualize_node = training_yolo.visualize_node:main',
        ],
    },
)
