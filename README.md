# ROS2 四轮差速物品抓取机器人

提供了 Gazebo 场地、四轮差速机器人模型、四自由度机械臂和吸盘仿真，一套基于 `ros2_control` 的底盘与机械臂控制实现（`training_control`），以及基于 YOLO26n 的物资标签检测与实时可视化功能包（`training_yolo`）。

## 工作区结构

| 功能包 | 说明 |
| --- | --- |
| `training_bringup` | 仿真入口 `sim.launch.py`：生成场地、启动 Gazebo、发布机器人描述与 `/clock`、桥接传感器话题 |
| `training_description` | 机器人模型：`platform.xacro`（`training_platform` 宏）、`sensors.xacro`（相机与雷达）、`training_robot.urdf.xacro`（默认无控制接口模型） |
| `training_sim` | 场地生成 `field.py`、`config/field.yaml`，以及吸盘仿真插件 `suction_system.cpp` |
| `training_control` | 控制实现：`ros2_control` 模型 `control_robot.urdf.xacro`、控制器配置 `controllers.yaml`、启动 `control.launch.py`、拾取脚本 `pickup.py` |
| `training_yolo` | 物资标签检测：检测节点 `detect_node`、实时可视化节点 `visualize_node`、启动与配置、数据集生成与训练脚本、微调权重 `weights/` |

## 环境与构建

使用 Ubuntu 24.04 LTS。先安装 ROS 2 Jazzy、rosdep 和 colcon。首次使用 rosdep 时先运行 `sudo rosdep init`。在新终端进入工作空间，执行以下命令安装 Gazebo Harmonic 与 ros2_control 依赖并构建：

```bash
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
unset ROS_PACKAGE_PATH PYTHONPATH LD_LIBRARY_PATH

source /opt/ros/jazzy/setup.bash &&
rosdep update &&
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y &&
source /opt/ros/jazzy/setup.bash &&
colcon build --symlink-install &&
source install/local_setup.bash
```

安装后第二次加载 Jazzy 会将新装的 Gazebo 库加入搜索路径。若此前构建失败，可将构建命令改为 `colcon build --symlink-install --cmake-clean-cache`，让 CMake 重新查找依赖。只构建或更新 YOLO 功能包时可执行 `colcon build --packages-select training_yolo --symlink-install`。

`training_yolo` 的推理还依赖 Python 包 `ultralytics`、PyTorch（`torch`）以及 `opencv-python`（或系统 `python3-opencv`）、`numpy`、`Pillow`；这些不在 `package.xml` 的 rosdep 依赖中，需要自行用 pip 安装：

```bash
python3 -m pip install ultralytics Pillow
# 有 NVIDIA GPU 时安装与驱动匹配的 CUDA 版 PyTorch 即可使用 GPU 推理
```

数据集 `src/training_yolo/data/`不随仓库提交，需要时可重新生成。

## 启动仿真

```bash
ros2 launch training_bringup sim.launch.py
```

> 注意: 如果仅从该处启动仿真, 则无法对机器人做操作.

`sim.launch.py` 参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `gui` | `true` | 是否打开 Gazebo GUI；`gui:=false` 仅启动服务端 |
| `sensors` | `false` | 开启 RGB-D 相机和三维雷达并桥接话题 |
| `robot_xacro` | `training_robot.urdf.xacro` | 要生成的机器人 Xacro（绝对路径），用于替换默认模型 |
| `spawn` | `start` | `start` 在入口区出生；`pickup` 在近排物资前的固定抓取工位出生 |
| `seed` | `7` | 远排物资标签顺序的随机种子 |
| `bar_gap` | `1.0` | 两根低挡杆之间的通道宽度，单位米（可设 0.85–1.05） |
| `run_directory` | 临时目录 | 场地文件与导航地图的输出目录 |

启动后，`training_robot` 出现在入口区，场地内有八个带标签的物资块、四色放置区和两根低挡杆。未加载控制器时底盘和机械臂是被动关节。`gui:=false` 仅启动服务端。ROS 节点可设 `use_sim_time:=true` 跟随 `/clock`。

## 模型与接口

- `training_description/urdf/platform.xacro` 定义 `training_platform` 宏（参数 `with_sensors`）。可在自己的 Xacro 中引用它并添加控制接口，启动时用 `robot_xacro:=/绝对路径/你的模型.urdf.xacro` 传入；启动参数 `sensors` 会转交给 `with_sensors`。
- 四个轮关节为 `front_left_wheel_joint`、`rear_left_wheel_joint`、`front_right_wheel_joint`、`rear_right_wheel_joint`（continuous，轴 `0 1 0`，轮半径 0.07 m，轮距 0.30 m，前后轮距 0.37 m）。底盘参考系为 `base_footprint`，吸盘口中心为 `suction_tip`。
- 四个臂关节为 `arm_1_joint` 至 `arm_4_joint`（revolute），限位读自模型：`arm_1_joint` 绕 Z（±3.14 rad）、`arm_2_joint` 绕 Y（−1.5 ~ 1.5 rad）、`arm_3_joint` 绕 Y（−1.5 ~ 1.4 rad）、`arm_4_joint` 绕 Y（−1.7 ~ 1.97 rad），各关节速度上限 2.0 rad/s。

### 固定抓取工位与吸盘

启动时添加 `spawn:=pickup`，机器人会在近排物资前启动，车头朝世界坐标系 +X，目标块中心在车头方向约 0.445 米处（以 `base_footprint` 为参考）。物资块边长为 0.20 米，静置后顶面离地约 0.20 米。计算抓取姿态时，令 `suction_tip` 的 +X 轴朝下，吸盘口对准物资块顶面内部，并保留约 1–13 毫米间隙。

| 接口 | 用途 |
| --- | --- |
| `/suction/set`，`std_srvs/srv/SetBool` | `true` 开启吸盘，`false` 关闭并释放物资。服务返回值表示开关请求已收到。 |
| `/suction/sealed`，`std_msgs/msg/Bool` | 仿真中的吸附状态。后启动的订阅端可使用 `transient_local` 获取最近一次状态。 |

## 控制节点（`training_control`）

```bash
ros2 launch training_control control.launch.py
ros2 launch training_control control.launch.py spawn:=pickup        # 固定抓取工位
ros2 launch training_control control.launch.py spawn:=pickup gui:=false sensors:=true
```

`control.launch.py` 将 `robot_xacro` 换成 `training_control/urdf/control_robot.urdf.xacro`，并在启动后按 5 s / 8 s / 11 s 延时依次加载 `joint_state_broadcaster`、`diff_drive_controller`、`arm_controller`。支持参数：`gui`、`sensors`、`spawn`、`seed`、`bar_gap`、`run_directory`。

接入 `ros2_control` 的接口（`control_robot.urdf.xacro`）：

| 关节 | 命令接口 | 状态接口 |
| --- | --- | --- |
| 四个轮关节 | `velocity`（限幅 ±20 rad/s） | `velocity`、`position` |
| `arm_1_joint` ~ `arm_4_joint` | `position` | `position` |

控制器与外部接口：

| 控制器 | 接口 |
| --- | --- |
| `joint_state_broadcaster` | 发布 `/joint_states` |
| `diff_drive_controller` | 订阅 `/diff_drive_controller/cmd_vel`（`geometry_msgs/msg/TwistStamped`）；发布 `/diff_drive_controller/odom` 与 TF `odom` → `base_footprint` |
| `arm_controller`（`joint_trajectory_controller`） | 提供 `FollowJointTrajectory` 动作 `/arm_controller/follow_joint_trajectory`，关节顺序 `arm_1_joint` ~ `arm_4_joint` |

键盘遥控：

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args \
  -p stamped:=true -r cmd_vel:=/diff_drive_controller/cmd_vel -p use_sim_time:=true
```

### 拾取与释放（`pickup.py`）

在 `spawn:=pickup` 出生点下（车中心 `(0.855, 0.5)`，车头朝 +X，目标块 `(1.3, 0.5)` 在正前方 0.445 m），可以直接运行：

```bash
ros2 run training_control pickup.py                     # 吸取
ros2 run training_control pickup.py --release           # 释放
ros2 run training_control pickup.py --release-after 3   # 吸取后 3 s 自动释放
```

默认选离车最近的 storage 方块。自动计算吸取时机械臂的目标姿态。吸取阶段等待 `/suction/sealed` 为真 (吸盘密封) 后抬升；失败或传入 `--release` 时将机械臂复位到初始姿态并关闭吸盘。

`pickup.py` 通过 `/diff_drive_controller/odom` 估计位姿（`spawn + odom`，`/odom` 是从出生点积分的相对位姿），通过 `FollowJointTrajectory` 控制机械臂，通过 `/suction/set` 与 `/suction/sealed` 控制吸盘。

## YOLO 目标检测与实时可视化（`training_yolo`）

功能包基于官方 `yolo26n.pt` 预训练权重，在工作区贴图合成的数据集上微调，识别 Gazebo RGB 相机画面中物资块上的四类标签。类别顺序与 `field.yaml` 一致：`0 food`（食品）、`1 tool`（工具）、`2 instrument`（仪器）、`3 medicine`（药品）。

### 启动

先启动带相机的仿真，再启动检测与可视化节点：

```bash
ros2 launch training_control control.launch.py sensors:=true
ros2 launch training_yolo detect.launch.py
```

`detect.launch.py` 参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `visualize` | `true` | 是否同时启动实时可视化节点 |
| `http_port` | `8080` | 可视化节点内置 HTTP 预览服务的端口 |

然后在浏览器打开 `http://127.0.0.1:8080` 即可看到带检测框和统计 HUD 的实时画面（MJPEG 流）；同一服务还提供 `/status`（JSON 状态）与 `/frame.jpg`（当前带框帧）。只需要检测结果不显示画面时加 `visualize:=false`。

### 节点、话题与参数

- `detect_node`：订阅相机图像，使用微调权重推理并发布检测结果与统计。默认 `backend:=auto` 优先使用 `ultralytics` + `weights/best.pt`，`device:=auto` 优先 `cuda:0`（无可用 GPU 时回退 `cpu`）；不可用时回退 `weights/best.onnx`（OpenCV DNN）。
- `visualize_node`：订阅相机图像与检测结果，不做二次推理。检测结果通常比相机帧晚数百毫秒，节点按 `header.stamp` 从相机帧缓存中取对应帧再画框，保证框与画面不因延迟错位；随后叠加统计 HUD 并发布可视化图像与提供 Web 预览。

| 话题 | 类型 | 说明 |
| --- | --- | --- |
| `/training/camera/image` | `sensor_msgs/msg/Image` | 输入相机画面（`sensors:=true` 时发布） |
| `/training/yolo/detections` | `vision_msgs/msg/Detection2DArray` | 检测结果：`header` 为对应相机帧时间戳，`class_id` 为类别名，`score` 为置信度，`bbox` 为像素框（中心与宽高） |
| `/training/yolo/summary` | `std_msgs/msg/String` | JSON 统计：`counts`、`best`、`backend`、`device`、`infer_ms`、`num_detections` |
| `/training/yolo/debug_image` | `sensor_msgs/msg/Image` | `detect_node` 输出的带框简版画面 |
| `/training/yolo/visualization` | `sensor_msgs/msg/Image` | `visualize_node` 输出的完整画面（相机画面 + 检测框 + 统计栏 + 图例） |

检测框按类别配色（food 绿 / tool 灰 / instrument 橙 / medicine 蓝），标签格式为 `类别 置信度`（如 `tool 0.99`）。顶部及网页中的统计项包括：相机帧率 `FPS`、检测频率 `Det Hz`、单帧推理耗时 `Infer ms`、端到端延迟 `Latency ms`（相机帧到成图）、推理设备 `Device`、帧序号 `Frame #`、目标数 `Objects`、各类计数 `Counts` 与平均置信度 `AvgConf`。

`config/detection.yaml`（节点参数）：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `image_topic` | `/training/camera/image` | 输入图像话题 |
| `weights` | 空 | 留空自动使用 `share/training_yolo/weights/best.pt` |
| `backend` | `auto` | `auto` / `ultralytics` / `onnx` |
| `device` | `auto` | `auto`（优先 `cuda:0`） / `cuda:0` / `cpu` |
| `conf` | `0.35` | 置信度阈值 |
| `iou` | `0.45` | NMS IoU 阈值 |
| `imgsz` | `640` | 推理输入尺寸 |
| `publish_debug` | `true` | 是否发布 `/training/yolo/debug_image` |
| `log_detections` | `true` | 是否在日志打印每帧检测结果 |

`config/visualization.yaml`（可视化节点参数）：话题名 `image_topic`、`detections_topic`、`summary_topic`、`out_topic`，以及 `http_enabled`（默认 `true`）、`http_host`（`127.0.0.1`）、`http_port`（`8080`）、`jpeg_quality`（`85`）、`window_sec`（统计窗口 `1.0` s）、`show_legend`（`true`）。

### 权重、数据集与训练脚本

| 文件 | 说明 |
| --- | --- |
| `weights/yolo26n.pt` | 官方 YOLO26n 预训练权重 |
| `weights/best.pt` | 微调后的检测权重（40 epoch，合成验证集 mAP50 = 0.9497，mAP50-95 = 0.8878） |
| `weights/best.onnx` | 从 `best.pt` 导出的 ONNX 模型，供 OpenCV DNN 后端使用 |
| `runs/cargo_yolo26n/` | 训练输出（`args.yaml`、`results.csv`、`weights/best.pt`、`last.pt`），另有训练日志 `train_log.txt` |

| 脚本 | 说明 |
| --- | --- |
| `scripts/generate_dataset.py` | 使用 `training_sim/assets/labels/` 的 4 张贴图，按 Gazebo 相机视角（640×360、水平视场 1.2 rad）合成带 YOLO 标注的 `train` / `val` 图像与 `data.yaml`（默认 1000 / 200 张），输出到 `data/` |
| `scripts/train_yolo.py` | 在 `data/data.yaml` 上微调 `weights/yolo26n.pt`（`--epochs 40 --batch 8`），结果写入 `runs/` 并将 `best.pt`、`best.onnx` 复制到 `weights/` |
| `scripts/capture_camera.py` | 在 WSL 中从 `/training/camera/image` 采集真实相机帧（`--out data/real --count 20`），用于验证与评估 |
| `scripts/test_infer.py` | 独立快速推理验证：`python3 scripts/test_infer.py [weights] [image]` |

本功能包自有的权重文件在 Windows 环境下训练；ROS 2 检测节点、可视化节点和 `capture_camera.py` 在 Ubuntu 的 ROS 2 环境中运行，需要 `ultralytics`、`torch`（CPU 版或与驱动匹配的 CUDA 版）以及系统 `cv2`、`numpy`。

```bash
# 重新生成数据、微调模型 (尚未在 Linux 环境下验证)
python src/training_yolo/scripts/generate_dataset.py
python src/training_yolo/scripts/train_yolo.py --epochs 40 --batch 8

# WSL 侧采集真实相机帧（需先启动 sensors:=true 的仿真）
python3 src/training_yolo/scripts/capture_camera.py --out src/training_yolo/data/real --count 20
```

检测结果与 `pickup.py` 目前相互独立：`pickup.py` 仍从 `field.yaml` 读取物资块坐标，不订阅 `/training/yolo/detections`；如需按识别到的类别或像素框自动选块，需后续扩展。

## 视觉与导航

场地中有食品、工具、仪器和药品四类物资，每类两块。默认 `seed:=7` 固定远排标签顺序，`bar_gap:=1.0` 将挡杆间通道设为 1 米。完成默认场地的验收后，可更换种子或将通道宽度设在 0.85–1.05 米内，测试场景变化。

启动日志会打印场地文件所在目录，也可用 `run_directory:=/绝对路径/输出目录` 指定。该目录包含 `training_room.sdf` 和两份可加载的栅格地图。地图 `field.yaml` 包含围墙和挡杆，`localization.yaml` 包含围墙。导航题可从源码中的 `src/training_sim/config/field.yaml` 读取前排物资的位置、类别顺序和对应放置区。

用 `sensors:=true` 开启 RGB-D 相机和三维雷达。RGB、深度和相机内参分别发布在 `/training/camera/image`、`/training/camera/depth_image`、`/training/camera/camera_info`，点云发布在 `/training/lidar/points`。使用自定义机器人 Xacro 时，可将启动参数 `sensors` 转交给模型宏的 `with_sensors` 参数。

## 模型来源与许可

模型来源和许可见同目录的 `NOTICE` 与 `LICENSE`。
