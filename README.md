# RobotIdentification

[English](README_EN.md)

机器人动力学参数辨识工具集。从具名关节数据出发，完成预处理、回归、诊断、物理验证和候选参数工件管理。核心使用 C++17 和 Eigen；ROS 2 与 Pinocchio 分别由可选包提供。

PM01 和 OpenArm 的仿真快速开始见 [MuJoCo 手臂辨识实验](#mujoco-手臂辨识实验)。

| 包 | 职责 | 额外依赖 |
|---|---|---|
| `robot_identification` | 任意自由度数据、CSV、预处理、加权/ridge/Huber 求解、可观测性及物理验证 | Eigen |
| `robot_identification_pinocchio` | 固定基 URDF 刚体动力学回归器 | Pinocchio |
| [`robot_identification_control`](robot_identification_control/README.md) | 固定基重力补偿观察节点 | ROS 2 + Pinocchio |
| `robot_identification_ros2` | `JointState.position/effort` 原始数据采集和会话元数据 | ROS 2 |
| `robot_identification_tools` | 流式 CSV 检查、候选、评审和回滚工件 | Python 标准库 |

依赖由采集、模型后端指向辨识核心。核心库独立于控制器和厂商 SDK。

整批 Pinocchio 数据可用 `backend.BuildProblem(dataset)` 复用调用内工作区；单样本和通用后端组合继续使用 `Compute`。详见 [Pinocchio 后端](robot_identification_pinocchio/README.md)。

核心 0.2.18 提供 QR 基参数约简、完整参数映射与受限 Fourier 激励优化，可与已有 Pinocchio 后端组合。[端到端示例](robot_identification/examples/identification_design_example.cpp)演示设计、拟合与独立验证；[算法说明与参考评估](docs/parameter-identification.md#参考项目评估与本次实现)记录公式、数值假设和限制。公开接口保持兼容，Pinocchio 后端为 0.3.0。

[执行器动态网络方向](docs/parameter-identification.md#执行器动态网络方向)评估 `sunzhon/actuator_net`；[半隐式混合辨识](docs/parameter-identification.md#半隐式步进与物理学习混合辨识)提供可选合成原型，记录命令/反馈历史、标签单位和独立轨迹验证条件。

预处理保留极小割线斜率下可表示的端点导数；基参数重构跳过混合依赖中的零列；工件目标已存在时在扫描输入前失败。

质量矩阵校验在归一化前直接读取精确对角矩阵的特征值，保留极端尺度下的弱正方向，并按需创建通用分解工作区。

CSV 导出批量转换并缓冲数值，保留 17 位有效数字、原有输出字节和调用者的舍入模式；[导出基准](benchmarks/README.md#csv-export-comparisons)可复现性能与完整数据校验。

C++ CSV 读取按行长度选择短整数转换路径，保留数字语法、错误位置和最少样本数；处理后数据继续执行完整校验。

流式检查器通过文本长度证明无指数的短十进制行有限，省去重复逐值检查。

## 独立构建

Ubuntu 上的 venv 示例需要 `python3-venv`。

需要 CMake 3.15+、C++17、Eigen 3.3.1+；完整测试还需要 Python 3.10+ 和 `jsonschema==4.23.0`。

```bash
cmake -S robot_identification -B build/core -DBUILD_TESTING=ON \
  -DROBOT_IDENTIFICATION_BUILD_EXAMPLES=ON
cmake --build build/core --parallel 2
cmake -E chdir build/core ctest --output-on-failure
cmake --install build/core --prefix "$PWD/build/install"
./build/core/generic_regressor_example
./build/core/identification_design_example
```

安装后的 C++ 消费者使用 `find_package(robot_identification REQUIRED)` 和 `robot_identification::robot_identification`。

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python3 -m pip install -r requirements-dev.txt
./scripts/test.sh
./scripts/run_identification_example.sh
```

如已配置 Pinocchio 的原生开发环境，可运行 `./scripts/test.sh build/with-pinocchio --with-pinocchio`，同时验证后端和安装包消费者。将其安装前缀加入 `CMAKE_PREFIX_PATH`，共享库目录加入动态加载器路径。

合成求解与 Pinocchio 批量组装性能可用[独立基准程序](benchmarks/README.md)复现。

## MuJoCo 手臂辨识实验

[重力补偿和可视化](benchmarks/arm_identification/README.md#offline-gravity-compensation)支持静态力矩导出、固定或切换负载下的悬停对比、Blender Cycles 高清渲染和 Isaac Sim 运动学回放。[运动跟踪实验](benchmarks/arm_identification/README.md#track-a-moving-reference-with-c-feedforward)可比较纯反馈、重力、重力加黏性摩擦和完整前馈，并扫描装卸时刻与模型切换延迟。[C++ 前馈接口](robot_identification_pinocchio/README.md#gravity-friction-and-inverse-dynamics)提供重力、摩擦和完整逆动力学计算。ROS 2 节点只发布估计值。

一条命令跑完固定基座 PM01 左臂（5 轴）和 OpenArm 左臂（7 轴）的点位设计、MuJoCo 采集、动力学参数辨识和独立轨迹回放。启动脚本会创建独立环境并安装 Pinocchio 4.1.0 和 MuJoCo 3.13.0。

![PM01 和 OpenArm 左臂并排回放独立验证轨迹](docs/media/mujoco-arm-holdout.gif)

动图回放默认 Demo 采集的 6.25 秒独立验证轨迹。末端法兰处的橙色方块是 0.35 kg 仿真负载。

在 Ubuntu 安装 `build-essential`、`cmake`、`libeigen3-dev`、`python3-venv`，并确认系统有 `flock`。从仓库根目录运行时，脚本默认从同级的 `../HumanoidAssets` 读取 URDF。已有其他目录时可传入 `--assets-root /path/to/HumanoidAssets`。[资产准备与依赖](benchmarks/arm_identification/README.md#quick-start)

```bash
./scripts/run_arm_identification.sh --demo --output build/arms-demo
```

每条臂自动生成一条基线训练轨迹、一条优化训练轨迹和一条独立验证轨迹，每条 401 点。用下面的命令先导出点位，再用同一份计划完成采集和辨识。

```bash
./scripts/run_arm_identification.sh --design-only --actuator-scale 1 --output build/arm-points
./scripts/run_arm_identification.sh --demo --reference-plan build/arm-points \
  --output build/arm-planned-demo
```

给生成命令加上 `--jobs 2` 可以并行生成两套独立的左臂轨迹。单独校验点位只需 Python 和 NumPy，可运行 `python3 benchmarks/arm_identification/check_points.py build/arm-points --robot both --sample-count 401`。

结果见 `build/arms-demo/report.json`，两条臂的点位、原始数据和 URDF、MJCF、MJB 模型分别保存在 `pm01/` 和 `openarm/`。每次运行使用新的输出目录。`--refit` 可用已有采集重跑辨识。[建模说明](docs/mujoco-arm-modeling.md) · [默认结果](benchmarks/arm_identification/README.md#default-demo-results) · [输出文件](benchmarks/arm_identification/README.md#outputs) · [重拟合](benchmarks/arm_identification/README.md#refit-a-capture)

可用 [Drake、DART 或 PyBullet 离线复核](benchmarks/arm_identification/README.md#independent-dynamics-checks) 已导出的整臂模型。检查器在相同留出点上对比关节扭矩，有回放记录时还会复核位置误差。可选依赖单独安装，默认演示环境不变。

同一份点位计划可用于多次同步采集。`--refit` 支持用 `--repeat-capture` 合并训练数据，再在主采集的独立验证轨迹上评估。[同步采集和聚合命令](benchmarks/arm_identification/README.md#refit-synchronized-repeats)

## 离线工具

```bash
python3 -m pip install ./robot_identification_tools
dataset_inspect session.csv --json
identification_artifact --help
```

完整数据格式、评审与回滚流程见[参数辨识契约](docs/parameter-identification.md)和[工具说明](robot_identification_tools/README.md)。

## 可选 ROS 2 工作区

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths . --ignore-src --rosdistro humble -y
./scripts/test_ros2.sh
source build/ros2/install/setup.bash
ros2 run robot_identification_ros2 joint_state_recorder --ros-args \
  -p input_topic:=/joint_states -p output_path:=/tmp/session-001.csv
```

采集器消费标准 `sensor_msgs/JointState`。采样契约与文件恢复语义见[采集器说明](robot_identification_ros2/README.md)。

`python3 utils/ros2_recording_smoke.py` 使用安装后的采集器录制合成消息，验证关节重排、文件摘要与退出清理。

## 结果使用

结果仅作为候选工件生成。实际参数应用仍需独立评审、验证和回滚流程；合成示例不提供硬件参数或时序保证。

采用 [MIT 许可证](LICENSE)。
