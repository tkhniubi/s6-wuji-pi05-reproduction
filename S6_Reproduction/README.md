# S6 方块与圆球入篮：训练数据、π0.5 和仿真复现包

> 公开发布状态：当前天机几何资产尚待再分发授权确认，数据/权重正在上传。下列完整复现说明对应已通过本地验证的完整包；请先检查仓库根目录 PUBLICATION_STATUS.json。

本包固定到 **300 条示教训练的 π0.5 第 40,000 步**，任务为右手把红色方块和蓝色圆球放进篮子。双臂双手场景保留，策略控制右侧 27 个关节，左侧保持初始状态。只控制仿真，不启动真实机器人、Tracker、手套或 ROS 控制器。

## 包含内容

| 目录 | 内容 |
|---|---|
| `data/lerobot/local/s6_sorting_300_20261101` | 完整 300 条 LeRobot v2.1，570,006 帧、900 个 RGB 视频，约 4.47 GB |
| `model/checkpoints/final40000` | 完整推理参数及匹配归一化统计，约 12.44 GB |
| `model/code/wuji-openpi` | 对应 OpenPI/Wuji 代码快照、S6 数据处理和锁定依赖 |
| `scene/runtime` | 场景构建源码、物体/机器人 USD、碰撞/驱动/相机/随机化配置 |
| `scene/vendor/IsaacLab` | 本次场景配套 Isaac Lab 2.3.2 源码 |
| `scene/robot_reference` | 天机双臂、相机支架、Wuji Hand 2 Beta2 左右手 URDF 和全部引用网格 |
| `evaluation/validation20` | 20 个固定验证场景的初始状态、目标、相机与控制参数 |
| `evaluation/historical_results` | 原 40,000 步历史报告和典型视频，不是本次重新测出的成功率 |
| `training` | 可重定位训练入口，以及原集群实验配置/脚本参考 |
| `validation` | 本次数据、模型、场景验证证据 |
| `provenance` | 来源版本、文件校验及组包记录 |

不包含 388 GB 的 240 Hz 原始示教归档（按用户确认）、Python 虚拟环境、NVIDIA 驱动、Isaac Sim 引擎、基础 π0.5 权重或优化器状态。LeRobot 数据已对齐，可用于训练；不能由它无损还原所有原始控制包、接触、深度和采集时间戳。本包提供 20 个准确复位的验证快照，并非 300 条原始完整仿真快照。

## 数据与执行约定

- 30 Hz；`data/chunk-000/episode_XXXXXX.parquet` 保存数值，`videos/chunk-000/<camera>/episode_XXXXXX.mp4` 保存图像，`meta/` 保存索引和统计。
- 三路相机：`observation.images.stereo_right` 实际对应全局 D455；另两路为 `cam_left_wrist`、`cam_right_wrist` 的 D405。RGB 848×480，不要求 depth。
- `observation.state`、`action` 均 54 维，单位弧度；顺序是左臂7、左手20、右臂7、右手20，具体名称见 `meta/info.json`。
- S6 训练变换选取右侧27维，机械臂7维使用相对当前状态的动作表示，手指20维保留绝对目标；模型补齐到32维。服务端已做反归一化及相对→绝对还原，返回 `100×27` **绝对关节目标**；客户端不要再加一次当前关节角。
- 默认每执行8个30 Hz动作重新预测一次（H8）；每个30 Hz端点通过包内执行器展开成8个240 Hz物理子步，并重建速度前馈，保留速度/加速度与腕部约束。
- 请求模型时仿真等待，因此120秒指仿真时间，不是墙钟耗时。策略输入只有RGB、关节状态、任务文本，物体真值仅用于验收。
- `meta/info.json` 的通用 `train: 0:300` 不是本实验划分。必须使用 `model/configs/training_split.json` 的 **280训练＋20验证**，避免验证数据泄漏。

## 本次验证（2026-12-04）

完整数据哈希、300条数值/时间轴、900视频帧数与首帧、12个URDF的全部网格引用均通过。已在本机从包内加载场景和40,000步模型，完成1仿真秒、4次策略请求、240物理步的H8联通测试；直接推理与HTTP返回最大误差约1.19×10⁻⁷ rad。详见 `validation/SUMMARY.json`。

Isaac退出时触发了既有15秒清理超时回退：报告和图像已经关闭写入，然后退出测试进程；日志保留该状态。尚未验证另一台全新电脑的安装，也未重测完整任务成功率。

## 1. 解压与校验

建议准备至少40 GB空间容纳压缩包和解压内容，安装环境另需空间。在解压后的 `S6_Reproduction` 目录执行：

```bash
sha256sum -c SHA256SUMS > checksum_result.txt
python3 training/train_portable.py check
```

检查详细数据需安装模型环境后执行：

```bash
model/code/wuji-openpi/.venv/bin/python scripts/verify_data.py
```

它逐文件校验数据哈希、全部300条数值形状/有限性/时间轴，以及900视频的容器帧数和首帧解码；不是对所有视频帧做完整解码。

## 2. 安装场景环境、打开场景

参考系统：Ubuntu22.04、Isaac Sim5.1.0、Isaac Lab2.3.2、Python3.11、Torch2.7.0+cu128。需要支持RTX的NVIDIA显卡。Isaac Sim及驱动需要在目标电脑单独安装，不能把本机虚拟环境直接复制使用。

```bash
conda create -n s6_scene python=3.11 -y
conda activate s6_scene
export ISAACSIM_PATH=/你的安装位置/isaacsim-5.1.0
bash scene/environment/setup.sh
bash scene/run_scene.sh --task s6_sorting --episode-index 5
```

无界面的1秒检查：

```bash
bash scene/run_scene.sh --headless --seconds 1 --episode-index 5
```

验证场景编号：5、9、15、19、26、32、57、59、64、66、73、74、75、84、95、97、99、100、106、120。默认保存新时间戳目录到 `scene/runs/`，包含三相机PNG和报告。界面提供 RUN/PAU/RST。此便携入口用于场景与策略复现，不包含新设备的手套/头显配对和真人采集联调。

## 3. 安装并启动 π0.5

模型与Isaac使用独立Python环境，避免JAX/Torch/仿真依赖冲突。安装 `uv` 后：

```bash
bash scripts/setup_policy.sh
bash run_model.sh --port 8003
```

脚本按 `uv.lock` 安装；首次需要联网获取依赖，模型参数与 tokenizer 已在包内。出现 `S6_POLICY_READY` 后再启动仿真。默认只监听本机127.0.0.1。

复用已安装的匹配环境可显式指定：

```bash
POLICY_PYTHON=/你的模型环境/bin/python bash run_model.sh --port 8003
```

## 4. 闭环推理

保持模型服务终端运行，第二个终端：

```bash
conda activate s6_scene
export ISAACSIM_PATH=/你的安装位置/isaacsim-5.1.0
bash scene/run_scene.sh --task s6_sorting --episode-index 5 \
  --policy-url http://127.0.0.1:8003 --policy-family pi05 \
  --execution-horizon 8 --seconds 120
```

加 `--headless` 可后台运行。结果写入新建的 `scene/runs/`；`report.json` 中 `status=PASS` 表示程序运行通过，**不代表抓取成功**。任务结果看 `task_result.targets_inside` 及两个目标的 `inside`。本入口在时间结束时判断两物体入篮，不要求抓起干扰物。推理服务启动会校验归一化，场景客户端会校验对应的40,000步权重身份。

本次只做短时连通验证，不重新声称20场成功率。历史结果请单独阅读 `evaluation/historical_results`。同一权重在不同GPU、渲染器、物理版本上的行为需要重新验收，短时通过不保证完整任务成功。

## 5. 训练或继续微调

原配方为单节点2张H100、全局batch64、40,000步、seed20261101；原始实验脚本在 `training/original_experiment`，里面保留来源集群路径用于查证，跨机器请使用下面的可重定位入口。

从原基础模型重做训练，需要另行准备原始 `pi05_base/params`：

```bash
export OPENPI_DATA_HOME="$PWD/model/cache/openpi"
model/code/wuji-openpi/.venv/bin/python training/train_portable.py train \
  --init-params /你的基础模型/pi05_base/params \
  --exp-name s6_retrain --output "$PWD/runs/training"
```

如果使用包内权重继续微调，显式改为：

```bash
model/code/wuji-openpi/.venv/bin/python training/train_portable.py train \
  --init-params "$PWD/model/checkpoints/final40000/params" \
  --exp-name s6_from_40000 --output "$PWD/runs/training"
```

第二种是从微调权重重新初始化优化器，不是原训练第40,001步的精确恢复。训练命令需放在分配了GPU的计算节点运行。本次只验证配置和数据，没有启动重训。

## URDF与场景资产

- 天机双臂：`scene/robot_reference/models/tianji/urdf/tianji_dual_stand.urdf`；独立左右臂在其 `components/`。
- Wuji手：`scene/robot_reference/wuji_hand2_beta2/urdf/left.urdf`、`right.urdf`；带安装件版本为 `left_with_mount.urdf`、`right_with_mount.urdf`。
- Wuji来源：`wuji-technology/wuji-description` 固定提交 `4c1073d0a3ad1daaf6546d219db751d8448d3888`，全部相对路径网格已包含。
- 实际仿真使用 `scene/runtime/assets` 内的USD和构建代码，包含碰撞过滤、驱动与相机安装。URDF用于结构查阅/移植，重新导入URDF并不自动等同于已调好的USD物理配置。
- 各第三方源码/网格保留原许可。天机模型的原 `package.xml` 标注 Proprietary；本包不是对所有资产统一授予开源许可，公开再分发需要遵守各来源授权。

术语：LeRobot是训练数据的组织格式；URDF描述机器人关节和几何；USD保存仿真场景；速度前馈帮助驱动跟随连续目标；H8表示每执行8个动作再重新预测。
