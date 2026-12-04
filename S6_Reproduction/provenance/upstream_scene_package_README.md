# 天机双臂＋双 Wuji 手：S6/S8 推理场景复现包

交付日期：2026-11-09。用于复现场景、刚体/关节/碰撞、桌面物体、相机与起始状态。
主入口 `run_scene.sh` 可直接显示场景，不需要头显、Tracker、手套、ROS、示教数据或模型权重。

## 包内内容

- `runtime/assets/`：实际推理所使用的机器人/灵巧手 USD、碰撞几何、相机外观、网格、木纹贴图及第三方许可证。
- `runtime/source/`：冻结的场景构造、材料、灯光、物理、相机、任务及推理通信代码。
- `runtime/configs/`：S6/S8（及共用任务）的几何、起姿、相机、腕部约束等配置。
- `robot_reference/models/`：可移植的天机左右单臂、双臂＋中柱、相机支架 URDF 和 STL。网格引用均为包内相对路径。
- `robot_reference/config/model_identity.json`：模型身份及其证据边界。
- `fixtures/s6_sorting/`、`fixtures/s8_blue_sphere/`：各一条真实验证布局的初始状态、三路相机配置、物理参数和关节限位。
- `vendor/IsaacLab/`：当前实际使用的 Isaac Lab 2.3.2 源码与 Kit 应用配置；含其许可证。
- `environment/`：本机实际包版本、场景依赖清单。
- `scripts/scene.py`：本次新增的可迁移启动入口，默认保持关节位置并推进物理；可选接入兼容的 S8 策略服务。
- `reference/inference/`：原推理入口源码参考。它们仍依赖原训练/记录目录，不能直接当作免配置入口。
- `verification/`：实测报告和相机 PNG；`scene_structure.usdc` 是结构/材质参考，完整起始关节状态以启动脚本恢复为准。
- `provenance/`：源文件指纹和修改范围；`SHA256SUMS` 校验包内最终文件。

## 型号与几何

| 项目 | 实际采用 |
|---|---|
| 天机仿真总成 | `tj_fx_lite_dual_5kg` |
| 单臂组件 | `tj_fx_5kg`，左右各7自由度 |
| 中柱组件 | `tj_fx_lite_stand` |
| 历史实机报告名称 | `M6S-Lite-CCS-615-B`；厂商尚未确认该设备与此几何总成完全一致 |
| 灵巧手 | Wuji Hand2 Beta2，左右各20个关节 |
| 总关节数 | 14个机械臂关节＋40个手指关节＝54 |
| 相机 | 全局 D455＋左右腕 D405；仿真 RGB，848×480，30 Hz |
| 桌子 | 程序生成的桌板、桌腿、倒角外观和木纹材质；不是缺失的独立桌子文件 |
| 桌板配置 | 1.2×0.8×0.04米；任务桌面高度0.94米 |
| 红方块 | 边长55毫米 |
| 蓝球 | 直径60毫米 |
| 篮子 | 外尺寸240×180×85毫米；内尺寸226×166×78毫米；保留任务配置中的动力学属性 |
| 物理 | CPU PhysX，240 Hz，CCD、自碰撞、原碰撞过滤、腕部碰撞几何；关节求解迭代16/4 |
| 臂驱动 | stiffness=400、damping=40、velocity_limit_sim=2.4，按 Isaac Lab 单位 |
| 手驱动 | stiffness=8、damping=0.3，保持原构建器设置 |

中柱/支架的可见性按实际配置保留；隐藏外观不等于移除刚体、支撑关系或相机变换。
相机外参和18毫米适配件属于仿真假设，不是经实机标定的制造参数。
`composite_preview_v0.json` 中部分 `preview_only`、`physics_policy` 是早期组合预览的标识；真实54轴场景由 `dual_teleop/scene.py` 重新组合，不能只根据旧标识判定手部无物理。

## 推荐环境

已测机器：Ubuntu 22.04、NVIDIA RTX 5060 Ti 16GB、Isaac Sim 5.1.0、Isaac Lab 2.3.2、Python 3.11、PyTorch 2.7.0+cu128。
**Isaac Sim 安装目录、NVIDIA 驱动、Conda 二进制环境不在压缩包内**。包内提供的是场景资产、SDK源码和版本/安装说明；无需复制原机器的绝对路径。未在另一台全新电脑验收。

先安装 NVIDIA 官方 Isaac Sim 5.1.0 Linux standalone（接受厂商许可），再执行：

```bash
cd /你解压的路径/tianji_wuji_s6_s8_scene_20261109
conda create -n tianji_scene python=3.11 -y
conda activate tianji_scene
export ISAACSIM_PATH=/你安装的路径/isaacsim-5.1.0
source "$ISAACSIM_PATH/setup_conda_env.sh"
python -m pip install -r environment/requirements-scene.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-deps -e vendor/IsaacLab/source/isaaclab
```

以上是迁移安装步骤，本轮没有下载或安装一套新的引擎。版本清单采用本机实测快照；不要盲目升级 PyTorch、Isaac Sim 或 Isaac Lab。
已有可用 Isaac Sim/Isaac Lab 环境时可直接激活原环境，设置 `ISAACSIM_PATH` 后启动。脚本会初始化 Isaac Sim 环境，并优先使用包内 Isaac Lab 源码。

## 启动场景

S6：红方块＋蓝球入篮。默认恢复冻结的验证布局 episode 5 / 0006：

```bash
conda activate tianji_scene
export ISAACSIM_PATH=/你安装的路径/isaacsim-5.1.0
bash run_scene.sh --task s6_sorting
```

S8：只把蓝球入篮。默认恢复冻结的验证布局 episode 9 / A0010：

```bash
bash run_scene.sh --task s8_blue_sphere
```

实际布局编号以 `fixtures/<task>/runtime.json` 为准；机器人关节和篮子等物体位置在 `initial_state.json`。两个任务不是动态选取原电脑上的最新轨迹。

界面 `RUN` 推进、`PAU` 暂停、`RST` 恢复该布局。默认是场景复现，不自动抓取。
复现原推理使用的主视角；相机预览使用原三相机组件。新电脑分辨率不同，浮窗像素位置不保证与旧截图相同。

无界面验收（需要 GPU 渲染）：

```bash
bash run_scene.sh --task s6_sorting --headless --seconds 1 --export-usd
bash run_scene.sh --task s8_blue_sphere --headless --seconds 1 --export-usd
```

结果保存在 `runs/<task>_<时间编号>/`。本机 Kit 曾在所有输出写完后卡在关闭阶段；入口提供15秒退出兜底，仅结束该场景进程，并在报告中标记 `shutdown=KIT_TIMEOUT_EXIT_AFTER_WRITES`。这不是完整的 Kit 优雅退出验收。检查 `report.json` 的 `status=PASS`、`joint_count=54`、`steps=240`、三张 PNG 非空；不能只凭进程退出码判断成功。

## 可选接入 S8 推理

包内不带 ACT/π0.5 权重和服务环境。模型服务需要独立启动，提供 `/health` 和 `/infer`，与包内 `policy_runtime/client.py`、`contract.py` 的协议一致；随意的HTTP模型接口不能直接替换。

```bash
bash run_scene.sh --task s8_blue_sphere --policy-family act --policy-url http://127.0.0.1:8003 --seconds 120
# 或指定兼容 π0.5 服务及相应端口：
bash run_scene.sh --task s8_blue_sphere --policy-family pi05 --policy-url http://127.0.0.1:8000 --seconds 120
```

输入为三路原始RGB和54维观测；服务返回100×27维右臂7＋右手20的**绝对关节目标**。模型内部是否采用相对臂动作由服务负责还原，仿真不再重复加当前关节位置。入口每次执行首个30Hz动作，并通过原 `EndpointExecutor` 展开为8个240Hz物理子步；左侧保持起始目标。该新入口的策略联机运行未做模型验收；原推理源码仅供比对。

要复现完整训练、模型成功率评测或300条回放，还需要对应数据集/权重/划分，不能将本包的场景验收当作策略成功证明。

## 校验与来源

```bash
python3 scripts/verify_bundle.py
# Linux也可运行：
sha256sum -c SHA256SUMS
```

原始场景代码冻结自 S8 ACT 推理运行副本；URDF来自此前核对过的天机模型交付目录；记录初态分别取 S6 和 S8 推理使用的验证样本。
原产品目录未改动。包内修改仅用于可迁移启动、去除设备标识的元数据约束、依赖补齐；原刚体参数、碰撞逻辑与贴图构造器保留。

第三方权利保留：Wuji 为 MIT、Isaac Lab 为 BSD-3-Clause（各子模块依随附许可）、RealSense/robosuite依各自许可；天机源包 `package.xml` 标注 **Proprietary**。本包未上传公开仓库；对外分发天机资产前需确认供应商授权，不能把整个包当作统一开源许可。

术语：URDF 描述机械臂连杆/关节；USD 保存仿真几何、材质与物理属性；SHA256 用于核对文件完整性。
