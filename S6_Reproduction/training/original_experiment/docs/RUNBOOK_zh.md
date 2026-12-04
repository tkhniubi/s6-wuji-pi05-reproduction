# S6 累计 300 条示教：两卡训练复现与历史流水

> 当前执行配置（2026-11-02 起）：每模型 2 张 H100，全局 batch 64、每卡 32，280 train / 20 val，40,000 步。前 2,000 步监管已于 11 月 3 日全部验收并结束。ACT 已完成；π0.5 的进度以本归档 README 的带时间快照为准。下方“四卡”“每分钟”“等待上传”等文字属于当时的历史流程，后续日期小节记录了变更。state.json 停留在最后监管时刻，当前作业状态应查询 sacct。
>
> [本次归档入口](../../../README_zh.md)；[初始环境与原 ACT 安装记录](../../../../2026-10-28_s6_act_training/experiments/act/docs/ACT_RUNBOOK_20261028.md)。


本轮开始于 2026-11-01，时间均为 Asia/Shanghai。实际状态以 `../records/state.json` 和 `../records/events.jsonl` 为准；本文件中的流程说明不代表训练已经执行。

## 用户确认的设置

- 上传目录：`/public_hw/home/eng_ywang/TKH/s6/datasets/lerobot/local/s6_sorting_300_20261101`。
- 300 条包含以前轨迹。按完整 case 隔离 **280 train / 20 val**，旧验证 case 保持在 val，旧 train 保持在 train；新增轨迹进入 train。若同场景有多条轨迹无法同时满足严格隔离与数量，阻塞并报告，不拆开同场景凑数。
- 两个作业各 4 张 H100，全局 batch **64**，每卡 16，不进行梯度累积。
- 两者固定 **40,000 optimizer steps**，关闭验证平台期早停。每 500 步验证和保存；独立保存最佳模型及最终模型。π0.5 warmup 为 2,000，cosine decay 为 40,000，峰值 5e-5、末值 5e-6。ACT AdamW 为固定 lr=1e-5。
- 每两小时检查上传。目录存在不等于传完：元数据、300 个 Parquet、900 个 MP4 齐全且两次检查间大小和修改时间稳定，再通过 sbatch 完整校验哈希、逐帧解码、动作字段、划分及归一化。
- 数据通过后自动提交短训练与恢复检查，成功后分别提交正式训练。监测每个正式任务前 2,000 步；验证、保存及数值检查通过后停止额外监管，作业继续至 40,000 步。
- 仿真和实际模型部署继续在本地 Linux / RTX 5060 Ti 16GB 上进行。

## 与旧实验的区别

旧 π0.5：4 卡，全局 batch 8，固定 30,000 步；没有验证早停。旧 ACT：单卡 batch 128，最多 30 epoch、最少 10 epoch、连续 8 次验证无显著改善可早停；实际 12,012 步达到停止条件。不是一次 loss 上涨，也不是训练崩溃。

这里所谓测试 loss 实际是参与模型选择的**验证集 loss**，不能当作未参与选择的最终测试结果。统一步数和 batch 后，两者都约读取 2,560,000 个训练样本起点，但模型、损失、预训练程度和计算成本不同，不能直接比较两个 loss 数字。实际 epoch 按到货帧数报告，固定步数也不能保证一定收敛；增加步数可能继续改善，也可能加重过拟合。

本轮从 π0.5 base / ACT ImageNet backbone 初始化，不从旧过拟合权重续训。仅更改 train.py 参数不足：原数据检查写死 103/20；原 ACT 仅支持单卡；必须更新数据契约、训练集统计、分布式采样/梯度同步、验证、保存及恢复。

## 集群规则与环境

已重新读取 `records/cluster_manual_text/大湾区大学高性能集群使用手册2025版-202512.txt` 第 47、51–56 页及账号指南。登录节点只编辑、检查元数据、管理环境、查询和提交作业；哈希大文件、视频处理、测试及训练全部 sbatch。禁止 SSH 计算节点，禁止占 GPU 空等上传。CPU 预处理在 NV_H100 分区提交不带 gres 的 CPU 作业。

沿用已锁定的两套 uv / Python 3.11.17 环境，不重装或升级：

```bash
# π0.5 解释器
/public_hw/home/eng_ywang/TKH/s6/code/wuji-openpi/.venv/bin/python
# ACT 解释器
/public_hw/home/eng_ywang/TKH/s6/experiments/act/.venv/bin/python
```

源码固定版本：wuji-openpi `be6b32540546fb4fdd274f5cc86a7f9a67148a4c`；LeRobot `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`。原安装全过程、uv 命令、依赖清单及缓存补丁在主记录 `docs/S6_TRAINING_RUNBOOK_20261026.md`，本轮不改旧训练源码及输出。

## 操作记录

1. 初始只读检查：目标目录不存在；项目 Git 工作区干净；`crontab -l` 显示无现有任务；读取旧训练、数据、恢复脚本和集群手册。
2. 操作 352 通过 `config/run_logged.py` 记录并执行仓库 fetch。远端 main 仍为 `4090917159ffd728a12dadea1a7147496b327a9d`，没有新上传格式说明。
3. 写入本目录的 settings.json、common.py 和本记录，完整源码保留在本目录。后续代码构建、检查和提交命令继续写入主 runbook 和 logs/repro/commands.jsonl。
4. 用户先回复累计 300、两模型全局 batch 32，随后指定 280/20、batch 16，再纠正为 **全局 batch 64**；最终是每卡 16。250/50、batch 32/16 都是已弃用设置，未运行。
5. 用户提出两个算法改为 60,000 步，随后确定为 **40,000 步**；已更新最终训练预算及 π0.5 学习率调度。之前“48 万个样本起点、一两轮”仅针对已撤回的 batch16×30k，不适用于最终设置。60k 配置未运行。

所有自动操作记录到 `records/events.jsonl`，包括精确 argv、时间、退出码、Slurm job id、异常和状态转换；每个计算任务的完整 stdout/stderr 在本目录 `logs/`。自动流程遇到数据契约错误、训练失败、非有限数值等会写出阻塞原因，不会偷偷更改训练预算、跳过校验或反复消耗 GPU。

## 从当前工作区复现

以下命令工作目录均为 `/public_hw/home/eng_ywang/TKH/s6`。本轮**没有新增软件包或升级现有环境**。从零部署源码、uv、Python、锁文件及兼容补丁的完整命令在[原 π0.5 操作记录](../../../docs/S6_TRAINING_RUNBOOK_20261026.md)和[原 ACT 操作记录](../../act/docs/ACT_RUNBOOK_20261028.md)。已有环境无需重新安装。需要在空环境重建时，核心命令是：

```bash
cd /public_hw/home/eng_ywang/TKH/s6
# 仅新建源码目录时执行；已经存在时不要重新 clone 或覆盖。
/usr/bin/python3 -I config/tkh-shell.py -- git clone https://github.com/wuji-technology/wuji-openpi.git code/wuji-openpi
/usr/bin/python3 -I config/tkh-shell.py -- git -C code/wuji-openpi checkout --detach be6b32540546fb4fdd274f5cc86a7f9a67148a4c
# 固定环境。uv 安装器、环境隔离和缓存配置见原记录。
/usr/bin/python3 -I config/tkh-shell.py -- env UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=2 UV_HTTP_TIMEOUT=120 UV_PYTHON_BIN_DIR=/public_hw/home/eng_ywang/TKH/s6/tools/bin GIT_LFS_SKIP_SMUDGE=1 tools/bin/uv sync --project code/wuji-openpi --locked --python 3.11.17 --managed-python --no-dev --default-index https://pypi.tuna.tsinghua.edu.cn/simple
# 只对干净源码应用一次完整 S6 补丁，其中含 JAX 缓存补丁。
git -C code/wuji-openpi apply /public_hw/home/eng_ywang/TKH/s6/config/s6-training.patch
/usr/bin/python3 config/patch_lerobot_datasets4.py
# ACT 使用独立源码目录与虚拟环境；bootstrap 固定 LeRobot 提交。
/usr/bin/python3 -I config/tkh-shell.py -- bash config/bootstrap_s6_act.sh
/usr/bin/python3 -I config/tkh-shell.py -- tools/bin/uv sync --project experiments/act --locked --python 3.11.17
```

恢复本轮 `experiments/s6_300_20261101` 的完整脚本后，以下为实际使用的准备顺序。构建脚本读取已打补丁的旧源码，生成新实验副本；不会修改旧训练脚本、数据、权重或结果。

```bash
cd /public_hw/home/eng_ywang/TKH/s6
/usr/bin/python3 experiments/s6_300_20261101/tools/build_sources.py
/usr/bin/python3 -m compileall -q experiments/s6_300_20261101/tools experiments/s6_300_20261101/act/tools experiments/s6_300_20261101/pi05/tools
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 config/submit_tkh_job.py experiments/s6_300_20261101/config/tests.sbatch
```

CPU 检查提交为 **283508**，资源 8 CPU / 24 GiB / **0 GPU**，耗时 **2 分 23 秒**，Slurm `COMPLETED 0:0`，stderr 为空。结果在 [cpu_tests.json](../records/cpu_tests.json)：

- 部分上传、空文件和文件变化会被拒绝；已有 JobID 或不明确的提交意图不会重复 sbatch；失败的前置作业不能触发后续训练。
- 4 个 Gloo rank 的全局有效动作位置加权梯度与单个完整 batch 的梯度一致，最大误差 `4.44e-16`；更新后模型副本完全一致；每 rank 16 个样本，没有跨 rank 重复，恢复后采样顺序一致。
- 在真实 π0.5 Python 环境导入新训练入口，核对 batch64、4 卡、40,000 步、warmup2000 / decay40000、新路径通过。
- 这些是 CPU 与代码配置检查，**不代表新数据或 H100 上的新训练已通过**；真实数据的四卡检查在收齐之后执行。

控制器安装及首次检查命令：

```bash
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 experiments/s6_300_20261101/tools/controller.py
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 experiments/s6_300_20261101/tools/install_schedule.py
```

2026-11-01 **18:56:51** 首次定时流程检查：目录不存在。下一次截止时间 **20:56:51**，cron 会在约 **20:57** 执行。系统的实际服务名为 `cron`，状态 active；最初尝试 `crond` 返回 inactive 是服务名不适用，后已纠正。安装前账号没有 crontab；安装器仍会备份并保留其他条目，不修改系统服务、共享 shell 或 HOME。已观察到 **18:57:02 的独立 cron 心跳**，不是手动调用结果。

每分钟运行的只是一个极短的控制器 tick；等待上传时只在达到 7,200 秒期限后读取目录元数据。完整性候选需间隔两小时的两次检查稳定；因此首次看到文件齐全后通常还需一个检查周期。此举防止在上传尚未完成时启动训练。

通过 CPU 测试后才启用已授权的自动提交，冻结源码哈希：

```bash
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 experiments/s6_300_20261101/tools/arm_pipeline.py
```

此命令只设置启用标志和源码清单。不会直接启动训练。若之后修改配置/源码，哈希不匹配会阻塞后续提交，需重新审查并冻结，避免短检查使用旧代码而正式训练使用新代码。

实际启用时间为 **2026-11-01 19:05:21**；冻结 **122** 份源码/配置/锁文件，清单为 `records/deployment_sha256.json`。操作 365 独立验证所有哈希一致。完整元数据条件的控制流程复测为 CPU 作业 **283538**，1 CPU / 2 GiB / 0 GPU，耗时 **5 秒**，`COMPLETED 0:0`。启用后状态仍为 `WAITING_FOR_UPLOAD`，训练/准备任务列表为空，尚无新模型训练结果。

## 自动执行的计算步骤

1. **数据准备作业**：`prepare.sbatch`，8 CPU / 64 GiB / 0 GPU。核对 LeRobot v2.1、30Hz、三路相机、full54 关节顺序、任务提示词、300 份 episode 与 episode_stats；逐文件核对导出端 merge_report 中的 Parquet/MP4 SHA256；匹配原 123 条来源，按 case/可用 scene_id 或 scene_seed 保持 280/20 隔离。case 是缺少显式场景字段时使用的场景标识，不声称做了超出元数据的视觉场景识别。
2. **训练集统计**：ACT 对唯一训练帧计算 right27 绝对角度 mean/std；π0.5 按右臂 delta + 手指绝对目标计算训练集分位数等统计。两套统计均在新实验路径。读取所有视频逐帧验证、构造 ACT 224×224 RGB 缓存；验证 π0.5 真实数据和变换往返、基础权重与 tokenizer。
3. **各模型四卡短检查**：50 步保存 → 从 50 恢复到 100。π0.5 检查优化器计数及相同 EMA 验证结果；ACT 检查四卡同步、每卡 RNG/优化器/采样游标恢复、保存前后固定输入输出。ACT 还在 100 步做一次只恢复检查。短检查采用正式 batch64 与模型配置。
4. **各模型正式作业**：各 4 H100，独立运行目录。ACT 使用 `srun python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4`；π0.5 使用一个 JAX 进程和 FSDP4。GPU 忙时由 Slurm 排队，不占 GPU 空等。两作业不保证同时启动。
5. **初期验收**：每分钟读取本实验 JobID 的状态和日志。达到 2,000 步且数值、验证、检查点提交通过后，写 `pi05_initial_monitor_PASS.json` / `act_initial_monitor_PASS.json`。ACT 还检查四卡参数完全一致。两者均通过后自动移除本流程的 cron 条目，训练作业自行继续至 40,000 步。

ACT RGB 缓存先复制并核验到本作业私有 `/dev/shm/tkh-act-UID-JOB.随机串/`，退出时只清理这个路径。避免旧实验遇到的共享 DPC 随机小文件 I/O 停滞；进程通信临时目录在节点 `/tmp`。请求 RAM 按实际缓存大小加 64 GiB 余量、向上取 32 GiB 倍数确定。π0.5 请求 384 GiB RAM。正式 walltime 从短检查稳定区间测得步耗时估算，并加入验证/保存余量；分区上限实查为 14 天。无新数据时不伪造准确训练时长。

自动提交使用已有 `config/submit_tkh_job.py`，剥离登录代理和凭据并登记 JobID。精确命令及资源覆盖参数会写入 events.jsonl 和主 jobs.jsonl；不要在自动流程运行时另外手动提交同一脚本，避免重复训练。

## 如何查看与暂停

```bash
cd /public_hw/home/eng_ywang/TKH/s6
# 显示最终配置、下次检查时间、作业 ID、错误和前2000步验收结果。
/usr/bin/python3 experiments/s6_300_20261101/tools/status.py
# 查看最近自动操作。
tail -n 40 experiments/s6_300_20261101/records/events.jsonl
# 查看当前已安装的定时条目。
crontab -l
```

状态文件为 [state.json](../records/state.json)。`WAITING_FOR_UPLOAD` 表示等待；`PREPARING_DATA` 为 CPU 数据准备；`TRAINING_PIPELINE` 为排队/检查/训练；`MONITORING_COMPLETE` 表示两个任务的前 2,000 步验收完成，**不表示 40,000 步训练已结束**。`BLOCKED` 中会记录具体错误和时间；先查看对应作业 stdout/stderr，修正后按现有 JobID 恢复，不要删除状态文件盲目重提。

只暂停自动检查/新提交，可在本实验根目录创建 `STOP` 文件：

```bash
touch /public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/STOP
```

它不会取消已经提交的作业。恢复时删除同一个 STOP 文件即可。要终止计算须单独确认具体的本实验 JobID，禁止 `scancel -u eng_ywang` 这类会影响共享账号其他项目的命令。停止等待后恢复会继续保留已提交的 JobID，不重新开始同一训练。

## 已记录的修正和限制

- 首次尝试读取不存在的 `config/s6_train_4gpu.sbatch` / `config/check_s6_short.py`，随后定位到实际 `formal_s6_training.sbatch` / `check_s6_checkpoint.py`；只是文件查询失败，未提交错误作业。
- 新实验的资产核验输出已隔离，防止复用旧核验脚本覆盖旧 `verified_assets.json`。
- ACT 缓存 mmap 仍限制同时打开 384 个文件；300×3 路图像不全部常驻打开，以免触及文件描述符上限。
- 最终 batch64 的 GPU 显存是否足够，必须由四卡真实短检查决定；若 OOM，流程记录错误并阻止该正式任务，不擅自改 batch 或减少轨迹。
- π0.5 / ACT 的错误分别保存在 `model_errors`。一个模型失败不会放弃另一个模型的启动监管；当两个模型均已验收或因错误需要处理时，状态文件给出各自结果。
- 上传目录尚未到货时，不能验证实际 300 条的质量、帧数、精确 epoch 或训练收敛。只有全量数据通过后才产生 READY。
- 定时器不依赖聊天连接；仍依赖 login02 的 cron 和共享文件系统可用。异常写入本地日志，不会自行发送邮件或外部消息。

参考实现文档：[PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/2.7/generated/torch.nn.parallel.DistributedDataParallel.html)、[torchrun](https://docs.pytorch.org/docs/2.7/elastic/run.html)。四卡需要四个进程、互不重叠的数据批次和同步梯度；只把 sbatch 的 GPU 数改成 4 不会自动获得这些行为。

## 2026-11-02 上午进度核验

核验时间：2026-11-02T08:48:48+08:00。本次只读核验命令和输出记录在主 runbook 操作 367–368。

300 条累计数据已上传并校验通过，匹配全部旧 123 条来源；训练 280 条 / 540,347 帧，验证 20 条 / 29,659 帧，共 570,006 帧。全局 batch64 × 40,000 步相当于约 4.738 轮训练样本遍历。原验证 case 保持不变。训练 profile 为 A25/B76/C59/D60/E60，验证为 A5/B14/C1；现验证结果不覆盖新增 D/E profile。

CPU 准备作业 285047 在 02:59:39–04:52:53 运行，耗时 1:53:14，COMPLETED 0:0。原始文件校验、300 条 ACT 缓存、训练集归一化、π0.5 真实数据读取和变换往返、基础权重及 tokenizer 校验均通过，READY.json 已生成。π0.5 变换往返最大误差 5.960464477539063e-08 rad。

04:53 自动提交四卡短检查：π0.5 Job 285270（384 GiB RAM）和 ACT Job 285271（320 GiB RAM）。本次实时 squeue 均为 PENDING，原因 Priority。squeue --start 给出的暂估开始时间均为 11 月 2 日 22:00；这是可变化的调度估计，不是保证时间。

当前没有模型训练步数或新 loss；40,000 步正式作业尚未提交。短检查完成 50→100 步及恢复验收后，控制器会分别提交正式任务，按原约定监管前 2,000 步。cron 心跳正常，state 中无模型错误。本次没有取消、重新提交或修改任何 GPU 作业。

## 2026-11-02 17:50：8 张空闲卡仍排队的原因

用户截图显示 NV_H100 总共空闲 8 张。操作 369 实时查询 scontrol 节点/作业、squeue --start、sprio；本节根据该原始日志整理，没有修改任何作业。

| 节点 | 未分配 GPU | 未分配 CPU 核 | 可调度未分配内存 GiB |
| --- | ---: | ---: | ---: |
| gpuh01 | 2 | 0 | 209.5 |
| gpuh02 | 2 | 18 | 405.0 |
| gpuh03 | 1 | 6 | 181.5 |
| gpuh07 | 1 | 24 | 397.5 |
| gpuh10 | 2 | 24 | 402.1 |

空闲GPU合计8张，但分布为2+2+1+1+2，单个节点最多2张；没有任何节点满足单项作业的 --nodes=1 / --gres=gpu:4。因此当前资源碎片本身已足以阻止启动。gpuh01虽有2张GPU，CPU已全分配。这里的内存根据Slurm RealMemory−AllocMem−MemSpecLimit计算，不把操作系统FreeMem当作可重新分配额度。

π0.5短检查285270要求同节点4GPU+16CPU+384GiB，当前Reason=Resources；ACT短检查285271要求同节点4GPU+16CPU+320GiB，当前Reason=Priority。页面是整个分区的卡数汇总，不能保证有可用于一个作业的完整资源组合。每项作业可以分别在不同节点启动，无需两项同时开始，但每项内部目前需要同节点4卡。

两项当前调度暂估开始为11月2日21:33:54，可能变化；这不是已分配资源或确定开跑时间。现有代码是单节点JAX FSDP4 / torchrun --nnodes=1，跨节点拼卡需要调整启动、通信及验证，不能直接把现有四卡配置当作已支持跨节点。cron仍正常，本次没有取消重提或调整batch、卡数、优先级。

## 2026-11-02 19:57：全部 H100 节点的空闲 CPU 分布
用户要求检查各节点空闲 CPU。操作 371 查询 NV_H100 全部 14 个节点；操作 372 发现原短检查已完成并核对后续作业；操作 373 补充正式作业请求和本文档。均为只读 Slurm 查询，没有训练计算、取消、重提或更改作业。
快照时间：`2026-11-02T19:57:34+08:00`；原始命令输出及解析结果：[CPU 分布 JSON](../records/cpu_distribution_20261102_195734.json)。空闲 CPU 指 Slurm 尚未分配的资源数量，不是操作系统 CPU 使用率。资源会动态变化。
| 节点 | CPU 总核数 | 已分配 CPU | 空闲 CPU | 未分配 GPU | 未分配 RAM GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpuh01 | 88 | 70 | 18 | 3 | 59.52 |
| gpuh02 | 96 | 78 | 18 | 3 | 312.99 |
| gpuh03 | 96 | 90 | 6 | 1 | 181.55 |
| gpuh04 | 96 | 65 | 31 | 0 | 484.55 |
| gpuh05 | 96 | 88 | 8 | 2 | 57.55 |
| gpuh06 | 96 | 80 | 16 | 2 | 389.55 |
| gpuh07 | 96 | 96 | 0 | 4 | 229.55 |
| gpuh08 | 96 | 54 | 42 | 1 | 111.55 |
| gpuh09 | 96 | 81 | 15 | 0 | 484.55 |
| gpuh10 | 96 | 66 | 30 | 0 | 92.14 |
| gpuh11 | 96 | 60 | 36 | 2 | 37.55 |
| gpuh12 | 96 | 76 | 20 | 0 | 37.55 |
| gpuh13 | 96 | 64 | 32 | 0 | 485.55 |
| gpuh14 | 96 | 96 | 0 | 0 | 229.55 |
| 合计 | 1336 | 1064 | 272 | 18 | — |

CPU 空闲最多的是 gpuh08（42 核）、gpuh11（36 核）、gpuh13（32 核）、gpuh04（31 核）、gpuh10（30 核）。gpuh07 / gpuh14 已无空闲 CPU。
GPU 未分配总数已从 17:50 的 8 张变化为 18 张。gpuh07 单机有 4 张未分配 GPU，但 CPU 0 核可用、RAM 仅约 229.55 GiB，无法满足当前每任务 16 CPU + 4 GPU，以及 π0.5 384 GiB / ACT 320 GiB 的同时要求；其他节点均不足 4 张 GPU。因此总量充足不表示单节点资源组合可以满足。
进度同步：π0.5 短检查 285270 于 18:01:50–18:26:50 完成（25 分钟），ACT 短检查 285271 于 18:12:47–18:30:01 完成（17 分 14 秒），均 COMPLETED 0:0。自动流程已于 18:27 提交 π0.5 正式作业 286683、18:30 提交 ACT 正式作业 286687；19:58 查询两者 PENDING / Priority。正式 40,000 步尚未启动。控制器心跳正常；此前“短检查仍在排队”的结论只对应 17:50 快照，现已被本节更新。
复现查询命令（均在登录节点执行，只查询调度信息）：

```bash
cd /public_hw/home/eng_ywang/TKH/s6
/usr/bin/python3 -I config/tkh-shell.py -- /opt/gridview/slurm/bin/sinfo -N -p NV_H100 -h -o '%N|%T|%C'
/usr/bin/python3 -I config/tkh-shell.py -- /opt/gridview/slurm/bin/scontrol show nodes --oneliner
/usr/bin/python3 -I config/tkh-shell.py -- /opt/gridview/slurm/bin/squeue -j 286683,286687 -o '%.18i %.28j %.12T %.10M %.6D %R'
```

%C 的顺序为已分配/空闲/其他/总计。GPU 未分配数量来自 CfgTRES 的 gres/gpu 减去 AllocTRES 的 gres/gpu；RAM 为 RealMemory−AllocMem−MemSpecLimit，未使用操作系统 FreeMem 估算调度额度。

记录中的尝试：首次生成本节的工具编排代码因 Markdown 反引号与 JavaScript 模板字符串冲突，解析报 SyntaxError: Unexpected string；在任何 shell 命令执行前失败，没有修改文件或作业。改为在 Python 中通过 chr(96) 构造 Markdown 标记后重新执行。

## 2026-11-02 20:18：正式任务剩余排队时间估计
用户要求估算排队多久。操作 374 实时查询 squeue --start 和 scontrol show job；操作 375 读取控制器 walltime 计算方式；操作 376 计算等待时长、记录结果。只读查询，未更改作业资源或时限。

查询时间：2026-11-02T20:18:29+08:00。以下为调度器当前预测，不是确定开跑时间。

| 模型 | 正式 JobID | 预计启动时间（北京时间） | 从查询时刻起预计还需等待 | 申请运行上限 |
| --- | --- | --- | --- | --- |
| π0.5 | 286683 | 2026-11-09T18:49:51+08:00 | 6 天 22 小时 31 分钟 | 3-23:00:00 |
| ACT | 286687 | 2026-11-07T16:00:00+08:00 | 4 天 19 小时 41 分钟 | 06:00:00 |

两项当前均 PENDING / Priority。预计启动依赖其他运行作业的预计结束时间、资源请求及调度优先级，可能提前或推迟；这些时间不是已锁定预约，也不是等待时长上限。20:00 查询时 ACT 预计 11 月 5 日 06:00，π0.5 预计 11 月 10 日 18:00；到 20:18 已显著变化，说明预测稳定性有限。
先前 21:34 的预测针对旧短检查 285270 / 285271；它们实际在 18:01 / 18:12 启动并已成功结束。现为新正式任务 286683 / 286687 的排队预测，应分别看待。
π0.5 请求 95 小时、ACT 请求 6 小时运行上限，由短检查稳定训练日志（step >= 60）的耗时差计算每步耗时，乘 40,000 步再乘 1.7，并加 3 小时、向上取整；最小分别 12 / 4 小时。这是带余量的作业限时，不是承诺的实际训练耗时。较长时间窗口及同节点 GPU/CPU/RAM 组合要求可能降低被插入空档的机会，不能把目前全部等待时间归因于单一因素。

walltime 计算事件：`{"time": "2026-11-02T18:27:03+08:00", "event": "walltime_estimate", "model": "pi05", "seconds_per_step": 4.825754658598453, "requested_hours": 95}`

walltime 计算事件：`{"time": "2026-11-02T18:30:03+08:00", "event": "walltime_estimate", "model": "act", "seconds_per_step": 0.12537774499505758, "requested_hours": 6}`

复现：

```bash
cd /public_hw/home/eng_ywang/TKH/s6
/usr/bin/python3 -I config/tkh-shell.py -- /opt/gridview/slurm/bin/squeue --start -j 286683,286687 -o '%.18i %.28j %.12T %.19S %.12l %.10Q %.6D %R'
```

查询快照：[queue_estimate_20261102_201829.json](../records/queue_estimate_20261102_201829.json)。调度行为核对来源：[Slurm squeue](https://slurm.schedmd.com/squeue.html)、[Slurm Scheduling Configuration Guide](https://slurm.schedmd.com/sched_config.html)。自动控制器继续等待并监管正式任务前 2,000 步，未改动 4 GPU / 全局 batch64 / 40,000 步设置。

## 2026-11-02：按用户确认迁移为两个两卡任务

用户明确确认：π0.5 和 ACT 都改为单节点 2 张 H100；保持全局 batch 64（每卡 32）、40,000 个优化器 step、280 条训练 / 20 条验证、原学习率与归一化、不因验证损失上涨而早停。每个模型必须重新完成两卡 50→100 步保存/恢复检查，才替换其对应的四卡正式排队任务；正式任务仍监测前 2,000 步。此前四卡配置是历史记录，本节是新的执行要求。

**本次复用现有两套 uv / Python 3.11 环境，没有安装新软件，也没有重新上传或重新划分数据。** GPU 数变更不会改变 40,000×64=2,560,000 个样本起点的总训练量；每卡承担的 batch 从 16 增为 32，实际速度和显存由新短测验证。

### 已完成的准备与归档

1. 操作 377–382 读取现有源码、冻结清单、队列、短检查、真实内存记录和集群规则。操作 380 在干净 PATH 中无法找到 rg，退出码 1；操作 381 改用限定文件的 Python 读取完成核对。这只是文件搜索失败，没有修改作业。
2. 操作 383 在控制器文件锁内再次确认四卡正式 Job 286683 / 286687 均 PENDING、运行时间 0，核对 JobName、Comment 和 GPU 数后，创建 STOP 暂停自动提交，并对这两个具体 JobID 执行 scontrol hold。没有取消任何其他项目的作业。
3. 四卡版本源码、原冻结清单、状态与测试报告保存到 archives/four_gpu_20261102。两个四卡 smoke 目录在同一文件系统内重命名到此归档目录下的 runs/；大型 checkpoint 没有复制或删除。300 条原始数据、训练/验证划分、两套归一化、ACT 图像缓存保持原位。
4. 操作 385/387 修改两卡源码与迁移控制；完整补丁为 records/two_gpu_source.patch（操作 388 去掉未修改的 split.json，使补丁只包含实际源码配置差异）。所有 Python AST 与 bash -n 语法检查通过。

### 两卡实现与主存设置

| 项目 | π0.5 | ACT |
| --- | --- | --- |
| 单节点 GPU | 2 | 2 |
| 全局 batch / 每卡 batch | 64 / 32 | 64 / 32 |
| 分布式方式 | 单 JAX 进程，FSDP2 | torchrun 两个进程，DDP2 |
| CPU | 16 核 | 16 核 |
| 请求主存 | 128 GiB | 304 GiB |
| 正式优化器步数 | 40,000 | 40,000 |
| 新短检查 | 50 步保存→恢复到100步 | 50→100步，另加载100步检查 |
| 正式初期监测 | 前2,000步 | 前2,000步，另核对两副本参数一致 |

π0.5 四卡短测两个训练进程 MaxRSS 分别 25,344,120 KiB / 22,738,076 KiB，最大约 24.17 GiB；两卡短测请求 128 GiB，保留超过 5 倍该观测值的主存额度。MaxRSS 是调度采样记录，不能证明所有瞬时或子进程内存，所以两卡仍需真实短测验证。虚拟地址空间 MaxVMSize 不是实际 RAM 占用，不能据此要求 1 TiB 主存。

ACT 缓存文件共 239.8424807935953 GiB。保留原定 64 GiB 额外余量，合计 303.8424807935953 GiB；将分配取整粒度从 32 GiB 改为 16 GiB 后请求 304 GiB。缓存装载脚本继续强制检查“缓存字节数 + 64 GiB <= 作业内存”，并在作业私有 /dev/shm 中逐文件校验。ACT sacct 显示的 launcher 几 MiB MaxRSS 不代表整个 DDP/缓存的内存，本次没有根据这个不完整数字下调内存。

### 防止旧结果误用与误取消

- JAX 运行时设备数必须等于 settings.gpus_per_job，FSDP 同步为 2；记录 gpu_runtime.json，包括实际 GPU 数、分片数和每卡 batch。
- ACT 检查 CUDA 可见设备数及 WORLD_SIZE 都等于配置；两卡检查点保存两个 rank 的 RNG、采样游标和优化器状态。
- 新 smoke PASS 报告绑定 world_size=2、global_batch=64 和新源码清单哈希；旧四卡报告不能用于放行。
- 新正式任务提交前，控制器仅处理 state 中登记的原四卡 JobID，检查名称、项目注释、4-GPU 请求、运行时间为0且状态仍 JobHeldUser。对应两卡 smoke 成功后才取消旧任务，确认 CANCELLED 后提交新的两卡正式任务。
- 若发现旧任务已运行、归属不符或 smoke 报告过期，拒绝替换并记录错误；不会通过共享账号批量取消任务。
- π0.5 / ACT 分别过关、分别替换；一项失败不会阻止另一项正常验收。新正式时限依据各自两卡短测重新估算，不沿用四卡的 95 / 6 小时。

### CPU 检查与激活顺序

CPU 检查 Job **286950** 于 2026-11-02 20:35:22 提交，8 CPU / 24 GiB / 0 GPU；本节写入时等待结果。它通过 sbatch 运行真实两 rank Gloo 梯度等价性、全局样本不重复及恢复游标检查、OpenPI FSDP2 导入和迁移取消保护测试。未在登录节点运行模型计算。

复现本次提交及后续激活命令（不要在当前自动流程上重复执行提交）：

```bash
cd /public_hw/home/eng_ywang/TKH/s6
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 config/submit_tkh_job.py --job-name=TKH_s6_300_2gpu_cpu experiments/s6_300_20261101/config/tests.sbatch
# 只有登记的 CPU 检查作业 COMPLETED 0:0、所有报告 PASS、旧正式任务仍 held 才能成功激活：
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 experiments/s6_300_20261101/tools/activate_two_gpu.py
# 激活后控制器仅提交新的两卡短测；通过以后再逐一替换正式作业：
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 experiments/s6_300_20261101/tools/controller.py
```

激活脚本会重新冻结当前源码、核对既有数据准备结果并更新 READY 的配置快照，最后移除迁移 STOP。原有每分钟 cron 继续接管，不会新增第二套重复调度器。完整命令、补丁生成代码、错误与修正均保存在主操作记录的 377 起流水及 logs/repro/。

### 20:39 两卡部署已激活，真实短测已提交

CPU 作业 286950 在 gpuh01 完成，用时 2 分 47 秒，COMPLETED 0:0。两 rank Gloo 梯度最大误差 4.440892098500626e-16；每卡32样本，所有副本更新后相同，恢复游标一致；迁移误取消保护、旧四卡报告拒绝和实际 OpenPI FSDP2 配置导入均 PASS。

操作 391 于 20:39:10 冻结 124 份源码/配置，复核数据准备并恢复原 cron；20:39:12 提交 π0.5 两卡短测 286956（2 GPU / 16 CPU / 128 GiB / 4h），20:39:14 提交 ACT 两卡短测 286957（2 GPU / 16 CPU / 304 GiB / 4h）。原四卡正式 286683 / 286687 仍 held，未提前取消。新正式任务将分别在两卡短测成功后提交。

### 两卡短测排队与自动后续动作

操作 392 独立核对全部 124 份冻结文件哈希通过。20:40 查询两卡短测 286956 / 286957 均 PENDING / Priority，尚无两卡 loss 或显存结果；原四卡正式 286683 / 286687 均 PENDING / JobHeldUser，保留至对应新短测过关。

操作 393 使用 sbatch --test-only 尝试 π0.5 2h / ACT 1h 的更短窗口，仅试排、未新增计算作业，也未修改现有 4h 短测限时。该接口返回很远的 12月16日预测，而现有队列预测为11月4/5日，未观察到改善；不同请求和时刻的调度预测不能当成确定开跑日期，因此未据此反复取消重提。最新节点中 gpuh02 有 3 GPU、18 CPU、312.99 GiB 主存未分配，可满足单个当前两卡请求；队列仍显示 Priority，资源数字不能保证立即获配。

操作 394 再次确认两卡请求、STOP 已移除、原 cron 仍安装、心跳继续且无 model_errors。接下来由既有自动流程等待资源→执行各两卡短测→验证源码哈希/设备数/保存恢复→仅取消对应 held 四卡作业→提交该模型两卡正式 40,000 步→监管前2,000步。两项均通过初期验收后才移除本实验监控 cron，正式训练自行继续。当前状态摘要另存 records/two_gpu_migration_submission.json。新GPU检查未执行时不把CPU通过写作训练通过。

## 2026-11-02 21:28：监管频率改为每小时一次

用户要求将自动监管从每分钟改为每小时一次。已设置 monitor_poll_seconds=3600，定时表达式改为 `0 * * * *`，即北京时间每小时整点检查，下一次为 **2026-11-02 22:00**。队列查询、短测通过后的正式提交、异常检查及前2,000步验收均在这个小时检查中执行，因此从状态变化到被控制器发现可能相隔约一小时。Slurm 独立分配资源，模型仍按训练脚本连续计算，训练内部每500步的验证/保存间隔没有改动。

操作 395 先核对两个两卡短测均未启动。操作 396 在控制器锁下短暂 hold 286956 / 286957，备份旧配置与crontab，更新设置、安装器和两份对应冻结哈希；重新核对全部部署文件、安装并读回cron，再 release 相同JobID。操作 397 复核两项都已释放，未取消重提任务，保留其他cron条目。原四卡正式任务仍按迁移约定保持held，等待对应新两卡短测过关。

设置与安装器已经同步，之后重新运行 tools/install_schedule.py 会保持每小时频率。该变更仅涉及监控调度，做了 Python AST、crontab原样读回、源码哈希和作业状态验证，没有重复运行GPU训练测试。新旧文件和原cron备份见 records/hourly_monitor_update_20261102_212825/，频率记录为 records/monitor_schedule.json；完整操作命令在主runbook 395–397。

复现定时安装：

```bash
cd /public_hw/home/eng_ywang/TKH/s6
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 experiments/s6_300_20261101/tools/install_schedule.py
crontab -l
```

## 2026-11-02 22:58：页面17张空闲卡，但两卡任务仍排队

操作 398 在 22:58:46 实时核对，Slurm 此时汇总为18张未分配GPU；与页面17张属于不同时间的动态快照，不能假定页面数值错误。两个当前短测依然是2 GPU请求：π0.5 286956需要16 CPU / 128 GiB主机内存，ACT 286957需要16 CPU / 304 GiB主机内存，均要求单节点。这里主机内存不是H100显存。

| 节点 | 未分配 GPU | 未分配 CPU 核 | 未分配主机内存 GiB | 当前不足项 |
| --- | ---: | ---: | ---: | --- |
| gpuh01 | 3 | 18 | 27.52 | π0.5/ACT 主存 |
| gpuh02 | 4 | 0 | 104.99 | CPU/π0.5/ACT 主存 |
| gpuh05 | 2 | 1 | 9.55 | CPU/π0.5/ACT 主存 |
| gpuh07 | 4 | 0 | 229.55 | CPU/ACT 主存 |
| gpuh11 | 3 | 39 | 69.55 | π0.5/ACT 主存 |

gpuh06 虽有16个未分配CPU和421.55 GiB主存，但只有1张未分配GPU。按当前资源组合，两项可满足条件的节点列表均为空。不能仅凭17/18张卡的总数判断作业已经有可用资源。

两项调度原因均显示 Priority，优先级1000，没有依赖项，也没有被hold；原四卡任务仍按迁移约定单独held。集群实际配置 SelectTypeParameters=CR_CORE_MEMORY，CPU和主存计入分配约束；PrivateData=jobs，其他账号作业信息不可完整查看，不能把当前账号看见的少数待调度任务当作全队列。scontrol show reservation 返回无显式预约。

调度器本次预测 ACT短测11月3日10:46、π0.5短测11月4日07:26，只是动态估计，未据此更改任何作业。每小时监管只决定本流程读取状态及触发后续提交的频率；这两个已经提交的短测由Slurm持续调度，不需要等到本流程的小时检查才分配GPU。22:00心跳正常，无模型错误。

完整节点/作业/调度配置输出见 [queue_resource_diagnosis_20261102_225846.json](../records/queue_resource_diagnosis_20261102_225846.json)。操作398–399仅查询、计算小型资源表并记录说明，未改变卡数、CPU、内存、优先级或每小时监管频率。

## 2026-11-03 09:33：排队分析、预计时间及旧四卡取消说明

操作400–401重新查询发现，π0.5两卡短测286956已经于05:06:09–05:26:10在gpuh01完成，20分01秒，COMPLETED 0:0；100步保存完成，50步恢复时优化器计数正确，保存前/恢复后的EMA验证loss同为0.19936337852478028。实际2GPU、FSDP2、全局batch64/每卡32，报告绑定当前部署哈希。完成作业已从scontrol实时缓存清除，因此该查询返回Invalid job id；sacct历史记录和检查报告确认成功，不能把此消息当成训练失败。

### 为什么截图中286683显示取消

该编号属于旧四卡π0.5正式任务，申请4GPU/16CPU/384GiB，始终未启动。用户11月2日明确确认“两个模型都改两卡，先两卡短测通过后替换四卡排队任务”。每小时控制器在11月3日06:00检测到两卡短测通过，按已验证的迁移流程于06:00:02取消旧286683，06:00:03提交新两卡正式288261。sacct显示旧任务CANCELLED by 22645且运行时长00:00:00；这对应同账号自动控制器的正常替换，没有终止任何已运行训练或删除检查点。

ACT两卡短测286957仍在等待；对应旧四卡ACT任务286687继续held，尚未取消，新两卡ACT正式任务也尚未提交。

### 当前资源与剩余排队时间

09:33:40实时总共有15张未分配GPU，全部在下列四个节点：

| 节点 | 未分配GPU | 未分配CPU核 | 未分配主机内存GiB |
| --- | ---: | ---: | ---: |
| gpuh02 | 4 | 8 | 196.99 |
| gpuh05 | 2 | 1 | 33.55 |
| gpuh06 | 5 | 14 | 285.55 |
| gpuh07 | 4 | 0 | 229.55 |

两项仍请求16个CPU核，因此没有节点满足当前CPU/GPU组合；ACT还需304GiB主存，而以上四节点均不足该数。π0.5正式请求2GPU/16CPU/128GiB/49h；ACT短测请求2GPU/16CPU/304GiB/4h。调度原因均Priority，优先级1000；集群PriorityWeightAge=0，排队时间本身不会增加年龄优先级，PrivateData=jobs也意味着不能看到所有其他账号的队列。无显式reservation。

| 当前阶段 | JobID | 调度器预计启动（北京时间） | 从09:33起还需等待 |
| --- | --- | --- | --- |
| act_smoke | 286957 | 2026-11-03T21:27:49 | 0天11小时54分钟 |
| pi05_formal | 288261 | 2026-11-06T06:43:53 | 2天21小时10分钟 |

这些是当前调度预测，可提前也可推迟，并非保证。π0.5正式49h限时来自两卡短测稳定段2.3851796238683165秒/步，40,000步乘1.7余量再加3小时；49h是运行上限，不是排队时长，也不是已确认实际训练时长。旧95h上限对应四卡短测，现在已被新的两卡估计替代。

π0.5此次TotalCPU=48分18.930秒，elapsed=20分01秒，平均约2.414个CPU核；平均占用表明16核申请有进一步评估空间。8或12核请求可能增加可匹配节点，但平均值不能代替峰值及实际吞吐验证，优先级和长运行窗口仍会影响启动。本次用户要求分析与解释取消，未修改资源、重提任务或调整优先级。09:00每小时心跳正常，无模型错误。

完整证据：[queue_diagnosis_20261103_093340.json](../records/queue_diagnosis_20261103_093340.json)。操作402记录截图对应的取消来源及替换链路，按用户原要求保留整个操作历史。

## 2026-11-03 12:25：两个两卡短测均通过，两个正式任务排队

操作403–404查询。π0.5短测286956已于05:26:10成功完成（20分01秒）；ACT短测286957于10:38:04–10:48:36在gpuh12完成（10分32秒）。两者均COMPLETED 0:0、完成100步及50→100步保存恢复检查，两个smoke_PASS报告均绑定world_size=2、global_batch=64和当前源码哈希2192124297afabd5f8861a7a1cba7852420898f6da024b48893623d81857533f。

ACT两卡每卡batch32，短测最大显存allocated约3.734GiB、reserved约4.064GiB；训练吞吐约520个样本起点/秒。该指标来自短测，不能代替正式长期吞吐或仿真成功率。π0.5最新100步训练loss0.0725629，ACT最新100步训练loss3.53984，两种模型的loss定义不同，不可直接横向比较；两边记录的训练loss均有限。ACT短测验证仅40个起点，不能当作完整20条验证轨迹的正式评估。

控制器在11:00检查中确认ACT两卡短测通过，取消此前held且未启动的旧四卡ACT正式286687，并于11:00:30提交新两卡ACT正式288807。π0.5旧四卡286683此前已由新两卡正式288261替代。两卡迁移的两个替换步骤均完成。

截至12:25查询：
- π0.5正式288261：PENDING / Priority，2GPU / 16CPU / 128GiB，运行上限49h；squeue --start本次为N/A，暂无有效开始预测。
- ACT正式288807：PENDING / Priority，2GPU / 16CPU / 304GiB，运行上限6h；squeue --start暂估11月5日23:00，会随队列变化。
- 两个正式运行目录都尚未创建，正式训练均为0/40,000步，前2,000步验收尚未开始。
- 全局batch64、每卡32、280训练/20验证保持；12:00心跳正常，无model_errors，继续每小时监管。

本次仅查询、核验与记录，未取消重提或调整资源。快照：[progress_20261103_122527.json](../records/progress_20261103_122527.json)。

## 2026-11-03 16:39 当前进度：π0.5 已启动，ACT 等待调度

本轮操作编号405–408。首次 pwd 确认目录的只读操作已补记在405；所有查询脚本、完整命令、返回码和输出均由 config/run_logged.py 保存到 docs/S6_TRAINING_RUNBOOK_20261026.md、logs/repro/commands.jsonl 及对应日志。

- 查询时间：2026-11-03 16:38:41–16:39:28（Asia/Shanghai）；快照：records/progress_20261103_163841.json。
- π0.5 正式作业288261：15:02:16启动于gpuh01，2张H100，16CPU、128GiB内存；查询时RUNNING约1小时36分。
- 最新完整训练指标：1840 / 40000 步（4.6%），训练loss=0.0170185231，初始第1步loss=0.3108724952；所有已写入数值有限，指标JSON无解析错误。
- EMA验证flow loss：500步0.0355402920、1000步0.0280100663、1500步0.0264665245；此验证固定从20条保留轨迹各取中点样本，不能视为全部帧或仿真成功率评估。
- 第1500步checkpoint_status.json为PASS；rolling checkpoint和独立best/1500均存在。仍未达到2000步，不能提前记为初始监管通过。
- stderr命中的“Failed”均为INFO级别的未安装TPU后端/Orbax可选标志探测信息，GPU训练持续推进；未见traceback、CUDA OOM或Slurm失败。
- ACT正式作业288807：PENDING，原因Priority，0/40000步；本次调度器暂估11月4日05:00开始，实际可能提前或推迟。
- 每小时整点监控仍在，最近心跳16:00:02，无model_errors；两个正式作业均为全局batch64（每卡32）、280训练/20验证、40000步，无验证早停。
- 本轮没有取消/重提任何作业，没有修改冻结源码或配置。

可复查命令（均为登录节点允许的Slurm查询/小型日志读取；训练继续由原sbatch作业执行）：

```bash
cd /public_hw/home/eng_ywang/TKH/s6
/opt/gridview/slurm/bin/squeue -j 288261,288807 -o "%.18i %.30j %.12T %.10M %.19S %.6D %R"
/opt/gridview/slurm/bin/squeue --start -j 288261,288807
/opt/gridview/slurm/bin/sacct --starttime=2026-11-01 -j 288261,288807 --format=JobID,JobName%30,State,ExitCode,Start,Elapsed,AllocTRES%55 --parsable2
tail -n 8 experiments/s6_300_20261101/pi05/checkpoints/pi05_s6_300_v1/formal/metrics.jsonl
cat experiments/s6_300_20261101/pi05/checkpoints/pi05_s6_300_v1/formal/checkpoint_status.json
cat experiments/s6_300_20261101/records/heartbeat.json
```


## 2026-11-03 19:32 当前进度：π0.5通过前2000步验收，ACT仍排队

本轮操作409–410：查询Slurm、小时监控心跳、验收报告；读取正式训练JSONL指标、checkpoint元数据及错误日志，保存状态快照并追加本节。完整命令、输出及返回码在 logs/repro/commands.jsonl 和对应编号日志中。

- 时间口径：Asia/Shanghai。队列查询19:31:34；指标核查时间 2026-11-03T19:32:28.198198+08:00。
- π0.5正式作业288261：RUNNING，gpuh01，15:02:16开始，查询时已运行4小时29分；2张H100、全局batch64、目标40000步。
- 最新完整记录 5470 / 40000 步（13.68%），训练loss=0.0095996354；指标记录时间 2026-11-03T19:32:11.528340+08:00。
- 最新EMA验证：第5000步flow_loss=0.0268021876；目前最佳为第3000步 0.0237753817，最佳权重目录仍保留。
- 第5000步checkpoint为PASS，目录存在；全部已读取指标有限，JSON解析无错误，未发现traceback、OOM、FATAL或Slurm错误。
- 验证loss较最佳值略有回升；这里只是每条验证轨迹中点共20个样本的固定EMA验证，不能据此单独断定过拟合。按用户确认设置继续40000步，无验证早停。
- 前2000步验收已于17:00:03自动通过，当时观测到2200步，有限loss、验证和checkpoint检查均PASS；记录为 records/pi05_initial_monitor_PASS.json。π0.5继续训练，不会因为监管验收通过而停止。
- ACT正式作业288807仍PENDING/Priority，正式run目录尚未生成，即0/40000步。Slurm当前暂估11月4日11:00启动，替代此前05:00估计，实际可提前或延后。
- 每小时监控仍正常，最近心跳19:00:01；ACT启动后仍需通过前2000步验收。本轮没有取消/重提作业或改动训练配置。
- 证据快照：records/progress_20261103_193134.json。

复查命令：

```bash
cd /public_hw/home/eng_ywang/TKH/s6
/opt/gridview/slurm/bin/squeue -j 288261,288807 -o "%.18i %.30j %.12T %.10M %.19S %.6D %R"
/opt/gridview/slurm/bin/squeue --start -j 288261,288807
cat experiments/s6_300_20261101/records/pi05_initial_monitor_PASS.json
tail -n 8 experiments/s6_300_20261101/pi05/checkpoints/pi05_s6_300_v1/formal/metrics.jsonl
cat experiments/s6_300_20261101/pi05/checkpoints/pi05_s6_300_v1/formal/checkpoint_status.json
cat experiments/s6_300_20261101/pi05/checkpoints/pi05_s6_300_v1/formal/best_validation.json
```


## 2026-11-04 09:23 当前进度：ACT完成40000步，π0.5完成59.4%

操作411–413：通过sacct/squeue读取两个正式作业的当前状态，核对指标、保存/恢复报告和导出文件；只读取小型日志与元数据，没有新增训练、推理、重提或取消作业。完整命令、输出、返回码由config/run_logged.py写入logs/repro/commands.jsonl及对应日志。

- 所有时间使用Asia/Shanghai。状态快照：records/progress_20261104_092231.json；指标核查时间：2026-11-04T09:23:10.402064+08:00。
- π0.5正式作业288261：RUNNING，gpuh01，2H100、16CPU、128GiB；11月3日15:02:16启动，本次Slurm查询时运行18小时20分。
- π0.5最新记录：23750/40000步（59.375%），训练loss=0.0032271747。第23500步EMA验证flow loss=0.0727707104，目前最佳仍为3000步 0.0237753817。
- 第23500步checkpoint状态PASS，目录存在；best/3000独立权重仍保留。验证loss相较最佳点持续上升，属于过拟合迹象，但此验证只覆盖20条保留轨迹各一个中点样本，不等同于完整轨迹或闭环仿真成功率。按用户设置继续40000步，没有擅自提前终止。
- 剩余时间估算：最近18750至23750步平均2.6787秒/步，剩余约12.09小时；暂估11月4日21:30左右达到40000步。依据真实日志时间差计算，包含期间验证/保存，实际受速度和共享IO变化影响。
- ACT正式作业288807：COMPLETED，ExitCode=0:0；11月3日21:55:39在gpuh05启动，23:32:43结束，总作业时间1小时37分04秒。Slurm此前的11月4日预计启动时间已被实际调度结果替代。
- ACT完成40000/40000步，summary.status=PASS，finish_reason=fixed_max_steps，early_stopping=false，即达到用户指定步数正常结束；总样本起点数2560000。
- ACT最佳为31000步，episode_macro_l1=0.2145005864；最终40000步为0.2170550404。这与π0.5的flow loss不是同一指标，不可直接比较数值。
- ACT两rank的最终恢复检查均PASS，optimizer_step=40000、reference_max_difference=0.0、RNG恢复成功；40000步checkpoint和副本一致性检查均PASS。
- ACT导出位置：act/runs/formal/best_policy（31000步）及act/runs/formal/final_policy（40000步）；两者均含config.json与206874028字节model.safetensors。本轮只核对元数据和已有验证报告，没有在登录节点加载模型或运行本地推理。
- 两模型读取到的全部指标均有限，JSON解析无误，未发现traceback、CUDA OOM、FATAL或Slurm错误。
- 初始监管：π0.5于11月3日17:00、ACT于23:00通过前2000步验收；监控阶段MONITORING_COMPLETE。控制器按原约定于23:00移除本项目小时cron，训练作业独立继续运行。heartbeat停留在23:00属于监管已结束；state.json内作业状态为最后监管时的缓存，当前实际状态请以sacct为准。
- 本次查询没有修改冻结配置；两模型仍为全局batch64（每卡32）、280训练/20验证、40000步。

复查命令：

```bash
cd /public_hw/home/eng_ywang/TKH/s6
/opt/gridview/slurm/bin/sacct --starttime=2026-11-01 -j 288261,288807 --format=JobID,JobName%30,State,ExitCode,Start,End,Elapsed,NodeList --parsable2
/opt/gridview/slurm/bin/squeue -j 288261,288807 -o "%.18i %.30j %.12T %.10M %.19S %.6D %R"
tail -n 8 experiments/s6_300_20261101/pi05/checkpoints/pi05_s6_300_v1/formal/metrics.jsonl
cat experiments/s6_300_20261101/act/runs/formal/summary.json
cat experiments/s6_300_20261101/act/runs/formal/resume_check_step40000.json
cat experiments/s6_300_20261101/records/act_initial_monitor_PASS.json
ls -lh experiments/s6_300_20261101/act/runs/formal/best_policy experiments/s6_300_20261101/act/runs/formal/final_policy
```


## 2026-11-04：将300条训练信息同步到GitHub

用户明确要求把上述信息同步到 tkhniubi/Greatbay_wujiopenpi。操作414检查本地工作副本干净；415执行git fetch origin及git merge --ff-only origin/main，从4090917快进到b88e9d2，保留其他已有变更。GitHub MCP的get_me和search_repositories核对目标为private、默认main、push权限可用，元数据保存在records/github_sync_repository_check.json。

416–419读取仓库文档约定、源码冻结清单、日志和发布范围。420写入config/sync_s6_300_records_to_repo.py；421生成独立归档analysis/2026-11-04_s6_300_two_gpu_training，保持原123条实验及Release。归档包括部署124文件哈希及对应源码/锁文件/许可证、300条划分与训练集统计、操作352起argv与日志、两卡迁移与验收、ACT完成/恢复报告、π0.5截至09:23的指标前缀。权重仍在集群，未发布新Release。

422写入仅检查文本/元数据的config/validate_s6_300_repository_snapshot.py。423首轮检查确认源码和指标等通过，但报告两个文档链接错误：README引用的publication_manifest.json和publication_validation.json将在该脚本结束时才生成，检查顺序导致初次不存在。424仅对这两个固定的预定输出允许延后存在性检查，其余链接仍严格检查；同时把检查脚本本身加入归档。此错误不涉及训练，也未取消或重提任何作业。

复现信息同步的核心命令如下；这两个脚本不会提交训练作业。生成脚本使用本次固定09:23状态快照，如要发布之后的进度，应先产生新快照并更新状态、指标截断和说明，不要把旧快照当实时状态。

~~~bash
cd /public_hw/home/eng_ywang/TKH/s6
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 config/sync_s6_300_records_to_repo.py
/usr/bin/python3 -I config/tkh-shell.py -- /usr/bin/python3 config/validate_s6_300_repository_snapshot.py
git -C records/Greatbay_wujiopenpi diff --check
~~~

后续提交仅包含本次新归档、README、交接、发布范围和旧ACT入口的版本提示；实际git add/commit/push命令、结果和提交号继续由主操作流水记录。源码、模型训练和集群配置均未更改。

### 同步过程的Git暂存与格式检查尝试

- 427的git add超过初始30秒上限，被Python超时终止；428确认本仓库没有存活Git进程，并且index.lock的时间属于该次操作后，把这个遗留锁重命名备份到records/git_index_lock_after_427_20261104_094738.bak。随后使用300秒上限重新git add，成功返回0。没有使用强制推送、丢弃更改或重置分支。
- 429对全部新增归档执行git diff --cached --check，发现上游许可证、固定源码、原始Slurm日志已有行尾空格，以及新生成操作文档的末尾空行。430修正生成文档的末尾空行；对哈希验证过且逐字复制的原始文件保留字节，只允许其既有空白格式提示，新写或变换的文档仍严格检查。冻结源码哈希不能为了美化归档而更改。
- 上述均为文档发布过程的尝试，不影响任何训练任务或模型指标。所有异常输出、精确argv和退出码保存在主操作流水。
