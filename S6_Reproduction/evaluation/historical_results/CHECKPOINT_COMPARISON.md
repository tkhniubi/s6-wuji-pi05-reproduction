# S6 π0.5：40,000 步与最佳 3,000 步闭环比较

两组依次完成各20场。每次执行8帧再预测，最多120仿真秒；使用相同布局、随机种子、物理执行器、相机、提示词和归一化统计。

| 权重 | 红方块入篮 | 蓝球入篮 | 两者都入篮 |
|---|---:|---:|---:|
| 最终40,000步 | 18/20 (90%) | 14/20 (70%) | 14/20 (70%) |
| 验证损失最低3,000步 | 13/20 (65%) | 3/20 (15%) | 3/20 (15%) |

逐场比较双目标：仅40,000步完成 12 场，仅3,000步完成 1 场，两份权重都完成 2 场，两份都未完成 5 场。

每场在双目标成功时提前结束，否则运行到120仿真秒；单个物体计数也取停止时状态，不把曾短暂进入又离开的物体计为最终成功。沿用冻结的几何入篮判据，允许篮内有支撑的堆叠；没有额外驻留时间、速度或手指完全脱离要求。

20场由现有300条数据中20条验证轨迹恢复（A5、B14、C1，D/E为0），每场每权重运行一次，不保证20种互相独立的布局。3,000步曾根据这一验证划分的损失选出，因此这些结果不能代替100个独立新布局测试，也不能据此保证真实机器人的成功率。

接口输入为三路RGB和实测54维关节状态，先抽取右侧27维再补齐到32维；输出右臂加右手27维绝对位置目标。动作30Hz、物理240Hz，保留示教执行器的插值、速度前馈和关节约束。两组等待推理时都冻结物理。

起始关节状态的最大差异为 0 rad，任务提示逐场相同。相同场景渲染的图像存在像素差异：20场中每张图的平均绝对差上限（0～255像素范围）为主相机 0.780、左腕 0.075、右腕 0.124。原始图像、逐场差异和执行器约束触发次数均已留档。

## 逐场结果

| 场景 | 分组 | 40,000步 方块/球/两者 | 3,000步 方块/球/两者 |
|---|---|---|---|
| 5 | A0006 | ×/×/× | ×/×/× |
| 9 | A0010 | ✓/✓/✓ | ✓/×/× |
| 15 | A0016 | ×/×/× | ✓/×/× |
| 19 | A0020 | ✓/✓/✓ | ✓/✓/✓ |
| 26 | A0027 | ✓/✓/✓ | ✓/×/× |
| 32 | B0034 | ✓/✓/✓ | ×/×/× |
| 57 | B0122 | ✓/×/× | ✓/×/× |
| 59 | B0125 | ✓/×/× | ✓/✓/✓ |
| 64 | B0134 | ✓/✓/✓ | ✓/✓/✓ |
| 66 | B0138 | ✓/×/× | ✓/×/× |
| 73 | B0152 | ✓/✓/✓ | ✓/×/× |
| 74 | B0154 | ✓/✓/✓ | ✓/×/× |
| 75 | B0156 | ✓/✓/✓ | ✓/×/× |
| 84 | B0192 | ✓/×/× | ×/×/× |
| 95 | B0235 | ✓/✓/✓ | ×/×/× |
| 97 | B0239 | ✓/✓/✓ | ×/×/× |
| 99 | B0243 | ✓/✓/✓ | ×/×/× |
| 100 | B0244 | ✓/✓/✓ | ×/×/× |
| 106 | B0272 | ✓/✓/✓ | ✓/×/× |
| 120 | C0036 | ✓/✓/✓ | ✓/×/× |

## 视频和命令

- 40,000步：[完整结果](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/RESULTS.md)，[逐步命令记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/COMMANDS.md)。
- 40,000步 both_success，场景9：[视频](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/videos/PI05_final40000_ep000009_A0010.mp4)。
- 40,000步 cube_only，场景57：[视频](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/videos/PI05_final40000_ep000057_B0122.mp4)。
- 40,000步 neither_success，场景5：[视频](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/videos/PI05_final40000_ep000005_A0006.mp4)。
- 3,000步：[完整结果](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_best_inference/runs/20261104_235822_best3000_h8/RESULTS.md)，[逐步命令记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_best_inference/runs/20261104_235822_best3000_h8/COMMANDS.md)。
- 3,000步 both_success，场景19：[视频](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_best_inference/videos/PI05_best3000_ep000019_A0020.mp4)。
- 3,000步 cube_only，场景9：[视频](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_best_inference/videos/PI05_best3000_ep000009_A0010.mp4)。
- 3,000步 neither_success，场景5：[视频](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_best_inference/videos/PI05_best3000_ep000005_A0006.mp4)。

[匹配条件与原始计数](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_best_inference/runs/20261104_235822_best3000_h8/reports/checkpoint_comparison.json)；[逐场CSV](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_best_inference/runs/20261104_235822_best3000_h8/reports/checkpoint_comparison.csv)。

此前ACT结果使用每1帧重预测，本报告不将其视为相同推理设置下的架构对照。历史π0.5的H=1中断记录也不计入这40场。

术语：H=8表示每执行8个30Hz动作再预测一次；闭环表示模型根据执行后的新观测继续决策；验证最佳指验证损失最低，未必是物理任务成功率最高。
