# S6 π0.5 第40,000步：本地闭环评测

本轮遵照用户最新选择使用最终40000步；不使用验证最佳3000步。300条示教、280训练/20验证；同一天ACT最佳31000的相同20场景与120仿真秒。本轮π0.5按用户选择H=8；ACT原评测H=1，预测频率不同。

已完成20/20：红方块 18/20；蓝球 14/20；两者同时 14/20。

| 模型 | 红方块 | 蓝球 | 两者 |
|---|---:|---:|---:|
| ACT 验证最佳31000 | 0/20 | 0/20 | 0/20 |
| π0.5 最终40000 | 18/20 | 14/20 | 14/20 |

这是既有验证布局的结果，A5/B14/C1，未覆盖D/E，也不是100个独立新布局。检查点选择和重预测频率均不同，不能当作只改变模型架构的严格消融。

## 执行合同

接口接收三路848×480 RGB与实测54维状态，预处理选取右侧27维再补齐至模型内部32维，输出100×27绝对关节目标。每次执行前8个30Hz端点，每个端点插值为8个240Hz物理步，保留速度前馈、速度和腕部约束，左侧保持。等待模型时冻结物理；不接入真实机器人。
成功条件：红色方块、蓝色圆球均在篮内，允许有支撑的堆叠。没有新增速度、驻留或干扰物条件。

## 验证

- 集群与本地checkpoint逐文件SHA256一致；只下载推理参数和配套统计。
- 20个场景身份、物理和相机合同检查通过。
- 23组真实观测直接调用与HTTP传输输出逐元素一致。
- Reset过期响应处理与10秒闭环短测通过。
- 复用今天已通过的6次专家回放证据：同一冻结执行器、3条原始240Hz与3条重建30Hz回放均完成任务。本轮没有将其冒充重新回放。
- 20次报告完整，视频可读，原始结果与计数一致。

## 视频

- both_success，episode 9：[观看](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/videos/PI05_final40000_ep000009_A0010.mp4)
- cube_only，episode 57：[观看](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/videos/PI05_final40000_ep000057_B0122.mp4)
- neither_success，episode 5：[观看](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/videos/PI05_final40000_ep000005_A0006.mp4)

## 复现

操作文档：[/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/docs/LOCAL_EVALUATION.md](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/docs/LOCAL_EVALUATION.md)。
逐场数据：[evaluation_analysis.json](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/reports/evaluation_analysis.json)；最终完整性核对：[final_audit.json](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/reports/final_audit.json)。

术语：闭环是执行动作后用新图像和状态再预测；仿真秒是物理世界推进时间，模型等待时间另外计算。
