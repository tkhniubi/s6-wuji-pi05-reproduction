# S6 Wuji π0.5 Reproduction

**红色方块与蓝色圆球入篮 · 天机双臂 + Wuji Hand 2 · Isaac Sim 5.1.0**

![S6 simulation camera view](S6_Reproduction/validation/scene_smoke/global.png)

300 条 LeRobot 示教（570,006 帧、900 个 RGB 视频），对应 π0.5 第 **40,000 步**权重，固定 **280 条训练 / 20 条验证**。

> **发布进行中**：大型数据与权重正在上传到 [Releases](https://github.com/tkhniubi/s6-wuji-pi05-reproduction/releases)。天机模型已由仓库所有者确认具备公开再分发授权，URDF、网格和派生USD已补齐；仍保留Proprietary标记。以 `PUBLICATION_STATUS.json` 为准。

## 内容与验证

- [详细复现说明](S6_Reproduction/README.md)：环境、数据格式、场景、推理、训练命令。
- [场景与控制源码](S6_Reproduction/scene/runtime/source/chopsticks_lab/chopsticks_lab)：双臂双手、三相机、30 Hz策略动作→240 Hz物理控制。
- [Wuji Hand 2 URDF与网格](S6_Reproduction/scene/robot_reference/wuji_hand2_beta2)：固定上游提交，保留MIT许可。
- [模型服务](S6_Reproduction/model/ops/serve_pi05.py)：右侧27维关节目标，H8重预测。
- [训练入口](S6_Reproduction/training/train_portable.py)：固定280/20划分，原2张H100、batch64、40,000步配方。
- [本次验证摘要](S6_Reproduction/validation/SUMMARY.json)：数据哈希、模型加载、三相机、1秒闭环联通通过；不是新的完整任务成功率。

## 下载大文件

源码保存在Git中；数据与权重使用Release分卷，避免Git LFS配额。发布完成后：

```bash
git clone https://github.com/tkhniubi/s6-wuji-pi05-reproduction.git
cd s6-wuji-pi05-reproduction
python3 download_release.py
```

下载器逐卷校验SHA256、支持中断后继续，并直接从分卷解压，不再生成一份拼接ZIP。默认解压后删除下载缓存；已有同内容文件保留，不覆盖不同内容文件。

只下载数据或权重：

```bash
python3 download_release.py --component s6_lerobot300
python3 download_release.py --component s6_pi05_40000
```

至少预留35 GB供下载缓存和解压；Python环境及Isaac Sim安装另需空间。原始388 GB的240 Hz采集归档不在本次发布范围内。

## 许可边界

原创复现代码采用Apache-2.0；原创示教数据采用[CC BY 4.0](DATA_LICENSE.md)；第三方源码保留各自许可。π0.5衍生权重受随附Gemma条款约束，不能视为全包统一Apache许可；天机Proprietary资产已获本次公开再分发授权，但不改为Apache许可。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、[NOTICE](NOTICE) 和 [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt)。

LeRobot是训练数据组织格式；URDF描述机器人关节与几何；H8表示每执行8个30 Hz动作重新预测一次。
