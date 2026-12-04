# 资产管理边界

```text
assets/
├── source/       # 上游 CAD/USD；必须带来源、许可证和固定 commit/hash
├── generated/    # URDF 等可重复生成的中间文件，不手改
├── usd/
│   ├── generated/  # 从 URDF/CAD 转换得到，不手改
│   ├── authored/   # 人工编写的物理、传感器和组合层
│   └── scenes/     # 工位/训练场景
└── manifests/    # 来源锁定和完整性数据
```

规则：

1. Tianji 原始 URDF/STL 的权威来源仍是 `/home/dm/tianji/ros2_ws_tianji`。
2. 本项目只保存固定版本信息和派生产物，不人工复制并维护第二份 Tianji URDF。
3. Wuji 官方 USD 作为第三方 MIT 资产使用，必须保留许可证和上游提交号。
4. RealSense CAD 的本地下载文件默认不提交 Git；必须保留下载地址和 SHA-256。
5. `generated` 中的内容只能通过有日志的构建命令再生。
6. 照片估计或占位几何均不得用于加工、碰撞安全、实机 ToolDynamic 或训练结论。

## 当前真实资产入口

| 资产 | 入口 | 来源/状态 |
|---|---|---|
| Tianji Lite 首选候选 | `usd/generated/tianji_fx_lite_dual_5kg_no_ee_visual.usd` | 指定 GitLab 本地 commit `399f69d...`；`tj_fx_lite_dual_5kg`；厂家按 SN 匹配未确认 |
| Tianji M6 A/B 候选 | `usd/generated/tianji_m6_dual_5kg_no_ee_visual.usd` | 同仓另一 assembly；保留但不是组合场景默认值 |
| Wuji2 Beta2 右手 | `source/upstream/wuji-description/hand2/hand2_beta2/body/usd/right_with_mount/wujihand2_beta2.usd` | Wuji MIT commit `4c1073d...`；实物 Beta2 为用户确认 |
| D405 视觉 | `usd/generated/d405_visual.usd` | 官方 `realsense-ros` tag `4.58.4` STL/Xacro 派生，Apache-2.0，visual only |
| 组合预览 | `usd/scenes/generated/tianji_wuji2_d405_table_preview.usda` | 真实资产 + provisional proxy/位姿；禁止训练、加工或实机安全判断 |

Tianji 资产不复制一份“手工维护的原始 URDF”；builder 每次从只读源工作区取输入，先核对
commit 和 lock 中每个 SHA-256，再生成项目内派生文件：

```bash
scripts/assets/build_tianji_usd.sh --variant lite
scripts/assets/build_tianji_usd.sh --variant m6
```

组合预览由代码和严格 JSON 合同生成，不手改导出文件：

```bash
scripts/scenes/run_composite_preview.sh \
  --headless --device cuda:0 --enable_cameras --steps 360
scripts/assets/validate_composite_preview_usd.sh
```

Lite source/assembly 包在当前 Tianji 工作区标为 `Proprietary`。本项目内派生产物的存在不
意味着已获得跨仓或对外再分发授权；发布前必须单独完成许可证/合同审查。
