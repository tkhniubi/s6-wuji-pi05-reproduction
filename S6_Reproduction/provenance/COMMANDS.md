# 本次组包命令记录

日期：2026-12-04。工作目录 `/home/dm/xhs/outputs/s6_reproduction_20261204`。未修改原产品目录、未启动真实机器人、未上传本包。

1. 数据下载：完整参数见 `download_command.json`；从既有 `gbu-cluster2` SSH别名读取300条LeRobot，rsync成功状态见 `download_status.json`。
2. 权重和源码：执行同目录 `assemble.py`，从已存在的匹配40000步权重复制，同时逐文件比对原交付清单SHA256；证据 `../validation/checkpoint_copy.json`。该脚本保留原工作路径，仅用于组包审计，不是新机器启动入口。
3. Wuji URDF来源：`https://codeload.github.com/wuji-technology/wuji-description/tar.gz/4c1073d0a3ad1daaf6546d219db751d8448d3888`；只提取Beta2左右手非ROS URDF、网格及LICENSE。原Git稀疏检出网络握手失败，改用同一提交归档并验证网格引用。
4. 数据验证：`POLICY_PYTHON scripts/verify_data.py`；原交付1210个哈希条目全部匹配，额外传输回执也包含在最终包清单中。
5. 初次场景测试未形成完整报告；复用同一输出目录导致FileExistsError，保留失败日志并使用新输出目录。随后成功命令：

```bash
ISAACSIM_PATH=/home/dm/software/isaacsim-5.1.0 \
CONDA_PREFIX=/home/dm/miniconda3/envs/chopsticks \
bash S6_Reproduction/scene/run_scene.sh --headless --seconds 1 \
 --output work/scene_smoke2
```

6. 模型GPU加载与服务：

```bash
POLICY_PYTHON=/home/dm/Project/GreatBay/Wuji_openai/s6_inference/code/wuji-openpi/.venv/bin/python \
bash S6_Reproduction/run_model.sh --port 8017
```

7. 模型→仿真：

```bash
ISAACSIM_PATH=/home/dm/software/isaacsim-5.1.0 \
CONDA_PREFIX=/home/dm/miniconda3/envs/chopsticks \
bash S6_Reproduction/scene/run_scene.sh --headless --seconds 1 \
 --policy-url http://127.0.0.1:8017 --policy-family pi05 --execution-horizon 8 \
 --output work/policy_scene_smoke
```

8. 同一首帧、seed0，比较服务启动直接推理与HTTP推理：运行 `scripts/check_policy_transport.py --url http://127.0.0.1:8017 --warmup-actions <本次服务输出>/warmup_actions.npz`，误差1.19e-7 rad。
9. `python3 training/train_portable.py check`，并实例化S6数据配置确认27维state/action归一化可加载。未运行训练。
10. 场景测试退出后，仅向本次8017测试服务发送SIGINT退出。全部报告写入后生成SHA256SUMS和ZIP64归档，再逐项检查ZIP CRC。归档本身的SHA256位于归档旁。

用户复现请使用根目录README中的相对路径命令，不需要本机上述绝对路径或SSH别名。
