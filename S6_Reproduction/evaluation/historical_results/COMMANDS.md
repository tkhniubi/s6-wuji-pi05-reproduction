# 本次命令记录

原始JSON和输出日志保留不改。下载阶段的历史网络失败可见于日志，最终下载完整性和评测结果请看各自报告。

长驻模型服务在20场及验收完成后由流程停止；若日志器随进程组一起退出，原始JSON可能仍写RUNNING，以下附上进程退出核对。

## start_h8_pipeline

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235002_094013_start_h8_pipeline.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235002_094013_start_h8_pipeline.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
python3 ops/start_pipeline.py
```

## pi05_model_service

状态：服务已结束；原始日志未补写退出码，不推断具体退出码；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235002_175254_pi05_model_service.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235002_175254_pi05_model_service.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
.venv/bin/python ops/serve_pi05.py --warmup fixtures/validation20/episode_000005_frame_000000.npz --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/service
```

## service_parity

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235104_231107_service_parity.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235104_231107_service_parity.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/check_service.py
```

## smoke_checks

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235109_566447_smoke_checks.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235109_566447_smoke_checks.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/usr/bin/python3 /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_smoke_checks.py
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235111_066761_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235111_066761_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --mode policy --episode-index 19 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/smoke/reset_inflight --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --max-seconds 1 --max-requests 5 --reset-at-request 1
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235132_030731_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235132_030731_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --mode policy --episode-index 19 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/smoke/closed_loop_10s --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --max-seconds 10
```

## validation20

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235205_654892_validation20.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235205_654892_validation20.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/usr/bin/python3 /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/evaluate_s6.py --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s
```

## preflight_000005

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235205_694799_preflight_000005.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235205_694799_preflight_000005.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000005.json --episodes 5
```

## pi05_evaluate_000005

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235206_096909_pi05_evaluate_000005.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235206_096909_pi05_evaluate_000005.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 5 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000005 --max-seconds 120.0 --execution-horizon 8 --seed 5 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235207_299536_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235207_299536_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 5 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000005 --max-seconds 120.0 --execution-horizon 8 --seed 5 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000009

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235545_469126_preflight_000009.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235545_469126_preflight_000009.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000009.json --episodes 9
```

## pi05_evaluate_000009

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235545_802452_pi05_evaluate_000009.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235545_802452_pi05_evaluate_000009.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 9 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000009 --max-seconds 120.0 --execution-horizon 8 --seed 9 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235547_462005_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235547_462005_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 9 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000009 --max-seconds 120.0 --execution-horizon 8 --seed 9 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000015

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235725_238432_preflight_000015.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235725_238432_preflight_000015.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000015.json --episodes 15
```

## pi05_evaluate_000015

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235725_599335_pi05_evaluate_000015.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235725_599335_pi05_evaluate_000015.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 15 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000015 --max-seconds 120.0 --execution-horizon 8 --seed 15 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235726_750087_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235726_750087_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 15 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000015 --max-seconds 120.0 --execution-horizon 8 --seed 15 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## prepare_best3000_followup

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235822_871074_prepare_best3000_followup.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261104_235822_871074_prepare_best3000_followup.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
python3 ops/prepare_best_followup.py
```

## preflight_000019

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000108_854897_preflight_000019.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000108_854897_preflight_000019.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000019.json --episodes 19
```

## pi05_evaluate_000019

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000109_140315_pi05_evaluate_000019.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000109_140315_pi05_evaluate_000019.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 19 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000019 --max-seconds 120.0 --execution-horizon 8 --seed 19 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000110_213009_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000110_213009_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 19 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000019 --max-seconds 120.0 --execution-horizon 8 --seed 19 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000026

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000217_174176_preflight_000026.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000217_174176_preflight_000026.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000026.json --episodes 26
```

## pi05_evaluate_000026

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000217_504857_pi05_evaluate_000026.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000217_504857_pi05_evaluate_000026.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 26 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000026 --max-seconds 120.0 --execution-horizon 8 --seed 26 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000218_610304_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000218_610304_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 26 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000026 --max-seconds 120.0 --execution-horizon 8 --seed 26 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## visual_review_ep9

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000318_491445_visual_review_ep9.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000318_491445_visual_review_ep9.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/.venv/bin/python ops/contact_sheet.py --episode 9 --times 0 10 20 30 40 49
```

## preflight_000032

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000400_047404_preflight_000032.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000400_047404_preflight_000032.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000032.json --episodes 32
```

## pi05_evaluate_000032

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000400_378669_pi05_evaluate_000032.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000400_378669_pi05_evaluate_000032.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 32 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000032 --max-seconds 120.0 --execution-horizon 8 --seed 32 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000401_628935_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000401_628935_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 32 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000032 --max-seconds 120.0 --execution-horizon 8 --seed 32 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000057

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000601_579457_preflight_000057.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000601_579457_preflight_000057.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000057.json --episodes 57
```

## pi05_evaluate_000057

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000602_031697_pi05_evaluate_000057.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000602_031697_pi05_evaluate_000057.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 57 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000057 --max-seconds 120.0 --execution-horizon 8 --seed 57 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000603_135268_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000603_135268_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 57 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000057 --max-seconds 120.0 --execution-horizon 8 --seed 57 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## visual_review_ep5_h8

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000606_695261_visual_review_ep5_h8.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000606_695261_visual_review_ep5_h8.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/.venv/bin/python ops/contact_sheet.py --episode 5 --times 0 10 30 60 90 119
```

## preflight_000059

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000941_885215_preflight_000059.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000941_885215_preflight_000059.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000059.json --episodes 59
```

## pi05_evaluate_000059

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000942_220156_pi05_evaluate_000059.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000942_220156_pi05_evaluate_000059.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 59 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000059 --max-seconds 120.0 --execution-horizon 8 --seed 59 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000943_467092_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_000943_467092_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 59 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000059 --max-seconds 120.0 --execution-horizon 8 --seed 59 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000064

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001321_619274_preflight_000064.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001321_619274_preflight_000064.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000064.json --episodes 64
```

## pi05_evaluate_000064

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001321_988380_pi05_evaluate_000064.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001321_988380_pi05_evaluate_000064.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 64 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000064 --max-seconds 120.0 --execution-horizon 8 --seed 64 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001323_512659_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001323_512659_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 64 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000064 --max-seconds 120.0 --execution-horizon 8 --seed 64 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000066

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001454_068832_preflight_000066.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001454_068832_preflight_000066.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000066.json --episodes 66
```

## pi05_evaluate_000066

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001454_388667_pi05_evaluate_000066.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001454_388667_pi05_evaluate_000066.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 66 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000066 --max-seconds 120.0 --execution-horizon 8 --seed 66 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001455_502932_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001455_502932_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 66 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000066 --max-seconds 120.0 --execution-horizon 8 --seed 66 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000073

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001833_659329_preflight_000073.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001833_659329_preflight_000073.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000073.json --episodes 73
```

## pi05_evaluate_000073

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001833_997429_pi05_evaluate_000073.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001833_997429_pi05_evaluate_000073.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 73 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000073 --max-seconds 120.0 --execution-horizon 8 --seed 73 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001835_095528_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_001835_095528_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 73 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000073 --max-seconds 120.0 --execution-horizon 8 --seed 73 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000074

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002005_576289_preflight_000074.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002005_576289_preflight_000074.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000074.json --episodes 74
```

## pi05_evaluate_000074

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002005_908898_pi05_evaluate_000074.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002005_908898_pi05_evaluate_000074.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 74 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000074 --max-seconds 120.0 --execution-horizon 8 --seed 74 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002006_989784_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002006_989784_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 74 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000074 --max-seconds 120.0 --execution-horizon 8 --seed 74 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000075

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002146_725132_preflight_000075.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002146_725132_preflight_000075.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000075.json --episodes 75
```

## pi05_evaluate_000075

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002147_036339_pi05_evaluate_000075.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002147_036339_pi05_evaluate_000075.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 75 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000075 --max-seconds 120.0 --execution-horizon 8 --seed 75 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002148_148153_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002148_148153_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 75 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000075 --max-seconds 120.0 --execution-horizon 8 --seed 75 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000084

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002313_663971_preflight_000084.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002313_663971_preflight_000084.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000084.json --episodes 84
```

## pi05_evaluate_000084

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002313_969310_pi05_evaluate_000084.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002313_969310_pi05_evaluate_000084.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 84 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000084 --max-seconds 120.0 --execution-horizon 8 --seed 84 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002315_054912_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002315_054912_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 84 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000084 --max-seconds 120.0 --execution-horizon 8 --seed 84 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## visual_review_ep57_h8

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002650_105156_visual_review_ep57_h8.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002650_105156_visual_review_ep57_h8.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/.venv/bin/python ops/contact_sheet.py --episode 57 --times 0 20 40 60 90 119
```

## preflight_000095

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002652_448830_preflight_000095.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002652_448830_preflight_000095.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000095.json --episodes 95
```

## pi05_evaluate_000095

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002652_747955_pi05_evaluate_000095.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002652_747955_pi05_evaluate_000095.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 95 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000095 --max-seconds 120.0 --execution-horizon 8 --seed 95 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002653_883786_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002653_883786_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 95 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000095 --max-seconds 120.0 --execution-horizon 8 --seed 95 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000097

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002835_011267_preflight_000097.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002835_011267_preflight_000097.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000097.json --episodes 97
```

## pi05_evaluate_000097

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002835_326582_pi05_evaluate_000097.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002835_326582_pi05_evaluate_000097.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 97 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000097 --max-seconds 120.0 --execution-horizon 8 --seed 97 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002836_422548_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_002836_422548_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 97 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000097 --max-seconds 120.0 --execution-horizon 8 --seed 97 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000099

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003108_346818_preflight_000099.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003108_346818_preflight_000099.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000099.json --episodes 99
```

## pi05_evaluate_000099

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003108_671114_pi05_evaluate_000099.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003108_671114_pi05_evaluate_000099.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 99 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000099 --max-seconds 120.0 --execution-horizon 8 --seed 99 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003109_823356_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003109_823356_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 99 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000099 --max-seconds 120.0 --execution-horizon 8 --seed 99 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000100

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003324_780588_preflight_000100.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003324_780588_preflight_000100.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000100.json --episodes 100
```

## pi05_evaluate_000100

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003325_087755_pi05_evaluate_000100.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003325_087755_pi05_evaluate_000100.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 100 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000100 --max-seconds 120.0 --execution-horizon 8 --seed 100 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003326_189133_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003326_189133_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 100 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000100 --max-seconds 120.0 --execution-horizon 8 --seed 100 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000106

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003531_904233_preflight_000106.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003531_904233_preflight_000106.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000106.json --episodes 106
```

## pi05_evaluate_000106

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003532_216268_pi05_evaluate_000106.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003532_216268_pi05_evaluate_000106.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 106 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000106 --max-seconds 120.0 --execution-horizon 8 --seed 106 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003533_319859_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003533_319859_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 106 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000106 --max-seconds 120.0 --execution-horizon 8 --seed 106 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## preflight_000120

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003641_178524_preflight_000120.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003641_178524_preflight_000120.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/preflight.py --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --fixtures /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/fixtures/validation20 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/preflight_000120.json --episodes 120
```

## pi05_evaluate_000120

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003641_498620_pi05_evaluate_000120.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003641_498620_pi05_evaluate_000120.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
bash /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/run_policy.sh --headless --episode-index 120 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000120 --max-seconds 120.0 --execution-horizon 8 --seed 120 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## isaac_engine_pi05

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003642_800998_isaac_engine_pi05.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003642_800998_isaac_engine_pi05.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/runtime/chopsticks
/home/dm/software/IsaacLab-2.3.2/isaaclab.sh -p scripts/inference/s6_policy_sim.py --policy-family pi05 --url http://127.0.0.1:8003 --execution-horizon 8 --max-seconds 120 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json --headless --episode-index 120 --output /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/validation20_120s/episode_000120 --max-seconds 120.0 --execution-horizon 8 --seed 120 --url http://127.0.0.1:8003 --split /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/configs/evaluation_frozen.json
```

## analyze_results

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003759_689882_analyze_results.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003759_689882_analyze_results.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/usr/bin/python3 /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/analyze_results.py
```

## final_audit

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003759_761433_final_audit.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003759_761433_final_audit.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/home/dm/Project/GreatBay/Wuji_openai/s6_act300_inference/.venv/bin/python /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/final_audit.py
```

## write_report

状态：PASS；[输出日志](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003811_689861_write_report.log)；[原始记录](/home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/runs/20261104_235002_final40000_h8/commands/20261105_003811_689861_write_report.json)。

```bash
cd /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference
/usr/bin/python3 /home/dm/Project/GreatBay/Wuji_openai/s6_pi05_300_inference/ops/write_report.py
```
