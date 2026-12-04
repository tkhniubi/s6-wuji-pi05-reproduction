#!/bin/bash
#SBATCH --job-name=TKH_s6_300_tests
#SBATCH --comment=TKH:s6:300-20261101:cpu-tests
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --export=ALL
#SBATCH --chdir=/public_hw/home/eng_ywang/TKH/s6
#SBATCH --output=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.out
#SBATCH --error=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.err
set -eo pipefail
source /public_hw/home/eng_ywang/TKH/s6/config/batch-env.sh
source /public_hw/home/eng_ywang/TKH/s6/experiments/act/config/act-env.sh
set -u
tkh_exp="$TKH_S6_ROOT/experiments/s6_300_20261101"
export JAX_PLATFORMS=cpu SLURM_EXPORT_ENV=ALL OMP_NUM_THREADS=1
/opt/gridview/slurm/bin/srun --ntasks=1 /usr/bin/python3 "$tkh_exp/tools/test_control.py"
/opt/gridview/slurm/bin/srun --ntasks=1 "$TKH_S6_ROOT/experiments/act/.venv/bin/python" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 "$tkh_exp/tools/test_ddp_core.py"
/opt/gridview/slurm/bin/srun --ntasks=1 "$TKH_S6_ROOT/code/wuji-openpi/.venv/bin/python" "$tkh_exp/tools/test_pi_config.py"
/usr/bin/python3 "$tkh_exp/tools/finish_cpu_tests.py"
