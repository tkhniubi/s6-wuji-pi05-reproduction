#!/bin/bash
#SBATCH --job-name=TKH_s6_300_prep
#SBATCH --comment=TKH:s6:300-20261101:prepare
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --export=ALL
#SBATCH --chdir=/public_hw/home/eng_ywang/TKH/s6
#SBATCH --output=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.out
#SBATCH --error=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.err
set -eo pipefail
source /public_hw/home/eng_ywang/TKH/s6/config/batch-env.sh
source /public_hw/home/eng_ywang/TKH/s6/experiments/act/config/act-env.sh
set -u
tkh_exp="$TKH_S6_ROOT/experiments/s6_300_20261101"
tkh_act_python="$TKH_S6_ROOT/experiments/act/.venv/bin/python"
tkh_pi_python="$TKH_S6_ROOT/code/wuji-openpi/.venv/bin/python"
export JAX_PLATFORMS=cpu
/opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_act_python" "$tkh_exp/tools/audit_data.py"
/opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_act_python" "$tkh_exp/act/tools/prepare_data.py" --workers 6
# OpenPI uses its original model/tokenizer caches, independently from ACT.
export HF_HOME="$TKH_S6_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
/opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_pi_python" "$tkh_exp/pi05/tools/verify_assets.py"
/opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_pi_python" "$tkh_exp/tools/pi_entry.py" check
/opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_pi_python" "$tkh_exp/tools/pi_entry.py" stats
/opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_pi_python" "$tkh_exp/tools/pi_entry.py" check --with-norm
/opt/gridview/slurm/bin/srun --ntasks=1 /usr/bin/python3 "$tkh_exp/tools/preflight_contract.py" ready
