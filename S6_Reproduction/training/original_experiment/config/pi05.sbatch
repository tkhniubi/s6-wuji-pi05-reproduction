#!/bin/bash
#SBATCH --job-name=TKH_s6_300_pi05
#SBATCH --comment=TKH:s6:300-20261101:pi05
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --export=ALL
#SBATCH --chdir=/public_hw/home/eng_ywang/TKH/s6/code/wuji-openpi
#SBATCH --output=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.out
#SBATCH --error=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.err
set -eo pipefail
source /public_hw/home/eng_ywang/TKH/s6/config/batch-env.sh
set -u
tkh_exp="$TKH_S6_ROOT/experiments/s6_300_20261101"
tkh_python="$TKH_S6_ROOT/code/wuji-openpi/.venv/bin/python"
tkh_phase="${1:?smoke or formal}"
export SLURM_EXPORT_ENV=ALL OMP_NUM_THREADS=2
tkh_tmp="$(mktemp -d "/tmp/tkh-pi300-${UID}-${SLURM_JOB_ID}.XXXXXX")"
export TMPDIR="$tkh_tmp" TMP="$tkh_tmp" TEMP="$tkh_tmp"
trap 'rm -rf -- "$tkh_tmp"' EXIT
if [[ "$tkh_phase" == smoke ]]; then
    /usr/bin/python3 "$tkh_exp/tools/preflight_contract.py" ready
    /opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_python" "$tkh_exp/tools/pi_entry.py" train --exp-name smoke --steps 50 --interval 50
    /opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_python" "$tkh_exp/tools/pi_entry.py" train --exp-name smoke --steps 100 --interval 50 --resume
    /usr/bin/python3 "$tkh_exp/tools/preflight_contract.py" smoke --model pi05
elif [[ "$tkh_phase" == formal ]]; then
    /usr/bin/python3 "$tkh_exp/tools/preflight_contract.py" formal --model pi05
    /opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_python" "$tkh_exp/tools/pi_entry.py" train --exp-name formal --steps 40000 --interval 500
else
    exit 2
fi
