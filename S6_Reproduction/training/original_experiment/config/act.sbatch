#!/bin/bash
#SBATCH --job-name=TKH_s6_300_act
#SBATCH --comment=TKH:s6:300-20261101:act
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=304G
#SBATCH --time=1-00:00:00
#SBATCH --export=ALL
#SBATCH --chdir=/public_hw/home/eng_ywang/TKH/s6
#SBATCH --output=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.out
#SBATCH --error=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.err
set -eo pipefail
source /public_hw/home/eng_ywang/TKH/s6/config/batch-env.sh
source /public_hw/home/eng_ywang/TKH/s6/experiments/act/config/act-env.sh
set -u
tkh_exp="$TKH_S6_ROOT/experiments/s6_300_20261101"
tkh_python="$TKH_S6_ROOT/experiments/act/.venv/bin/python"
tkh_phase="${1:?smoke or formal}"
if [[ "$tkh_phase" == smoke ]]; then
    /usr/bin/python3 "$tkh_exp/tools/preflight_contract.py" ready
elif [[ "$tkh_phase" == formal ]]; then
    /usr/bin/python3 "$tkh_exp/tools/preflight_contract.py" formal --model act
else
    exit 2
fi
tkh_local_cache="$(mktemp -d "/dev/shm/tkh-act-${UID}-${SLURM_JOB_ID}.XXXXXX")"
tkh_cleanup_300() {
    tkh_result=$?
    if [[ "$tkh_local_cache" == /dev/shm/tkh-act-"${UID}"-"${SLURM_JOB_ID}".* ]]; then
        rm -rf -- "$tkh_local_cache"
    fi
    tkh_act_cleanup_tmp
    return "$tkh_result"
}
trap tkh_cleanup_300 EXIT
export TKH_300_ACT_CACHE="$tkh_local_cache/data224_v1"
/opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_python" "$tkh_exp/tools/stage_act_cache.py" --destination "$TKH_300_ACT_CACHE"
tkh_run_ddp() {
    /opt/gridview/slurm/bin/srun --ntasks=1 "$tkh_python" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 "$tkh_exp/act/tools/train_ddp.py" "$@"
}
if [[ "$tkh_phase" == smoke ]]; then
    tkh_run_ddp --run-dir "$tkh_exp/act/runs/smoke" --steps 50 --interval 50 --smoke
    tkh_run_ddp --run-dir "$tkh_exp/act/runs/smoke" --steps 100 --interval 50 --smoke --resume
    tkh_run_ddp --run-dir "$tkh_exp/act/runs/smoke" --steps 100 --interval 50 --smoke --resume --reload-check-only
    /usr/bin/python3 "$tkh_exp/tools/preflight_contract.py" smoke --model act
else
    tkh_run_ddp --run-dir "$tkh_exp/act/runs/formal" --steps 40000 --interval 500
    tkh_run_ddp --run-dir "$tkh_exp/act/runs/formal" --steps 40000 --interval 500 --resume --reload-check-only
fi
