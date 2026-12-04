#!/bin/bash
#SBATCH --job-name=TKH_s6_300_control
#SBATCH --comment=TKH:s6:300-20261101:control-test
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --export=ALL
#SBATCH --chdir=/public_hw/home/eng_ywang/TKH/s6
#SBATCH --output=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.out
#SBATCH --error=/public_hw/home/eng_ywang/TKH/s6/experiments/s6_300_20261101/logs/%x-%j.err
set -eo pipefail
source /public_hw/home/eng_ywang/TKH/s6/config/batch-env.sh
set -u
tkh_exp="$TKH_S6_ROOT/experiments/s6_300_20261101"
/opt/gridview/slurm/bin/srun --ntasks=1 /usr/bin/python3 "$tkh_exp/tools/test_control.py"
/usr/bin/python3 "$tkh_exp/tools/finish_cpu_tests.py"
