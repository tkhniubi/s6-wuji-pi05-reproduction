"""Entry point for new-only OpenPI data checks, statistics and configured-GPU training."""
import argparse
import dataclasses
import sys
from common import EXP, require_slurm
from pi_runtime import install


def main():
    require_slurm()
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['stats','check','train'])
    p.add_argument('--with-norm',action='store_true')
    p.add_argument('--exp-name',default='formal')
    p.add_argument('--steps',type=int,default=40000)
    p.add_argument('--interval',type=int,default=500)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    cfg=install()
    sys.path.insert(0,str(EXP/'pi05/tools'))
    if a.mode=='stats':
        import compute_norm_stats
        compute_norm_stats.main(cfg.name,batch_size=64,num_workers=6)
    elif a.mode=='check':
        import check_data
        sys.argv=[sys.argv[0]]+(['--with-norm'] if a.with_norm else [])
        check_data.main()
    else:
        import train
        train.main(dataclasses.replace(cfg,exp_name=a.exp_name,num_train_steps=a.steps,
                    eval_interval=a.interval,save_interval=a.interval,resume=a.resume))


if __name__=='__main__':
    main()
