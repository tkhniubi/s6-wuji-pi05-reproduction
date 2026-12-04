"""Meaningful CPU/Gloo test of the configured-rank loss gradients and sample partitioning."""
import os
import sys
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from common import EXP,SETTINGS,read,write,require_slurm
sys.path.insert(0,str(EXP/'act/tools'))
from ddp_core import GlobalBatches,global_loss


class TinyLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.tensor([0.2,-0.1,0.4],dtype=torch.float64))

    def forward(self,x,target,mask):
        prediction=x@self.weight
        return global_loss(((prediction-target).abs()*mask).sum(),mask.sum(),prediction.square().mean())[0]


def main():
    require_slurm()
    torch.set_num_threads(1)
    dist.init_process_group('gloo')
    rank,world=dist.get_rank(),dist.get_world_size()
    assert world==read(SETTINGS)['gpus_per_job']
    model=TinyLoss()
    ddp=DDP(model)
    x=torch.arange(24,dtype=torch.float64).reshape(8,3)/23
    target=torch.linspace(-0.5,1.0,8,dtype=torch.float64)
    mask=torch.tensor([1,0,1,1,1,0,0,1],dtype=torch.float64)
    local_count=len(x)//world
    indices=slice(rank*local_count,(rank+1)*local_count)
    loss=ddp(x[indices],target[indices],mask[indices])
    loss.backward()
    ref=TinyLoss()
    pred=x@ref.weight
    expected=((pred-target).abs()*mask).sum()/mask.sum()+10*pred.square().mean()
    expected.backward()
    torch.testing.assert_close(model.weight.grad,ref.weight.grad,rtol=1e-12,atol=1e-12)
    error=float((model.weight.grad-ref.weight.grad).abs().max())
    torch.optim.SGD(model.parameters(),lr=.01).step()
    parameters=[torch.empty_like(model.weight) for _ in range(world)]
    dist.all_gather(parameters,model.weight.detach())
    assert all(torch.equal(parameters[0],v) for v in parameters)
    # Global drop-last, no rank duplication, and resume uses the SAME epoch permutation.
    sampler=GlobalBatches(145,64,rank,world,20261101,epoch=3)
    local=list(sampler)
    gathered=[None]*world
    dist.all_gather_object(gathered,local)
    all_ids=[v for part in gathered for batch in part for v in batch]
    assert len(all_ids)==len(set(all_ids))==128
    assert list(GlobalBatches(145,64,rank,world,20261101,epoch=3,offset=64))==local[1:]
    if rank==0:
        write(EXP/'records/ddp_core_test.json',dict(status='PASS',world_size=world,
              loss_gradient_max_difference=error,unequal_valid_counts=True,
              all_replicas_identical_after_update=True,global_batch=64,local_batch=64//world,
              unique_samples_per_epoch=128,resume_sampler_order_identical=True))
    dist.destroy_process_group()


if __name__=='__main__':
    main()
