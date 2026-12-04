"""A separate Orbax manager keeps the best checkpoint safe from latest retention."""
from pathlib import Path
from common import EXP, read, write, sha


class BestCheckpoint:
    def __init__(self,config,loader):
        from openpi.training import checkpoints
        self.config,self.loader=config,loader
        self.record=Path(config.checkpoint_dir)/'best_validation.json'
        self.score=read(self.record)['flow_loss'] if self.record.exists() else float('inf')
        target=Path(config.checkpoint_dir)/'best'
        self.manager,_=checkpoints.initialize_checkpoint_dir(target,keep_period=None,overwrite=False,resume=target.exists())
        repro=Path(config.checkpoint_dir)/'repro_new'
        import shutil
        repro.mkdir(exist_ok=True)
        files=[EXP/'config/settings.json',EXP/'config/split.json']
        files.extend(p for folder in ['tools','pi05/tools'] for p in (EXP/folder).glob('*.py'))
        for p in files:
            relative=p.relative_to(EXP)
            dst=repro/relative
            dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.exists():
                assert sha(dst)==sha(p), ('Resume source changed',relative)
            else:
                shutil.copy2(p,dst)

    def consider(self,state,validation):
        from openpi.training import checkpoints
        if validation['flow_loss'] < self.score:
            self.score=validation['flow_loss']
            checkpoints.save_state(self.manager,state,self.loader,int(state.step))
            self.manager.wait_until_finished()
            write(self.record,validation)

    def finish(self):
        self.manager.wait_until_finished()

    def latest_saved(self,manager,step):
        manager.wait_until_finished()
        write(Path(self.config.checkpoint_dir)/'checkpoint_status.json',dict(status='PASS',step=step))

