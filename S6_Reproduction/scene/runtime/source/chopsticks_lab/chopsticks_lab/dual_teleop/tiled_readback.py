"""Fast CPU detiling for the CPU-physics teleop profile (Isaac Lab 2.3).

Rendering still uses RTX. NumPy copies rectangular tiles in C instead of running
the per-pixel Warp CPU kernel. Each returned batch owns its image memory.
"""
def detile(buffer, count, height, width):
    import math
    import numpy as np
    cols=math.ceil(math.sqrt(count));rows=math.ceil(count/cols)
    values=np.asarray(buffer).reshape(rows,height,cols,width,-1)
    return values.transpose(0,2,1,3,4).reshape(rows*cols,height,width,-1)[:count].copy()


def make_tiled_camera(cfg):
    from isaaclab.sensors import TiledCamera

    class TeleopTiledCamera(TiledCamera):
        def _update_buffers_impl(self, env_ids):
            if self.device != 'cpu':
                return super()._update_buffers_impl(env_ids)
            import torch
            self._frame[env_ids]+=1
            if self.cfg.update_latest_camera_pose:self._update_poses(env_ids)
            for name,annotator in self._annotators.items():
                if name not in ('rgba','distance_to_image_plane'):
                    raise ValueError('teleop CPU detiling supports RGB and optical depth only')
                buffer=annotator.get_data()
                if isinstance(buffer,dict):buffer=buffer['data']
                images=detile(buffer,self._view.count,self.cfg.height,self.cfg.width)
                self._data.output[name]=torch.from_numpy(images)
                if name=='rgba':self._data.output['rgb']=self._data.output[name][...,:3]
    return TeleopTiledCamera(cfg)
