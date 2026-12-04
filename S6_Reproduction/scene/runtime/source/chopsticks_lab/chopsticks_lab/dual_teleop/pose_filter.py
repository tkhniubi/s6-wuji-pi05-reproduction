"""Variable-timestamp One-Euro pose filtering for simulation Tracker input.

Uses the same adaptive-cutoff idea as Wuji PICO, with a real sample interval
instead of assuming its 90 Hz device. No prediction beyond the latest pose.
"""
import math
from .tracker044.transforms import Pose, bounded_pose_step, position_distance, angle_between


class AdaptivePoseFilter:
    def __init__(self, min_cutoff_hz=3., position_beta=6., rotation_beta=1.5,
                 derivative_cutoff_hz=1.):
        for name, value in locals().copy().items():
            if name == 'self': continue
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('invalid pose filter ' + name)
            if 'cutoff' in name and value == 0:
                raise ValueError('pose filter cutoff must be positive')
            setattr(self, name, float(value))
        self.reset()

    def reset(self, pose=None):
        self.pose = pose
        self.linear_derivative = (0., 0., 0.)
        self.angular_speed = 0.

    @staticmethod
    def _alpha(dt, cutoff):
        return 1. / (1. + 1. / (2. * math.pi * cutoff * dt))

    def update(self, pose, dt):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError('invalid pose filter interval')
        if self.pose is None:
            self.reset(pose)
            return pose
        if dt == 0:
            return self.pose
        if sum(a*b for a,b in zip(self.pose.orientation, pose.orientation)) < 0:
            pose = Pose(pose.position, tuple(-v for v in pose.orientation))
        a = self._alpha(dt, self.derivative_cutoff_hz)
        self.linear_derivative = tuple(
            a * (x-y)/dt + (1-a)*v
            for x, y, v in zip(pose.position, self.pose.position, self.linear_derivative))
        angle = angle_between(self.pose, pose)
        self.angular_speed = a * angle/dt + (1-a)*self.angular_speed
        p_alpha = self._alpha(dt, self.min_cutoff_hz + self.position_beta*math.hypot(*self.linear_derivative))
        r_alpha = self._alpha(dt, self.min_cutoff_hz + self.rotation_beta*self.angular_speed)
        self.pose = bounded_pose_step(self.pose, pose,
            p_alpha*position_distance(self.pose, pose), r_alpha*angle)
        return self.pose
