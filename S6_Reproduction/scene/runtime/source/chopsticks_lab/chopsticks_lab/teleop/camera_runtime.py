"""Bounded RGB sample accounting. No Isaac, ROS, camera SDK or transport imports."""
from __future__ import annotations

from collections import deque
import math


class LatestRGBPair:
    """One owned D405/D455 pair; timings retain at most 256 observations.

    A pair is a synchronous render sample, not two physical exposures. Replacing
    a pair is expected latest-frame behavior, never a recording completeness claim.
    """

    def __init__(self):
        self.latest = None
        self.count = 0
        self.first_wall = self.last_wall = None
        self.first_step = self.last_step = None
        self.last_sim_time = None
        self.costs = {key: {"total_s": 0., "max_s": 0., "recent_s": deque(maxlen=256)}
                      for key in ("sensor_refresh", "host_copy", "preview_upload")}
        self.buffer_bytes = 0

    def publish(self, frames, *, step, sim_time_s, wall_time_s, refresh_s, copy_s):
        if set(frames) != {"D405", "D455"}:
            raise ValueError("a fresh RGB pair needs exactly D405 and D455")
        if type(step) is not int or step <= 0 or (self.last_step is not None and step <= self.last_step):
            raise ValueError("RGB completed physics ticks must increase")
        if (not math.isfinite(sim_time_s) or sim_time_s <= 0 or not math.isfinite(wall_time_s)
                or (self.last_wall is not None and wall_time_s <= self.last_wall)
                or (self.last_sim_time is not None and sim_time_s <= self.last_sim_time)):
            raise ValueError("RGB simulation and monotonic wall timestamps must be finite and increasing")
        for image in frames.values():
            if len(image.shape) != 3 or image.shape[-1] != 3 or str(image.dtype) != "uint8":
                raise ValueError("RGB cache requires HxWx3 uint8 arrays")
        # Validate the whole sample before changing counters or cost accumulators.
        if any(not math.isfinite(value) or value < 0 for value in (refresh_s, copy_s)):
            raise ValueError("invalid RGB cost sample")
        for name, value in (("sensor_refresh", refresh_s), ("host_copy", copy_s)):
            self.add_cost(name, value)
        self.count += 1
        if self.first_wall is None:
            self.first_wall, self.first_step = wall_time_s, step
        self.last_wall, self.last_step = wall_time_s, step
        self.last_sim_time = sim_time_s
        self.buffer_bytes = sum(image.nbytes for image in frames.values())
        self.latest = {"frames": frames, "pair_sequence": self.count, "completed_physics_step": step,
                       "sim_time_s": sim_time_s, "acquired_wall_monotonic_s": wall_time_s}

    def add_cost(self, name, value):
        if name not in self.costs or not math.isfinite(value) or value < 0:
            raise ValueError("invalid RGB cost sample")
        row = self.costs[name]
        row["total_s"] += value
        row["max_s"] = max(row["max_s"], value)
        row["recent_s"].append(value)

    def summary(self, *, scheduled_hz, loop_wall_s, sim_seconds, render_calls, snapshot_written=False,
                media_output_enabled=False):
        if loop_wall_s <= 0 or not math.isfinite(loop_wall_s):
            raise ValueError("RGB measurement needs positive loop wall time")
        sample_span = None if self.count < 2 else self.last_wall-self.first_wall
        costs = {}
        for name, row in self.costs.items():
            recent = sorted(row["recent_s"])
            costs[name] = {"total_s": row["total_s"], "max_s": row["max_s"],
                           "recent_sample_count": len(recent),
                           "recent_p95_s": recent[math.ceil(.95*len(recent))-1] if recent else None}
        return {"paired_samples": self.count, "scheduled_hz_simulation_time": scheduled_hz,
                "measured_pair_fps_wall": (self.count-1)/sample_span if sample_span else None,
                "pair_timestamp_span_wall_s": sample_span,
                "pairs_per_loop_wall_s_including_warmup": self.count/loop_wall_s,
                "render_calls_per_loop_wall_s": render_calls/loop_wall_s,
                "display_presentation_fps_measured": False,
                "real_time_factor": sim_seconds/loop_wall_s,
                "first_completed_step": self.first_step, "last_completed_step": self.last_step,
                "latest_pair_capacity": 1, "latest_buffer_bytes": self.buffer_bytes,
                "timing_sample_capacity": 256, "costs": costs,
                "host_copy_scope": "RGB_TENSOR_CPU_NUMPY_OWNED_COPY_WITH_SYNC; BACKEND_GPU_READBACK_MAY_BE_IN_SENSOR_REFRESH_NOT_ISOLATED",
                "depth_enabled": False, "media_recording": False, "media_network_output": bool(media_output_enabled),
                "headset_video_delivery_verified": False,
                "pixel_data_written_to_disk": bool(snapshot_written), "per_frame_pixel_recording": False,
                "real_camera_or_calibration_verified": False}
