"""SAT1 simulation arms and independent human-glove gates; no robot outputs."""
import math
import time

from .input import HandInbox, SIDES, decode_hand
from .sat1_coordinator import Sat1Coordinator, DIRECTION_REFERENCE


_UNSET = object()


class Sat1SimAdapter:
    def __init__(self, settings, *, control_side='right', glove_sides=(), allow_synthetic=False,
                 glove_confidence_policy=_UNSET, glove_min_confidence=_UNSET):
        glove_sides = tuple(glove_sides)
        if any(s not in SIDES for s in glove_sides) or len(set(glove_sides)) != len(glove_sides):
            raise ValueError('invalid glove side selection')
        self.engine = Sat1Coordinator(settings['base_from_world_xyzw'],
            control_side=control_side, mapping_ready=settings['mapping_ready'],
            translation_scale=settings['position_scale'],
            input_filter_tau_s=settings.get('filter_tau_s', .04),
            upper_reference=settings.get('upper_reference', DIRECTION_REFERENCE),
            adaptive_filter=settings.get('adaptive_pose_filter'),
            max_tracking_distance=settings.get('max_tracking_distance_m', .15))
        self.hands = HandInbox(allow_synthetic=allow_synthetic)
        self.glove_sides = tuple(glove_sides)
        self.require_gloves = bool(glove_sides)
        self.hand_enabled = {s:False for s in SIDES}
        self.hand_sessions = {s:None for s in SIDES}
        self.hands_enabled = False
        self.hand_rejects = 0
        self.confidence_policy = (settings.get('glove_confidence_policy', 'record')
                                  if glove_confidence_policy is _UNSET else glove_confidence_policy)
        if self.confidence_policy not in ('record', 'strict'):
            raise ValueError('invalid glove confidence policy')
        self.min_confidence = (settings.get('glove_min_confidence', .9)
                               if glove_min_confidence is _UNSET else glove_min_confidence)
        if (type(self.min_confidence) not in (int, float)
                or not math.isfinite(self.min_confidence) or not 0 <= self.min_confidence <= 1):
            raise ValueError('invalid glove quality threshold')
        self.hand_reasons = {s:'OFF' for s in SIDES}

    @property
    def arm_enabled(self): return self.engine.arm_enabled

    @property
    def rejects(self): return self.engine.rejects + self.hand_rejects

    def set_master_enabled(self, enabled, now):
        changed = bool(enabled) != self.engine.master_enabled
        if not self.engine.set_master_enabled(enabled, now):
            return False
        if changed:
            # TP is not a sequence-watermark reset or permission to reuse a
            # cached pre-TP sample. The sender clock is local host monotonic.
            self.hands.valid_after = now
        if not enabled:
            for side in SIDES: self.set_hand_enabled(side, False, now)
        return True

    def set_arm_enabled(self, side, enabled, now=None):
        return self.engine.set_arm_enabled(side, enabled, time.monotonic() if now is None else now)

    def hand_readiness(self, side, now):
        if side not in SIDES:
            raise ValueError('invalid hand side')
        sample = self.hands.samples.get(side)
        fresh = self.hands.fresh_side(side,now)
        # Match the existing simulation input policy: record preserves the SDK
        # confidence for diagnosis; only explicit strict mode gates on quality.
        quality_warning = fresh and sample.confidence < self.min_confidence
        reason = ('TP_OFF' if not self.engine.master_enabled else
                  'G_PROFILE_BLOCKED' if side not in self.glove_sides else
                  'G_MISS_OR_STALE' if not fresh else
                  'G_LOW_QUALITY' if self.confidence_policy == 'strict' and quality_warning else 'READY')
        return dict(ready=reason=='READY',reason=reason,
                    confidence_min=sample.confidence if sample else None,
                    policy=self.confidence_policy,threshold=self.min_confidence,
                    quality_warning=quality_warning)

    def set_hand_enabled(self, side, enabled, now):
        if side not in SIDES:
            raise ValueError('invalid hand side')
        if enabled:
            status = self.hand_readiness(side,now)
            if not status['ready']:
                self.hand_enabled[side] = False
                self.hand_reasons[side] = status['reason']
                self.hands_enabled = any(self.hand_enabled.values())
                return False
            self.hand_sessions[side] = self.hands.samples[side].session
        else:
            self.hand_sessions[side] = None
        self.hand_enabled[side] = bool(enabled)
        self.hand_reasons[side] = 'FOLLOWING' if enabled else 'OFF'
        self.hands_enabled = any(self.hand_enabled.values())
        return True

    def hand_active(self, side, now):
        if not self.hand_enabled[side]: return False
        status = self.hand_readiness(side,now)
        if not status['ready'] or self.hands.samples[side].session != self.hand_sessions[side]:
            self.hand_enabled[side] = False
            self.hand_reasons[side] = status['reason'] if not status['ready'] else 'G_REBOUND'
            self.hands_enabled = any(self.hand_enabled.values())
            return False
        return True

    def hand(self, data, now):
        try:
            sample = decode_hand(data, allow_synthetic=self.hands.allow_synthetic)
            # Observe a previous-frame timeout BEFORE replacing its cache. A
            # fresh frame after a gap may restore READY, never silently ON.
            self.hand_active(sample.side, now)
            self.hands.receive(data,now)
            # Check each accepted datagram, including intermediate low-quality
            # or changed-session data in one physics interval's receive batch.
            self.hand_active(sample.side, now)
            return True
        except (ValueError, TypeError, KeyError):
            self.hand_rejects += 1
            return False

    def feedback(self, poses, now, upper_arm_directions=None, *, upper_arm_orientations=None):
        self.engine.feedback(poses,now,upper_arm_directions,upper_arm_orientations=upper_arm_orientations)

    def sim_snapshot(self, poses, tracker_packets, glove_packets, now, upper_arm_directions=None,
                     *, upper_arm_orientations=None):
        self.feedback(poses,now,upper_arm_directions,upper_arm_orientations=upper_arm_orientations)
        for data in glove_packets: self.hand(data,now)
        # Process validity/context changes in arrival order, even if a later
        # packet in this batch recovers. This updates only input state: the
        # runner still solves one latest target per control tick. Skipping an
        # intermediate missing/rebound source would silently keep its gate ON.
        for data in tracker_packets: self.engine.tracker(data,now)

    def tracker(self, data, now): return self.engine.tracker(data,now)

    def step(self, now):
        for side in SIDES: self.hand_active(side,now)
        return self.engine.step(now)

    def reset_tracker(self, now): self.engine.reset_tracker(now)

    def reset_scene(self, now):
        if not self.engine.reset_scene(now):
            return False
        self.hands.valid_after = now  # retain the per-glove sequence watermark
        for side in SIDES: self.set_hand_enabled(side,False,now)
        return True

    def enable_hands(self, enabled, now):
        for side in SIDES: self.set_hand_enabled(side,enabled,now)

    def readiness(self, now):
        return dict(arms={s:self.engine.readiness(s,now) for s in SIDES},
                    hands={s:self.hand_readiness(s,now) for s in SIDES})
