"""Bounded application-observation diagnostics, never input validity overrides."""
from collections import Counter, deque


class FrameQuality:
    def __init__(self):
        self.frames = self.accepted = self.arm = self.fingers = self.hand_reference = 0
        self.flags15 = [0]*26
        self.first = self.last = None
        self.intervals = deque(maxlen=256)
        self.invalid_run = self.max_invalid_run = 0
        self.processing_max = 0.
        self.last_reason = "no_frame"
        self.recent = deque(maxlen=1024)
        self.context_issue_counts = Counter()
        self.last_context_issues = []

    def observe(self, frame, result, receipt, processing_s):
        # Called only after structural validation and adapter evaluation.
        if self.first is None:
            self.first = receipt
        if self.last is not None and receipt >= self.last:
            self.intervals.append(receipt-self.last)
        self.last = receipt
        self.frames += 1
        self.accepted += int(result["accepted"])
        self.arm += int(result["arm_pose_valid"])
        self.fingers += int(result["finger_valid"])
        self.hand_reference += int(result["hand_reference_valid"])
        self.last_reason = result["reason"]
        self.recent.append((receipt, bool(result["accepted"])))
        while self.recent and self.recent[0][0] < receipt-3.:
            self.recent.popleft()
        # Diagnostics only: do not affect adapter/gate decisions.
        issues = []
        for key, expected, issue in (("present", True, "user_absent"),
                ("presence_known", True, "presence_unknown"), ("focused", True, "not_focused"),
                ("paused", False, "app_paused"), ("hand_active", True, "hand_inactive"),
                ("context_valid", True, "context_invalid")):
            if key in frame and frame[key] is not expected:
                issues.append(issue)
        if "hand_result" in frame and frame["hand_result"] < 0:
            issues.append("hand_result_failed")
        if any(pose["flags"] != 15 for pose in frame["joints"]):
            issues.append("joint_flags_incomplete")
        self.last_context_issues = issues
        self.context_issue_counts.update(issues)
        for i, pose in enumerate(frame["joints"]):
            self.flags15[i] += int(pose["flags"] == 15)
        self.invalid_run = 0 if result["accepted"] else self.invalid_run+1
        self.max_invalid_run = max(self.max_invalid_run, self.invalid_run)
        self.processing_max = max(self.processing_max, processing_s)

    def summary(self, elapsed_s, *, replay=False, now_s=None):
        def rate(count):
            return count/elapsed_s if elapsed_s > 0 and not replay else None
        intervals = sorted(self.intervals)
        now = self.last if now_s is None else now_s
        recent = [entry for entry in self.recent if now is not None and now-3. < entry[0] <= now]
        window = min(3., max(0., elapsed_s))
        return {
            "scope": "APPLICATION_OBSERVATIONS_NOT_HARDWARE_SAMPLE_RATE_OR_ONE_WAY_LATENCY",
            "structurally_valid_frame_observations": self.frames,
            "accepted_reference_frames": self.accepted,
            "arm_eligible_frames": self.arm, "finger_eligible_frames": self.fingers,
            "hand_reference_frames": self.hand_reference,
            "frame_observation_hz_over_capture_wall": rate(self.frames),
            "accepted_reference_hz_over_capture_wall": rate(self.accepted),
            "arm_eligible_hz_over_capture_wall": rate(self.arm),
            "finger_eligible_hz_over_capture_wall": rate(self.fingers),
            "hand_reference_hz_over_capture_wall": rate(self.hand_reference),
            "per_joint_flags15_counts": list(self.flags15),
            "per_joint_flags15_denominator": self.frames,
            "flags15_is_not_full_context_or_unit_quaternion_acceptance": True,
            "first_frame_receipt_monotonic_s": self.first,
            "last_frame_receipt_monotonic_s": self.last,
            "recent_arrival_interval_count": len(intervals),
            "recent_arrival_p95_s": intervals[min(len(intervals)-1, int(.95*len(intervals)))] if intervals else None,
            "max_consecutive_rejected_frame_observations": self.max_invalid_run,
            "max_adapter_processing_s": self.processing_max,
            "last_frame_reason": self.last_reason,
            "last_context_issues": list(self.last_context_issues),
            "context_issue_counts_overlapping": dict(self.context_issue_counts),
            "last_frame_age_s": max(0., now-self.last) if not replay and now is not None and self.last is not None else None,
            "recent_rates": {"window_s": window, "rx_hz": len(recent)/window if window and not replay else None,
                "reference_hz": sum(entry[1] for entry in recent)/window if window and not replay else None,
                "scope": "BOUNDED_RECENT_APPLICATION_OBSERVATIONS_NOT_SENSOR_HZ"},
            "live_hardware_or_motion_verified": False}
