"""Movable read-only operator status display; no robot-control callback."""
from __future__ import annotations

import math
import time


def status_text(*, armed, reason, clutch_held, hand_packets, control_mode, input_mode, hand_age_s,
                tracker_packets=None, tracker_age_s=None, wrist_trim_direction=None, wrist_trim_offset_m=0., wrist_trim_xyz=None, wrist_trim_decision="HOLD"):
    """Pure presentation: never infer motion from packet arrival or hand pose."""
    hand_age = "NONE" if hand_age_s is None else f"{max(0., hand_age_s)*1000:.0f} ms"
    tracker_age = "NONE" if tracker_age_s is None else f"{max(0., tracker_age_s)*1000:.0f} ms"
    input_lines = []
    if control_mode in ("arm_only", "arm_and_hand"):
        count = "NONE" if tracker_packets is None else tracker_packets
        input_lines.append(f"Rx tracker packets: {count} | Receipt age: {tracker_age}")
    if control_mode != "arm_only":
        input_lines.append(f"Rx hand packets: {hand_packets} | Receipt age: {hand_age}")
    input_details = "\n".join(input_lines)
    wrist = ""
    if wrist_trim_direction is not None:
        wrist = f"\nWRIST: {('UP' if wrist_trim_direction > 0 else 'DOWN') if wrist_trim_direction else 'HOLD'} | offset {wrist_trim_offset_m*1000:.1f} mm\nUp/Down: wrist independent of F8; F9 stops both\n"
        if wrist_trim_xyz is not None:
            wrist = f"\nWRIST: {'MOVING' if wrist_trim_direction else 'HOLD'} | XYZ mm: " + ", ".join(f"{v*1000:.1f}" for v in wrist_trim_xyz) + "\nUp/Down Z | Left/Right X | Home/End Y\nF8 fingers only; F9 stops both\n"
            wrist += f"Target update: {wrist_trim_decision if wrist_trim_direction else 'HOLD'}\n"
    return (
        ("HAND ACTIVE" if armed else "HAND HOLD") + (" | WRIST MOVING" if wrist_trim_direction else " | WRIST HOLD") if wrist_trim_direction is not None else ("INPUT CONTROL ACTIVE" if armed else "INPUT CONTROL PAUSED"),
        f"Reason: {reason}\nMode: {control_mode} | Input: {input_mode}\n"
        f"F8: {'HELD' if clutch_held else 'RELEASED'}\n{input_details}\n"
        "F8 hold/release | F9 pause only\nF10 reanchor active hold | F12 quit\n"
        f"{wrist}SIMULATION ONLY - TASK SUCCESS NOT VERIFIED",
    )


class StatusPanel:
    """Updates at most 10 Hz; draggable/collapsible/resizable, no control buttons.

    Window layout interactions never arm or reanchor. Keyboard and application
    focus protections remain the responsibility of the simulation input loop.
    """

    def __init__(self):
        import omni.ui as ui
        self._last_update = -math.inf
        self.update_count = 0
        flags = (ui.WINDOW_FLAGS_NO_FOCUS_ON_APPEARING | ui.WINDOW_FLAGS_NO_SAVED_SETTINGS |
                 ui.WINDOW_FLAGS_NO_DOCKING | ui.WINDOW_FLAGS_NO_CLOSE)
        self._window = ui.Window("Simulation Input Status", width=440, height=218,
                                 position_x=20, position_y=75, flags=flags)
        with self._window.frame:
            with ui.VStack(spacing=6):
                self._headline = ui.Label("INPUT CONTROL PAUSED", height=28,
                                          style={"font_size": 19, "color": 0xFF66CCFF})
                self._details = ui.Label("Waiting for simulation initialization...", word_wrap=False,
                                         style={"font_size": 14})

    def update(self, *, wall_time_s=None, **state):
        now = time.monotonic() if wall_time_s is None else wall_time_s
        if not math.isfinite(now):
            raise ValueError("status panel clock must be finite")
        if now - self._last_update < .1:
            return False
        self._last_update = now
        title, detail = status_text(**state)
        self._headline.text = title
        self._headline.style = {"font_size": 19, "color": 0xFF77DD77 if state["armed"] else 0xFF66CCFF}
        self._details.text = detail
        self.update_count += 1
        return True

    def close(self):
        self._window.destroy()
