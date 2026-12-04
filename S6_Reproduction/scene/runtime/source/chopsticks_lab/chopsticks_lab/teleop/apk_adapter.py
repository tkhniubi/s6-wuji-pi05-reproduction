"""Strict reviewed Focus Vision 0.3.3/0.3.5/0.3.6 -> simulation Tracker input.

Pure computation: no sockets, SDK, Isaac, robot output or remote arm commands.
The caller must verify/load the frozen vendor module and immediately send its
own localhost pause when ``result.invalidate`` is true. A fresh generation on
recovery additionally freezes TeleopMapper even if that pause datagram is lost.
APK IDs are unauthenticated runtime claims. A receiver-side right-wrist binding
is a local operator assertion, not hardware authentication or arm permission.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import uuid

from .protocol import SCHEMA, PacketError, TrackerPacket, finite_number, parse_packet
from .apk_binding import ReceiverRoleBinding

APP_VERSION = "0.3.3"
RECEIVER_APP_VERSION = "0.3.5"
# Keep the singular constant stable for legacy 0.3.5 fixture consumers. 0.3.6
# was separately reviewed against frozen PoseTelemetry/TrackerDebugApp: its
# native diagnostic probe is not the UDP source, and the role/wire contract is
# unchanged. A future diagnostic or sender version is not implicitly trusted.
RECEIVER_APP_VERSIONS = (RECEIVER_APP_VERSION, "0.3.6")
SUPPORTED_APP_VERSIONS = (APP_VERSION, *RECEIVER_APP_VERSIONS)
MAX_DATAGRAM_BYTES = 60000
MAX_CONTEXTS = 128
MAX_GENERATIONS = 4096
TIME_CONSISTENCY_TOLERANCE_S = 1e-6
POSE_SCOPE = "selected_tracker_complete_pose_observations_not_sensor_samples"
INPUT_TIME_SOURCE = "unity_realtime_application_observation_not_sensor_time"
ROLE_SOURCE = "operator_confirmation_not_runtime_role"
RECEIVER_ROLE_MODE = "receiver_configured"
RECEIVER_ROLE_SOURCE = "receiver_configuration_not_headset_confirmation"


@dataclass(frozen=True)
class ApkAdaptResult:
    # Accepted means structurally accepted by the vendor wire gate, not control.
    accepted: bool
    eligible: bool
    reason: str
    packet: TrackerPacket | None = None
    invalidate: bool = False
    context_changed: bool = False


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


class ApkAdapter:
    """One selected sender stream, with explicit no-auto-arm recovery semantics.

    ``adapt(bytes, received_monotonic_s)`` emits each new complete observation
    once. ``poll(now_s)`` reports freshness but never repeats a valid pose. Both
    methods can return ``invalidate=True``; the caller must pause immediately.
    Source time stays in the APK clock and is the older component observation,
    NOT reception time, sensor time or cross-host synchronized time. Initial
    one-way network age cannot be established by these unsynchronized clocks.

    Position and rotation must form the same last complete application group.
    This is intentionally stricter than the vendor diagnostic gate, which may
    display a newer position alongside the previous complete rotation group.
    H/T0/calibration fields are neither transforms nor control authorizations.

    For 0.3.5/0.3.6 the caller must pass a validated immutable ``role_binding`` and
    the actual received peer's ``source_ip`` to ``adapt``. A supplied binding
    disables legacy-version eligibility. Concrete binding mismatches latch
    revocation until the caller explicitly constructs a new adapter/binding;
    a reviewed transient missing-device placeholder instead pauses without
    retiring the original device context. Recovery still needs fresh complete
    observations and changes the downstream reference generation, not arm.
    """

    def __init__(self, vendor_module, *, timeout_s: float = .25,
                 role_binding: ReceiverRoleBinding | None = None):
        self.timeout_s = finite_number(timeout_s, "timeout_s")
        if not 0 < self.timeout_s <= .25:
            raise ValueError("timeout_s must be positive and no greater than 0.25")
        for name in ("parse_json", "validate_packet", "PacketGate"):
            if not callable(getattr(vendor_module, name, None)):
                raise ValueError(f"verified vendor module missing {name}")
        if role_binding is not None and not isinstance(role_binding, ReceiverRoleBinding):
            raise ValueError("role_binding must be a validated ReceiverRoleBinding")
        self._role_binding = role_binding
        self._binding_revocation = None
        self._vendor = vendor_module
        self._gate = vendor_module.PacketGate(timeout=self.timeout_s)
        # A process/adapter restart is itself a reference boundary even when the
        # APK session is unchanged and a best-effort UDP pause was not delivered.
        self._instance_nonce = uuid.uuid4().hex
        self._last_now = None
        self._context = None
        self._seen_contexts = set()
        self._progress = None
        self._components = None
        self._last_valid_receipt = None
        self._last_valid_age_at_send = None
        self._clock_session = None
        self._min_clock_offset = None
        self._in_fault = True
        self._generation = 0
        self._reason = "waiting"
        self._terminal = None

    def _invalid(self, reason, *, accepted=False, context_changed=False):
        if not self._in_fault:
            self._generation += 1
        self._in_fault = True
        if self._generation > MAX_GENERATIONS:
            self._terminal = "generation_budget_exhausted"
        self._reason = self._terminal or reason
        return ApkAdaptResult(accepted, False, self._reason, invalidate=True,
                              context_changed=context_changed)

    def _clock(self, now):
        try:
            now = finite_number(now, "received_monotonic_s")
        except PacketError:
            self._terminal = "receiver_clock_invalid"
            return None
        if now < 0 or (self._last_now is not None and now < self._last_now):
            self._terminal = "receiver_clock_regression"
            return None
        self._last_now = now
        return now

    @staticmethod
    def _base_context(p):
        # Confirmation withdrawal is a fault, not retirement of an otherwise
        # unchanged physical context. Reconfirmation therefore remains possible.
        return (p["session_id"], p["space_epoch"], p["tracker_index"],
                p["source_device_id"], p["reported_serial"], p["identity_mapping_id"],
                p["unity_origin_mode"], p["native_reference_type"],
                p.get("intended_role"), p.get("role_source"), p.get("input_time_source"))

    def binding_metadata(self) -> dict:
        value = (self._role_binding.metadata() if self._role_binding is not None
                 else {"configured": False, "authenticated": False})
        return {**value, "revoked": self._binding_revocation is not None,
                "revocation_reason": self._binding_revocation}

    def _required_policy(self, p):
        if p["app_version"] not in SUPPORTED_APP_VERSIONS:
            return "unsupported_app_version"
        if self._role_binding is not None and p["app_version"] not in RECEIVER_APP_VERSIONS:
            return "receiver_role_binding_requires_app_035_or_036"
        if p.get("selected_pose_event_counter_scope") != POSE_SCOPE:
            return "complete_observation_scope_required"
        if p.get("input_time_source") != INPUT_TIME_SOURCE or p.get("sensor_timestamp_available") is not False:
            return "unsupported_input_clock_semantics"
        if p.get("intended_role") != "right_wrist":
            return "unsupported_role_semantics"
        if p["app_version"] in RECEIVER_APP_VERSIONS:
            if (p.get("role_assignment_mode") != RECEIVER_ROLE_MODE or
                    p.get("role_source") != RECEIVER_ROLE_SOURCE or
                    p.get("operator_role_confirmation_required") is not False or
                    p.get("operator_role_confirmed") is not False or
                    p.get("identity_verified") is not False):
                return "unsupported_receiver_role_semantics"
        elif (p.get("role_source") != ROLE_SOURCE or "role_assignment_mode" in p or
              "operator_role_confirmation_required" in p):
            # New assignment declarations cannot be smuggled into the legacy
            # reviewed operator-confirmation contract by changing version text.
            return "unsupported_role_semantics"
        for name in ("selected_pose_event_seq", "position_input_observed_time",
                     "rotation_input_observed_time", "complete_pose_observed_time"):
            if name not in p:
                return "complete_observation_fields_required"
        return None

    @staticmethod
    def _temporary_source_placeholder(p):
        """Exact reviewed ViveTrackerReadout.Empty / BuildPacket shape only."""
        return (p["source_device_id"] == -1 and p["reported_serial"] == "" and
                p["identity_mapping_id"] == f"{p['session_id']}:{p['tracker_index']}:-1" and
                p["position_valid"] is False and p["rotation_valid"] is False and
                p["is_tracked_raw"] == 0 and p["tracking_state"] == 0 and
                p["selected_pose_event_seq"] == 0 and
                all(p[field] == -1 for field in (
                    "position_input_observed_time", "rotation_input_observed_time",
                    "complete_pose_observed_time", "input_event_age",
                    "position_input_event_age", "rotation_input_event_age")))

    def _binding_policy(self, p, source_ip):
        if p["app_version"] not in RECEIVER_APP_VERSIONS:
            return None
        binding = self._role_binding
        if binding is None:
            return "receiver_role_binding_required"
        if self._binding_revocation is not None:
            return "receiver_role_binding_revoked"
        if source_ip is None:
            return "receiver_role_binding_source_ip_required"
        mismatch = None
        if source_ip != binding.source_ip:
            mismatch = "source_ip"
        # Check permanent context even for an unavailable (-1) placeholder.
        for field in ("session_id", "space_epoch", "tracker_index",
                      "unity_origin_mode", "native_reference_type"):
            if p[field] != getattr(binding, field):
                mismatch = mismatch or field
        placeholder = self._temporary_source_placeholder(p)
        if not placeholder:
            for field in ("source_device_id", "reported_serial", "identity_mapping_id"):
                if p[field] != getattr(binding, field):
                    mismatch = mismatch or field
        if mismatch is not None:
            self._binding_revocation = "receiver_role_binding_mismatch_" + mismatch
            return self._binding_revocation
        if placeholder:
            return "receiver_role_binding_temporary_source_unavailable"
        return None

    def _time_policy(self, p):
        read, send = p["app_read_monotonic_time"], p["send_monotonic_time"]
        position = p["position_input_observed_time"]
        rotation = p["rotation_input_observed_time"]
        complete = p["complete_pose_observed_time"]
        if min(position, rotation, complete) < 0 or not p["selected_pose_event_seq"]:
            return "complete_observation_unavailable"
        if max(position, rotation, complete) > read:
            return "observation_time_in_future"
        eps = TIME_CONSISTENCY_TOLERANCE_S
        if (abs(p["position_input_event_age"] - (read-position)) > eps or
                abs(p["rotation_input_event_age"] - (read-rotation)) > eps or
                abs(p["input_event_age"] - max(read-position, read-rotation)) > eps):
            return "component_age_inconsistent"
        if abs(max(position, rotation) - complete) > eps:
            return "mixed_complete_pose_group"
        # Use observed times as the independent age calculation. Tolerance for
        # field equality does not extend the actual 250 ms freshness limit.
        if send - min(position, rotation) > self.timeout_s:
            return "component_observation_stale"
        return None

    @staticmethod
    def _control_policy(p):
        if (p["app_version"] == APP_VERSION and
                (p.get("operator_role_confirmed") is not True or p["identity_verified"] is not True)):
            return "right_wrist_not_operator_confirmed"
        if p["application_paused"]:
            return "application_paused"
        if not p["focus_state"]:
            return "application_unfocused"
        if p["user_presence"].lower() != "present":
            return "user_presence_not_confirmed"
        if p["xr_session_state"].lower().replace("xr_session_state_", "") != "focused":
            return "xr_session_not_focused"
        if p["source_device_id"] < 0:
            return "missing_source_device"
        if not p["position_valid"] or not p["rotation_valid"] or p["is_tracked_raw"] <= .5:
            return "tracking_not_confirmed"
        return None

    def adapt(self, raw: bytes, received_monotonic_s: float, *,
              source_ip: str | None = None) -> ApkAdaptResult:
        now = self._clock(received_monotonic_s)
        if now is None or self._terminal:
            return self._invalid(self._terminal or "receiver_clock_invalid")
        # A new arrival cannot hide a receive gap if the caller did not poll.
        expired_reason = None
        if not self._in_fault and self.poll(now).invalidate:
            expired_reason = self._reason
        if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_DATAGRAM_BYTES:
            return self._invalid("invalid_datagram_size_or_type")
        try:
            # json.loads(bytes) auto-detects UTF16/32; the actual UDP wire is
            # strictly UTF-8, so decode before delegating to the vendor parser.
            p = self._vendor.parse_json(raw.decode("utf-8"))
            self._vendor.validate_packet(p)
        except (ValueError, TypeError, OverflowError, RecursionError, KeyError):
            return self._invalid("wire_schema_invalid")
        required_error = self._required_policy(p)
        if required_error:
            return self._invalid(required_error)
        binding_error = self._binding_policy(p, source_ip)
        if binding_error and binding_error != "receiver_role_binding_temporary_source_unavailable":
            return self._invalid(binding_error, context_changed=self._binding_revocation is not None)
        context = _digest(self._base_context(p))
        changed = self._context is not None and context != self._context
        if context != self._context and context in self._seen_contexts:
            return self._invalid("retired_context")
        if context not in self._seen_contexts and len(self._seen_contexts) >= MAX_CONTEXTS:
            self._terminal = "context_budget_exhausted"
            return self._invalid(self._terminal)
        decision = self._gate.accept(p, now=now)
        if not decision.accepted:
            return self._invalid(decision.reason)
        offset = now - p["send_monotonic_time"]
        if self._clock_session != p["session_id"]:
            self._clock_session = p["session_id"]
            self._min_clock_offset = offset
        elif offset - self._min_clock_offset > self.timeout_s:
            return self._invalid("source_clock_lag_growth", accepted=True)
        elif self._min_clock_offset - offset > self.timeout_s:
            return self._invalid("source_clock_forward_jump", accepted=True)
        else:
            self._min_clock_offset = min(self._min_clock_offset, offset)
        if binding_error:
            # Do not register/retire a real-device context or reset its progress
            # for the sender's transient empty sample. The vendor diagnostic
            # gate still sees all packets and checks packet/time monotonicity.
            return self._invalid(binding_error, accepted=True)
        if context != self._context:
            self._context = context
            self._seen_contexts.add(context)
            self._progress = self._components = None
        progress = p["selected_pose_event_seq"]
        old_progress = self._progress
        if old_progress is not None and progress < old_progress:
            return self._invalid("complete_observation_regression", accepted=True)
        advanced = old_progress is None or progress > old_progress
        self._progress = progress
        time_error = self._time_policy(p)
        if time_error:
            return self._invalid(time_error, accepted=True, context_changed=changed)
        components = (p["position_input_observed_time"], p["rotation_input_observed_time"],
                      p["complete_pose_observed_time"], tuple(p["position_m"]), tuple(p["quaternion_xyzw"]))
        previous = self._components
        if previous is not None:
            if any(a < b for a, b in zip(components[:3], previous[:3])):
                return self._invalid("component_observation_regression", accepted=True)
            if advanced and not all(a > b for a, b in zip(components[:3], previous[:3])):
                return self._invalid("complete_count_without_both_component_updates", accepted=True)
            if not advanced and components != previous:
                return self._invalid("pose_changed_without_complete_count", accepted=True)
        self._components = components
        error = self._control_policy(p)
        if error:
            return self._invalid(error, accepted=True, context_changed=changed)
        # Apply the stricter internal finite/range/unit-quaternion contract even
        # on repeated observations; vendor diagnostic norm tolerance is looser.
        try:
            provenance = {}
            if p["app_version"] in RECEIVER_APP_VERSIONS:
                provenance = {
                    "apk_role_assignment_mode": p["role_assignment_mode"],
                    "apk_role_source": p["role_source"],
                    "apk_identity_verified": p["identity_verified"],
                    "apk_operator_role_confirmed": p["operator_role_confirmed"],
                    "receiver_role_binding_sha256": self._role_binding.sha256,
                    "receiver_operator_confirmed": self._role_binding.operator_confirmed}
            packet = parse_packet({"schema": SCHEMA, "kind": "tracker", "side": "right",
                "source": "focusvision-" + _digest(self._base_context(p)[2:6])[:32],
                "session_id": "apk-" + _digest((self._instance_nonce, p["session_id"]))[:32],
                "space_epoch": int(_digest((context, self._generation))[:13], 16),
                "seq": progress, "source_time_s": min(components[:2]), "tracking_valid": True,
                "frame": "unity_lh_yup", "position_m": p["position_m"],
                "quaternion_xyzw": p["quaternion_xyzw"], "metadata": {
                    "adapter_version": f"focusvision-{p['app_version']}.sim-adapter-v1",
                    "source_clock": "apk_monotonic_component_observation_unsynchronized",
                    "source_frame_id": (f"apk-{_digest(p['session_id'])[:16]}:"
                                        f"packet-{p['packet_seq']}:complete-{progress}"),
                    **provenance}})
        except PacketError:
            return self._invalid("internal_pose_contract_invalid", accepted=True)
        if changed:
            return self._invalid("context_changed_requires_local_reanchor", accepted=True, context_changed=True)
        if decision.packet_gap:
            return self._invalid("packet_sequence_gap", accepted=True)
        if not decision.pose_eligible:
            return self._invalid(decision.reason, accepted=True)
        if expired_reason:
            return self._invalid(expired_reason, accepted=True)
        if not advanced:
            current = self.poll(now)
            return ApkAdaptResult(True, False,
                "waiting_new_complete_observation" if current.invalidate else "no_new_complete_observation",
                invalidate=current.invalidate)
        self._last_valid_receipt = now
        self._last_valid_age_at_send = p["send_monotonic_time"] - min(components[:2])
        self._in_fault = False
        self._reason = "ok"
        return ApkAdaptResult(True, True, "ok", packet=packet)

    def poll(self, now_s: float) -> ApkAdaptResult:
        now = self._clock(now_s)
        if now is None or self._terminal:
            return self._invalid(self._terminal or "receiver_clock_invalid")
        if self._in_fault or self._last_valid_receipt is None:
            return self._invalid(self._reason)
        elapsed = now - self._last_valid_receipt
        if elapsed > self.timeout_s:
            return self._invalid("complete_observation_receive_timeout")
        if self._last_valid_age_at_send + elapsed > self.timeout_s:
            return self._invalid("component_observation_stale")
        return ApkAdaptResult(False, True, "ok")
