"""Simulation-only constrained differential IK for one seven-axis arm.

One control update produces one feasible seven-joint segment. Interpolate that
whole segment at the physics rate; do not independently clip its coordinates.
Position, command speed and the provisional CAD wrist envelope are hard bounds.
The default API retains hierarchical TCP/posture tasks. The reviewed live
weighted_body policy solves TCP, complete upper-arm orientation and continuity
together, with conditional posture regularization in weakly observed joint
directions. Cartesian goals are soft; physical command bounds are hard. This
is not full-robot collision avoidance.

The small feasible active-set QP uses NumPy only. Optional acceleration bounds
are included in the solve. Physical position/wrist/speed bounds take precedence
if acceleration alone makes the QP infeasible; every such relaxation is reported.
The result reserves float32 roundoff inside the physical bounds. Interpolate
from a fixed start, and assign the final target directly; do not accumulate
float32 increments. Tiny accepted input violations are reported and restored,
never used to enlarge the output bounds.
"""

from dataclasses import dataclass
import math
import time

import numpy as np
from .tracker044.transforms import quaternion_inverse, quaternion_multiply


@dataclass(frozen=True)
class IKResult:
    command: np.ndarray
    velocity: np.ndarray
    diagnostics: dict


def solver_from_settings(settings):
    """One constructor shared by the live runner and isolated diagnostics."""
    return ConstrainedIKSolver(
        max_joint_speed=settings['max_joint_speed_rad_s'],
        max_joint_acceleration=settings.get('max_joint_acceleration_rad_s2'),
        posture_position_tolerance=settings.get('posture_position_tolerance_m'),
        posture_rotation_tolerance=settings.get('posture_rotation_tolerance_rad'),
        joint_reference_weight=settings.get('joint_reference_weight', 0.),
        task_policy=settings.get('task_policy', 'bounded_posture'),
        task_gain_per_s=settings.get('task_gain_per_s', 60.),
        position_weight=settings.get('position_weight', 1.),
        boundary_braking=settings.get('boundary_braking', False),
        velocity_change_weight=settings.get('velocity_change_weight', 0.))


def _array(value, shape, name):
    # Accept CPU/GPU Torch inputs without making Torch a dependency.
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result.copy()


def wrist_segment_allowed(envelope, side, start, end, tolerance=2e-7):
    """Check every envelope knot crossed, not just endpoints or a midpoint.

    Between consecutive knots both the command segment and envelope boundaries
    are affine, so endpoint checks cover the entire continuous segment.
    """
    start = _array(start, (2,), "wrist segment start")
    end = _array(end, (2,), "wrist segment end")
    # WristEnvelope.bounds has its own historical q6 tolerance. Do not let it
    # silently widen the domain when a caller requests an exact segment check.
    xmin, xmax = envelope.axes[side][0], envelope.axes[side][-1]
    if min(start[0], end[0]) < xmin - tolerance or max(start[0], end[0]) > xmax + tolerance:
        return False
    fractions = [0.0, 1.0]
    if abs(end[0] - start[0]) > 1e-14:
        for knot in envelope.axes[side]:
            fraction = (knot - start[0]) / (end[0] - start[0])
            if 0.0 < fraction < 1.0:
                fractions.append(float(fraction))
    return all(envelope.allows(side, start + u * (end - start), tolerance=tolerance)
               for u in fractions)


def _wrist_violation(envelope, side, pair):
    """Absolute violation in radians, without the legacy bounds() tolerance."""
    xmin, xmax = envelope.axes[side][0], envelope.axes[side][-1]
    low, high = envelope.bounds(side, float(np.clip(pair[0], xmin, xmax)))
    return float(max(0., xmin - pair[0], pair[0] - xmax, low - pair[1], pair[1] - high))


def _feasible_cell_start(lower, upper, wrist_a, wrist_b):
    """Find a feasible QP seed; this is not post-solve command clipping."""
    lo, hi = lower.copy(), upper.copy()
    lo[5] = max(lo[5], -wrist_b[1])
    hi[5] = min(hi[5], wrist_b[0])
    # q7 has affine lower/upper bounds in q6. Pairwise intersections give
    # its feasible q6 interval, including a multi-plane bridge across knots.
    lows, highs = [(0., lo[6])], [(0., hi[6])]
    for row, bound in zip(wrist_a[2:], wrist_b[2:]):
        line = (-row[5]/row[6], bound/row[6])
        (highs if row[6] > 0 else lows).append(line)
    for ls, lb in lows:
        for hs, hb in highs:
            coefficient, bound = ls-hs, hb-lb
            if abs(coefficient) < 1e-14:
                if bound < -1e-12: return None
            elif coefficient > 0:
                hi[5] = min(hi[5], bound / coefficient)
            else:
                lo[5] = max(lo[5], bound / coefficient)
    if np.any(lo > hi + 1e-12):
        return None
    initial = np.clip(np.zeros(7), lo, hi)
    lo[6] = max(s*initial[5]+b for s,b in lows)
    hi[6] = min(s*initial[5]+b for s,b in highs)
    if lo[6] > hi[6] + 1e-12:
        return None
    initial[6] = np.clip(initial[6], lo[6], hi[6])
    return initial


def upper_arm_direction_task(shoulder, elbow, shoulder_jacobian, elbow_jacobian, target_direction):
    """Return a direction error/Jacobian, all expressed in the same frame.

    The point Jacobians must be evaluated at the two LINK origins, not at COMs.
    J_direction = (I-dd.T) (J_elbow-J_shoulder) / upper_arm_length.
    """
    shoulder = _array(shoulder, (3,), "shoulder")
    elbow = _array(elbow, (3,), "elbow")
    js = _array(shoulder_jacobian, (3, 7), "shoulder_jacobian")
    je = _array(elbow_jacobian, (3, 7), "elbow_jacobian")
    target = _array(target_direction, (3,), "target_direction")
    length, target_length = np.linalg.norm(elbow - shoulder), np.linalg.norm(target)
    if length < 1e-6 or target_length < 1e-6:
        raise ValueError("upper-arm direction requires nonzero vectors")
    direction = (elbow - shoulder) / length
    tangent = np.eye(3) - np.outer(direction, direction)
    return target / target_length - direction, tangent @ (je - js) / length


def upper_arm_orientation_task(current_xyzw, target_xyzw, angular_jacobian):
    """Spatial rotation error and angular Jacobian in ONE common frame.

    Unlike a shoulder-elbow vector, a complete link orientation observes axial
    upper-arm twist. This is a soft task; it cannot override hard joint/wrist
    limits. The reference is relative to takeover, not an
    absolute anatomical calibration. q and -q must give the same error.
    """
    delta = np.array(quaternion_multiply(tuple(target_xyzw),
                                       quaternion_inverse(tuple(current_xyzw))))
    if delta[3] < 0:
        delta = -delta
    length = np.linalg.norm(delta[:3])
    error = (2. * delta[:3] if length < 1e-10 else
             delta[:3] * (2. * math.atan2(length, delta[3]) / length))
    return error, _array(angular_jacobian, (3, 7), 'upper_angular_jacobian')


def _qp(hessian, gradient, constraints, bounds, initial, tolerance=2e-9, max_iterations=96):
    """Strictly convex QP, A x <= b, starting from a feasible point."""
    x = initial.copy()
    if np.max(constraints @ x - bounds, initial=0.0) > 1e-10:
        return None, 0, "infeasible_start"
    active = []
    size = len(x)
    for iteration in range(max_iterations):
        grad = hessian @ x + gradient
        if active:
            rows = constraints[active]
            kkt = np.block([[hessian, rows.T], [rows, np.zeros((len(active), len(active)))]])
            rhs = np.r_[-grad, np.zeros(len(active))]
            try:
                solution = np.linalg.solve(kkt, rhs)
            except np.linalg.LinAlgError:
                return None, iteration + 1, "singular_active_set"
            direction, multipliers = solution[:size], solution[size:]
        else:
            direction = np.linalg.solve(hessian, -grad)
            multipliers = np.empty(0)
        if np.linalg.norm(direction, ord=np.inf) <= tolerance:
            if not active or float(multipliers.min()) >= -tolerance:
                return x, iteration + 1, "optimal"
            active.pop(int(np.argmin(multipliers)))
            continue
        change = constraints @ direction
        slack = np.maximum(bounds - constraints @ x, 0.0)
        eligible = [i for i in range(len(bounds)) if i not in active and change[i] > tolerance]
        step, blocker = 1.0, None
        for i in eligible:
            fraction = slack[i] / change[i]
            if fraction < step:
                step, blocker = max(0.0, float(fraction)), i
        x += step * direction
        if blocker is not None and step < 1.0 - tolerance:
            rows = constraints[active + [blocker]]
            if np.linalg.matrix_rank(rows, tol=1e-10) > len(active):
                active.append(blocker)
            elif step < tolerance:
                return None, iteration + 1, "degenerate_active_set"
    return None, max_iterations, "iteration_limit"


class ConstrainedIKSolver:
    """60/120/240 Hz local IK; dt is simulation time, never elapsed wall time.

    The current wrist cells and a local bridging rectangle are conservative
    convex subsets of the envelope. The rectangle spans CAD samples without
    treating their knots as mechanical stops; it checks the worst bound over
    every crossed knot, including nonconvex notches.
    """

    def __init__(self, max_joint_speed=0.8, damping=0.03, continuity_weight=0.02,
                 orientation_weight=0.35, constraint_tolerance=2e-7, continuity_decay=0.5,
                 max_joint_acceleration=None, posture_position_tolerance=None,
                 posture_rotation_tolerance=None, joint_reference_weight=0.,
                 task_policy='bounded_posture', task_gain_per_s=60., position_weight=1.,
                 boundary_braking=False, velocity_change_weight=0.):
        values = (max_joint_speed, damping, continuity_weight, orientation_weight, constraint_tolerance)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("solver parameters must be finite and positive")
        if not math.isfinite(continuity_decay) or not 0 <= continuity_decay < 1:
            raise ValueError("continuity_decay must be in [0, 1)")
        self.max_joint_speed = float(max_joint_speed)
        self.damping = float(damping)
        self.continuity_weight = float(continuity_weight)
        self.orientation_weight = float(orientation_weight)
        self.constraint_tolerance = float(constraint_tolerance)
        self.continuity_decay = float(continuity_decay)
        for name, value in (('max_joint_acceleration', max_joint_acceleration),
                            ('posture_position_tolerance', posture_position_tolerance),
                            ('posture_rotation_tolerance', posture_rotation_tolerance)):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(name + ' must be finite and positive')
            setattr(self, name, None if value is None else float(value))
        if (posture_position_tolerance is None) != (posture_rotation_tolerance is None):
            raise ValueError('provide both posture tracking tolerances')
        if not math.isfinite(joint_reference_weight) or joint_reference_weight < 0:
            raise ValueError('joint_reference_weight must be finite and nonnegative')
        self.joint_reference_weight = float(joint_reference_weight)
        if task_policy not in ('bounded_posture','weighted_body'):
            raise ValueError('invalid task_policy')
        if not math.isfinite(task_gain_per_s) or task_gain_per_s <= 0:
            raise ValueError('task_gain_per_s must be positive and finite')
        self.task_policy, self.task_gain_per_s = task_policy, float(task_gain_per_s)
        if not math.isfinite(position_weight) or position_weight <= 0:
            raise ValueError('position_weight must be positive and finite')
        self.position_weight = float(position_weight)
        if type(boundary_braking) is not bool:
            raise ValueError('boundary_braking must be boolean')
        if boundary_braking and max_joint_acceleration is None:
            raise ValueError('boundary_braking requires acceleration limit')
        if not math.isfinite(velocity_change_weight) or velocity_change_weight < 0:
            raise ValueError('velocity_change_weight must be finite and nonnegative')
        self.boundary_braking = boundary_braking
        self.velocity_change_weight = float(velocity_change_weight)

    def solve(self, measured_q, previous_command, previous_velocity, tcp_error, tcp_jacobian,
              dt, joint_limits, envelope, side, upper_error=None, upper_jacobian=None,
              upper_weight=0.2, upper_task='direction', posture_reference=None,
              _relax_acceleration=False):
        started = time.perf_counter()
        q = _array(measured_q, (7,), "measured_q")
        previous = _array(previous_command, (7,), "previous_command")
        velocity = _array(previous_velocity, (7,), "previous_velocity")
        error = _array(tcp_error, (6,), "tcp_error")
        jac = _array(tcp_jacobian, (6, 7), "tcp_jacobian")
        limits = _array(joint_limits, (7, 2), "joint_limits")
        if not math.isfinite(dt) or not 0 < dt <= 0.1:
            raise ValueError("dt must be simulation time in (0, 0.1] seconds")
        if (limits[:, 0] > limits[:, 1]).any():
            raise ValueError("joint limits are reversed")
        if side not in envelope.knots:
            raise ValueError("unknown arm side")
        if not math.isfinite(upper_weight) or upper_weight < 0:
            raise ValueError("upper_weight must be finite and nonnegative")
        if upper_task not in ('direction', 'orientation'):
            raise ValueError('invalid upper_task')
        if (upper_error is None) != (upper_jacobian is None):
            raise ValueError("upper error and Jacobian must be provided together")
        upper = upper_error is not None and upper_weight > 0
        ue = _array(upper_error, (3,), "upper_error") if upper_error is not None else np.zeros(3)
        uj = _array(upper_jacobian, (3, 7), "upper_jacobian") if upper_jacobian is not None else np.zeros((3, 7))
        if self.joint_reference_weight and posture_reference is None:
            raise ValueError('joint reference weighting requires takeover joint reference')
        reference = previous if posture_reference is None else _array(posture_reference, (7,), 'posture_reference')
        wa = self.joint_reference_weight ** 2
        tol = self.constraint_tolerance
        if (previous < limits[:, 0] - tol).any() or (previous > limits[:, 1] + tol).any():
            raise ValueError("previous command violates joint limits; reset explicitly")
        input_violation = max(float(np.max(limits[:, 0] - previous, initial=0.)),
                              float(np.max(previous - limits[:, 1], initial=0.)),
                              _wrist_violation(envelope, side, previous[5:7]))
        if _wrist_violation(envelope, side, previous[5:7]) > tol:
            raise ValueError("previous command violates wrist envelope; reset explicitly")

        maximum_delta = self.max_joint_speed * dt
        # Isaac joint targets are float32. Reserve four float32 ULPs at the
        # reachable magnitude, on the INSIDE of the existing physical bounds.
        # This covers conversion and fixed-start interpolation without relaxing
        # a limit or accepting accumulated numerical excursions as a new limit.
        margin = 4. * np.spacing(np.maximum(1., np.abs(previous) + maximum_delta).astype(np.float32)).astype(float)
        position_margin = np.minimum(margin, (limits[:, 1] - limits[:, 0]) / 4.)
        rate_budget = maximum_delta - 2. * margin
        if np.any(rate_budget <= 0.):
            raise ValueError("dt is too small for float32-safe command increments")
        lower = np.maximum(limits[:, 0] + position_margin - previous, -rate_budget)
        upper_bound = np.minimum(limits[:, 1] - position_margin - previous, rate_budget)
        # Anticipate stopping BEFORE a physical boundary. For n*q <= b,
        # n*dq <= (b-n*q)*dt/h, h >= vmax/amax. Within one convex region,
        # scaling last velocity by (1-dt/h) is a feasible braking continuation.
        # This acts only near a boundary; it does not shrink the joint domain.
        # Keep it inside the whole-arm solve, never clip seven outputs later.
        braking_fraction = (min(1., dt * self.max_joint_acceleration / self.max_joint_speed)
                            if self.boundary_braking else 1.)
        if self.boundary_braking:
            lower = np.maximum(lower, (limits[:, 0]+position_margin-previous)*braking_fraction)
            upper_bound = np.minimum(upper_bound, (limits[:, 1]-position_margin-previous)*braking_fraction)
        acceleration_bounded = self.max_joint_acceleration is not None and not _relax_acceleration
        if acceleration_bounded:
            # Bound the WHOLE joint solution, not independently clip its output.
            # Reserve the same float32 margin for finite-difference acceleration.
            acceleration_budget = self.max_joint_acceleration * dt * dt - 2. * margin
            if np.any(acceleration_budget <= 0.):
                raise ValueError('dt is too small for float32-safe acceleration bounds')
            lower = np.maximum(lower, velocity * dt - acceleration_budget)
            upper_bound = np.minimum(upper_bound, velocity * dt + acceleration_budget)
        base_a = np.vstack((np.eye(7), -np.eye(7)))
        base_b = np.r_[upper_bound, -lower]
        weights = np.r_[np.full(3, self.position_weight), np.full(3, self.orientation_weight)]
        weighted_jac = weights[:, None] * jac
        # Joint posture is useful specifically where TCP + upper-arm sensing
        # weakly constrain a joint combination. Do not attract every shoulder
        # axis to its initial angle during otherwise well-conditioned motion.
        reference_jac = np.r_[np.ones(3),np.full(3,self.orientation_weight)][:,None]*jac
        body_jac = np.vstack((reference_jac, upper_weight * uj)) if upper else reference_jac
        _, body_sv, body_vh = np.linalg.svd(body_jac, full_matrices=True)
        body_sv = np.pad(body_sv, (0, 7-len(body_sv)))
        body_threshold = max(1e-8, float(body_sv[0]) * .06)
        reference_scales = np.clip(1. - body_sv / body_threshold, 0., 1.) ** 2
        reference_h = wa * (body_vh.T * reference_scales) @ body_vh
        reference_g = reference_h @ (previous-reference)
        # The linearization uses measured q, while rate bounds use last command.
        gain = min(1., self.task_gain_per_s * dt)
        residual = weights * (jac @ (previous - q) - gain * error)
        # Decay prevents an unobserved null-space velocity from drifting forever
        # after an upper-arm reference is lost or removed.
        desired_step = np.clip(velocity, -self.max_joint_speed, self.max_joint_speed) * dt * self.continuity_decay
        # A small fixed takeover-posture cost prevents shoulder axes from
        # counter-rotating through a gimbal singularity while their resulting
        # upper-link orientation remains almost unchanged. Unlike a velocity
        # penalty, this cost cannot accumulate a large hidden joint excursion.
        hessian = weighted_jac.T @ weighted_jac + self.damping ** 2 * np.eye(7) + reference_h
        gradient = weighted_jac.T @ residual - self.damping ** 2 * desired_step + gain * reference_g
        # Tianji's minimum-change term, expressed in command increments. This
        # penalizes acceleration, while the existing task residual still uses
        # the current measured state. Zero preserves the legacy controller.
        change_weight = self.velocity_change_weight ** 2
        hessian += change_weight * np.eye(7)
        gradient -= change_weight * velocity * dt
        if self.task_policy == 'weighted_body' and upper:
            hessian += upper_weight ** 2 * uj.T @ uj
            gradient += upper_weight ** 2 * uj.T @ (uj @ (previous-q) - gain * ue)
        _, singular, vh = np.linalg.svd(jac, full_matrices=True)
        rank = int(np.sum(singular > max(1e-8, float(singular[0]) * 1e-7)))
        null = vh[rank:].T
        candidates, iterations, failures = [], 0, []
        rows = envelope.knots[side]
        cells = [(i, rows[i], rows[i + 1]) for i in range(len(rows) - 1)
                 if rows[i][0] - tol <= previous[5] <= rows[i + 1][0] + tol]
        # A CAD sample knot is NOT a mechanical stop. The old per-cell QP
        # forced q6 to stop at every 5-degree sample and then accelerate again.
        # A conservative rectangle over the reachable interval safely bridges
        # knots, even for a nonconvex envelope. Its min/max include EVERY knot;
        # endpoint+midpoint sampling alone can miss a narrow intermediate notch.
        bridge_min = max(rows[0][0], previous[5] - maximum_delta)
        bridge_max = min(rows[-1][0], previous[5] + maximum_delta)
        bridge_points = [bridge_min, bridge_max] + [r[0] for r in rows if bridge_min < r[0] < bridge_max]
        bridge_bounds = [envelope.bounds(side, x) for x in bridge_points]
        bridge_low = max(b[0] for b in bridge_bounds)
        bridge_high = min(b[1] for b in bridge_bounds)
        if bridge_min < bridge_max and bridge_low < bridge_high:
            cells.insert(0, (-1, (bridge_min, bridge_low, bridge_high),
                            (bridge_max, bridge_low, bridge_high)))
        if self.boundary_braking and bridge_min < bridge_max:
            # Intersect actual boundary planes over the traversable interval.
            # On a concave upper / convex lower boundary this is exact and
            # allows q6 and q7 to move together. A rectangle can spuriously
            # force q6 to stop at a CAD knot even when the wrist opens up.
            # For nonconvex pieces the intersection remains an inner subset;
            # retain cell fallbacks and the full swept-segment postcheck.
            cells.insert(0, (-2, (bridge_min, 0., 0.), (bridge_max, 0., 0.)))
        for cell, first, second in cells:
            x0, low0, high0 = first
            x1, low1, high1 = second
            if not x0 - tol <= previous[5] <= x1 + tol:
                continue
            slope_low, slope_high = (low1 - low0) / (x1 - x0), (high1 - high0) / (x1 - x0)
            low = low0 + slope_low * (previous[5] - x0)
            high = high0 + slope_high * (previous[5] - x0)
            wrist_a = np.zeros((4, 7))
            wrist_a[0, 5], wrist_a[1, 5] = 1.0, -1.0
            wrist_a[2, 5:7] = (slope_low, -1.0)
            wrist_a[3, 5:7] = (-slope_high, 1.0)
            # Internal q6 knots are not physical walls: retain them exactly so
            # adjacent cells remain reachable. Only outer domain ends shrink.
            wrist_b = np.array([x1 - previous[5] - (margin[5] if x1 == rows[-1][0] else 0.),
                                previous[5] - x0 - (margin[5] if x0 == rows[0][0] else 0.),
                                previous[6] - low - margin[6] - abs(slope_low) * margin[5],
                                high - previous[6] - margin[6] - abs(slope_high) * margin[5]])
            if cell == -2:
                planes, gaps = list(wrist_a[:2]), list(wrist_b[:2])
                for row0,row1 in zip(rows[:-1],rows[1:]):
                    if row1[0] < bridge_min or row0[0] > bridge_max: continue
                    for col, sign in ((1,-1.),(2,1.)):
                        slope=(row1[col]-row0[col])/(row1[0]-row0[0])
                        bound=row0[col]+slope*(previous[5]-row0[0])
                        plane=np.zeros(7);plane[5:7]=(-sign*slope,sign)
                        planes.append(plane)
                        gaps.append(sign*(bound-previous[6])-margin[6]-abs(slope)*margin[5])
                wrist_a, wrist_b = np.array(planes), np.array(gaps)
            if self.boundary_braking:
                wrist_b[2:] *= braking_fraction
                # Internal sampled q6 cell edges are not mechanical stops.
                if x1 == rows[-1][0]: wrist_b[0] *= braking_fraction
                if x0 == rows[0][0]: wrist_b[1] *= braking_fraction
            a, b = np.vstack((base_a, wrist_a)), np.r_[base_b, wrist_b]
            initial = _feasible_cell_start(lower, upper_bound, wrist_a, wrist_b)
            if initial is None:
                failures.append("infeasible_cell")
                continue
            primary, count, status = _qp(hessian, gradient, a, b, initial)
            iterations += count
            if primary is None:
                failures.append(status)
                continue
            delta = primary.copy()
            wc = self.continuity_weight ** 2
            if self.task_policy == 'weighted_body':
                pass  # Whole-body objectives already share the constrained QP.
            elif upper and self.posture_position_tolerance is not None:
                # A rank change near a straight arm must not switch axial roll
                # from "observable" to "free". Solve in all 7 axes, but bound
                # any TCP sacrifice by an explicit small Cartesian tolerance.
                # For a component already outside that tolerance, do not worsen
                # the best feasible primary residual. Bounds are in meters/rad.
                primary_residual = jac @ (previous + primary - q) - error
                allowance = np.r_[np.full(3, self.posture_position_tolerance / math.sqrt(3)),
                                  np.full(3, self.posture_rotation_tolerance / math.sqrt(3))]
                allowance = np.maximum(allowance, np.abs(primary_residual)) + 1e-10
                offset = jac @ (previous - q) - error
                posture_a = np.vstack((a, jac, -jac))
                posture_b = np.r_[b, allowance - offset, allowance + offset]
                wh = upper_weight ** 2
                # A small tracking tie-break keeps converging after motion
                # stops. Without it, every point inside the tolerance is an
                # equally good minimum and residual TCP error can persist.
                tracking_tie = .05
                secondary_h = (wh * uj.T @ uj + wc * np.eye(7) + reference_h
                               + tracking_tie * weighted_jac.T @ weighted_jac)
                secondary_g = (wh * uj.T @ (uj @ (previous - q) - ue) - wc * desired_step + reference_g
                               + tracking_tie * weighted_jac.T @ residual)
                secondary, count, secondary_status = _qp(
                    secondary_h, secondary_g, posture_a, posture_b, primary)
                iterations += count
                if secondary is not None:
                    delta = secondary
                else:
                    failures.append('posture_' + secondary_status)
            elif null.shape[1]:
                un = uj @ null
                wh = upper_weight ** 2 if upper else 0.0
                wc = self.continuity_weight ** 2
                secondary_h = wh * un.T @ un + wc * np.eye(null.shape[1]) + null.T @ reference_h @ null
                secondary_g = (wh * un.T @ (uj @ (previous + primary - q) - ue)
                               + wc * null.T @ (primary - desired_step)
                               + null.T @ (reference_g + reference_h @ primary))
                secondary, count, secondary_status = _qp(
                    secondary_h, secondary_g, a @ null, b - a @ primary,
                    np.zeros(null.shape[1]))
                iterations += count
                if secondary is not None:
                    delta += null @ secondary
                else:
                    failures.append("secondary_" + secondary_status)
            command = previous + delta
            rounded = command.astype(np.float32).astype(np.float64)
            violation = float(np.max(a @ delta - b, initial=0.0))
            if (violation > tol or not wrist_segment_allowed(envelope, side, previous[5:7], command[5:7], tol)
                    or np.max(np.abs(delta)) > maximum_delta
                    or np.max(np.abs(rounded - previous)) > maximum_delta
                    or np.any(rounded < limits[:, 0]) or np.any(rounded > limits[:, 1])
                    or _wrist_violation(envelope, side, command[5:7]) > 0.
                    or _wrist_violation(envelope, side, rounded[5:7]) > 0.):
                failures.append("postcheck_failed")
                continue
            primary_cost = float(np.linalg.norm(weights * (jac @ (command - q) - error)) ** 2)
            if self.task_policy == 'weighted_body':
                # Compare cells using the very objective solved in each cell,
                # including posture and continuity; TCP alone is not its cost.
                primary_cost = float(delta @ hessian @ delta + 2. * gradient @ delta)
            secondary_cost = float((upper_weight ** 2 if upper else 0.0) *
                                   np.linalg.norm(uj @ (command - q) - ue) ** 2 +
                                   wc * np.linalg.norm(delta - desired_step) ** 2)
            candidates.append((primary_cost, secondary_cost, command, primary, cell, violation, a, b))

        status = "optimal"
        if not candidates:
            if acceleration_bounded:
                result = self.solve(q, previous, velocity, error, jac, dt, limits, envelope, side,
                    upper_error=ue if upper else None, upper_jacobian=uj if upper else None,
                    upper_weight=upper_weight, upper_task=upper_task,
                    posture_reference=reference, _relax_acceleration=True)
                result.diagnostics.update(acceleration_relaxed_for_safety=True,
                    acceleration_relaxation_reason='position_speed_or_coupled_wrist_feasibility',
                    acceleration_requested_rad_s2=self.max_joint_acceleration,
                    acceleration_stage_failures=failures,
                    compute_seconds=time.perf_counter()-started,
                    solve_seconds=time.perf_counter()-started)
                return result
            status = "solver_hold"
            command, primary, cell, violation = previous.copy(), np.zeros(7), None, 0.0
            active_count = 0
        else:
            best_primary = min(row[0] for row in candidates)
            tied = [row for row in candidates if row[0] <= best_primary + 1e-12]
            _, _, command, primary, cell, violation, a, b = min(tied, key=lambda row: row[1])
            active_count = int(np.sum(np.abs(a @ (command - previous) - b) < 1e-6))
        delta = command - previous
        rounded = command.astype(np.float32).astype(np.float64)
        if (_wrist_violation(envelope, side, command[5:7]) > 0.
                or _wrist_violation(envelope, side, rounded[5:7]) > 0.
                or np.any(rounded < limits[:, 0]) or np.any(rounded > limits[:, 1])):
            raise ValueError("solver has no numerically safe command; reset explicitly")
        next_velocity = delta / dt
        predicted_error = error - jac @ (command - q)
        upper_predicted = ue - uj @ (command - q)
        compute_seconds = time.perf_counter() - started
        reported_cell = (int(np.clip(np.searchsorted(envelope.axes[side], command[5], side='right') - 1,
                                    0, len(rows) - 2)) if cell in (-1,-2) else cell)
        diagnostics = {
            "status": status, "iterations": iterations, "failures": failures,
            "wrist_cell": reported_cell, "wrist_bridge_used": cell in (-1,-2),
            "wrist_boundary_plane_bridge": cell == -2,
            "active_constraints": active_count,
            "max_constraint_violation": violation,
            "input_constraint_violation_rad": input_violation,
            "float32_output_verified": True,
            "float32_interior_margin_rad": float(np.max(margin)),
            "max_command_speed_rad_s": float(np.max(np.abs(next_velocity))),
            "max_command_acceleration_rad_s2": float(np.max(np.abs(next_velocity - velocity)) / dt),
            "acceleration_hard_limited": bool(acceleration_bounded and candidates),
            "acceleration_relaxed_for_safety": False,
            "acceleration_requested_rad_s2": self.max_joint_acceleration,
            "posture_policy": ('weighted_body' if self.task_policy == 'weighted_body' else
                               'bounded_tcp' if self.posture_position_tolerance is not None else 'exact_null_space'),
            "task_policy": self.task_policy,
            "task_gain_per_s": self.task_gain_per_s,
            "boundary_braking": self.boundary_braking,
            "boundary_braking_horizon_s": dt / braking_fraction,
            "velocity_change_weight": self.velocity_change_weight,
            "position_weight": self.position_weight,
            "posture_position_tolerance_m": self.posture_position_tolerance,
            "posture_rotation_tolerance_rad": self.posture_rotation_tolerance,
            "tracking_error_rad": float(np.max(np.abs(previous - q))),
            "predicted_tcp_position_error_m": float(np.linalg.norm(predicted_error[:3])),
            "predicted_tcp_rotation_error_rad": float(np.linalg.norm(predicted_error[3:])),
            "tcp_primary_residual": predicted_error.tolist(),
            "upper_task": upper_task,
            "predicted_upper_direction_error": float(np.linalg.norm(upper_predicted)) if upper and upper_task == 'direction' else None,
            "predicted_upper_orientation_error_rad": float(np.linalg.norm(upper_predicted)) if upper and upper_task == 'orientation' else None,
            "secondary_tcp_change": float(np.linalg.norm(jac @ (delta - primary))),
            "jacobian_rank": rank, "smallest_singular_value": float(singular[-1]),
            "upper_reference_used": bool(upper), "segment_verified": True,
            "joint_reference_weight": self.joint_reference_weight,
            "joint_reference_mode": "weak_combined_tcp_upper_task_directions",
            "body_task_singular_values": body_sv.tolist(),
            "joint_reference_activation": float(reference_scales.max()),
            "takeover_joint_reference": reference.tolist() if wa else None,
            "collision_scope": "command_joint_limits_and_provisional_wrist_envelope_only",
            "solve_seconds": compute_seconds, "compute_seconds": compute_seconds,
        }
        return IKResult(command.copy(), next_velocity, diagnostics)
