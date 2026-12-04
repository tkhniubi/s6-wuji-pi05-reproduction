"""Pure contact-test checks. A stationary picture is never force evidence."""

from __future__ import annotations

import math


def vertical_support_extent(spec, quaternion_wxyz):
    """Half-height along world Z for the unscaled Isaac primitive shapes."""

    w, x, y, z = quaternion_wxyz
    # Last row of the local-to-world rotation matrix.
    zx, zy, zz = 2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)
    if spec.shape == "cuboid":
        return sum(abs(axis) * size / 2 for axis, size in zip((zx, zy, zz), spec.size))
    if spec.shape == "cylinder":
        return abs(zz) * spec.height / 2 + spec.radius * math.sqrt(max(0.0, 1 - zz*zz))
    if spec.shape == "capsule":
        # USD Capsule height is the axial cylinder segment, excluding end caps.
        return abs(zz) * spec.height / 2 + spec.radius
    raise ValueError(f"unsupported test shape: {spec.shape}")


def table_contact_failures(evidence):
    errors = []
    if not evidence["finite"]:
        errors.append("nonfinite_state_or_force")
    if evidence["max_downward_speed_m_s"] < 0.05 or evidence["measured_drop_m"] < 0.01:
        errors.append("free_fall_not_demonstrated")
    if evidence["filtered_contact_steps"] < 3 or evidence["max_table_normal_force_n"] <= 0.001:
        errors.append("no_measured_table_pair_contact")
    if evidence["tail_mean_table_normal_force_n"] < 0.2 * evidence["mass_kg"] * 9.81:
        errors.append("no_measured_final_support_force")
    if evidence["tail_max_linear_speed_m_s"] > 0.025 or evidence["tail_max_angular_speed_rad_s"] > 0.5:
        errors.append("not_settled")
    if evidence["tail_min_bottom_clearance_m"] < -0.002 or evidence["tail_max_bottom_clearance_m"] > 0.008:
        errors.append("not_resting_on_table_surface")
    if not evidence["within_table_footprint"]:
        errors.append("outside_table_footprint")
    return errors


def fingertip_contact_failures(evidence):
    errors = []
    if not evidence["finite"]:
        errors.append("nonfinite_state_or_force")
    if evidence["max_downward_speed_m_s"] < 0.05 or evidence["measured_drop_m"] < 0.005:
        errors.append("probe_free_fall_not_demonstrated")
    if evidence["filtered_contact_steps"] < 2 or evidence["max_fingertip_normal_force_n"] <= 0.001:
        errors.append("no_measured_index_fingertip_pair_contact")
    return errors
