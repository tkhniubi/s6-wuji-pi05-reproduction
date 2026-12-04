"""Small checked rigid-body kinematics helpers, independent of Isaac and NumPy."""

from .protocol import PacketError, finite_number, vector


def shift_jacobian_reference_point(jacobian, offset_m):
    """Shift a geometric 6xN Jacobian from A to B, in the SAME world frame.

    offset_m = p_B - p_A. For each column v_B = v_A + omega cross offset.
    Equivalently Jv_B = Jv_A - skew(offset) @ Jomega. Angular rows unchanged.
    This changes the linear-velocity evaluation point, not coordinate axes.
    """
    if not isinstance(jacobian, (list, tuple)) or len(jacobian) != 6:
        raise PacketError("geometric Jacobian must have six rows")
    if not isinstance(jacobian[0], (list, tuple)) or not 1 <= len(jacobian[0]) <= 256:
        raise PacketError("Jacobian must have 1..256 columns")
    count = len(jacobian[0])
    values = tuple(vector(row, count, "Jacobian row") for row in jacobian)
    rx, ry, rz = vector(offset_m, 3, "Jacobian reference point offset")
    result = [list(row) for row in values]
    for index in range(count):
        wx, wy, wz = (values[row][index] for row in (3, 4, 5))
        result[0][index] += wy * rz - wz * ry
        result[1][index] += wz * rx - wx * rz
        result[2][index] += wx * ry - wy * rx
    return tuple(tuple(finite_number(value, "shifted Jacobian") for value in row) for row in result)
