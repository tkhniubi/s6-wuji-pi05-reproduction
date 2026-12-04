"""Pure geometry for an opt-in simulation experiment (not measured hardware)."""
import math


def flat_sided_tapered_mesh(proximal_diameter, distal_diameter, length, sides=32):
    """Two parallel flats at x=+/-0.75r, connected by circular side arcs.

    Local x is approximately world vertical in the tabletop scene. Explicit
    arc endpoints make the flats real collision faces, not just a material.
    """
    if any(not math.isfinite(v) or v <= 0 for v in (proximal_diameter, distal_diameter, length)):
        raise ValueError("positive finite dimensions required")
    a = math.acos(.75)
    angles = [a + (math.pi - 2*a)*i/16 for i in range(17)]
    angles += [math.pi+a + (math.pi-2*a)*i/16 for i in range(17)]
    n = len(angles)
    points = [(d/2*math.cos(t), d/2*math.sin(t), z)
              for z,d in ((-length/2,distal_diameter),(length/2,proximal_diameter))
              for t in angles]
    faces = [list(reversed(range(n))), list(range(n,2*n))]
    faces += [[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
    return points, faces


def trim_height(current, direction):
    """One physical key press = 2 mm; total travel limited to +/-30 mm."""
    return max(-.03, min(.03, current + direction*.002))


def advance_height(current, direction, dt):
    """Continuous keyboard-only wrist command, 20 mm/s, -60/+150 mm."""
    if direction not in (-1, 0, 1) or not math.isfinite(dt) or not 0 < dt <= .1:
        raise ValueError("invalid height step")
    return max(-.06, min(.15, current + direction*.02*dt))


def wrist_direction(held):
    return (int("TRIM_RIGHT" in held)-int("TRIM_LEFT" in held),
            int("TRIM_FORWARD" in held)-int("TRIM_BACK" in held),
            int("TRIM_UP" in held)-int("TRIM_DOWN" in held))


def advance_translation(offset, direction, dt):
    if len(offset) != 3 or len(direction) != 3 or not math.isfinite(dt) or not 0 < dt <= .1:
        raise ValueError("invalid translation step")
    if any(not math.isfinite(v) for v in offset) or any(v not in (-1,0,1) for v in direction):
        raise ValueError("invalid translation vector")
    norm = max(1., math.sqrt(sum(v*v for v in direction)))
    return tuple(max(lo, min(hi, o + d/norm*.02*dt))
                 for o,d,lo,hi in zip(offset,direction,(-.15,-.15,-.06),(.15,.15,.15)))


def bounded_wrist_step(offset, actual, direction, dt, *, reanchor=False):
    """Discard stale target on a new direction; retain original workspace bounds.

    No teleport: the returned Cartesian target still goes through rate-limited IK.
    An already-outside actual pose must not cause a large clamped recovery jump.
    """
    if len(actual) != 3 or any(not math.isfinite(v) for v in actual):
        raise ValueError("invalid measured TCP")
    base = tuple(actual) if reanchor else tuple(offset)
    proposed = advance_translation(base, direction, dt)
    error = lambda p: math.sqrt(sum((a-b)**2 for a,b in zip(p,actual)))
    if error(proposed) <= .01:
        return proposed, "REANCHORED" if reanchor else "ADVANCING"
    if not reanchor and error(proposed) < error(base):
        return proposed, "ERROR_REDUCING"
    return base, "TARGET_LEAD_LIMIT"
