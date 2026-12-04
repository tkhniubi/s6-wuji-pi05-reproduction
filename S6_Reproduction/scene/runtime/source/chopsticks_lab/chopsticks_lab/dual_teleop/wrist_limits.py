"""Coupled q6/q7 simulation limits derived from the CAD/collider grid audit.

The URDF box of independent limits includes physically intersecting corners.
Keep self collision enabled. This limiter only clips commanded motion along its
proposed segment; it does not teleport state, solve IK or certify a real robot.
"""
from bisect import bisect_right
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]


class WristEnvelope:
    def __init__(self, path=None):
        self.path=Path(path) if path else ROOT/'configs/teleop/tianji_wrist_envelope.json'
        self.spec=json.loads(self.path.read_text())
        if self.spec['schema']!='tianji_wrist_envelope.v1':raise ValueError('invalid wrist envelope')
        self.knots=self.spec['sides']
        self.axes={s:[v[0] for v in rows] for s,rows in self.knots.items()}

    def bounds(self, side, q6):
        rows=self.knots[side];xs=self.axes[side]
        if q6 < xs[0]-1e-6 or q6 > xs[-1]+1e-6:return None
        i=max(0,min(len(rows)-2,bisect_right(xs,q6)-1))
        alpha=(q6-xs[i])/(xs[i+1]-xs[i])
        return tuple((1-alpha)*rows[i][j]+alpha*rows[i+1][j] for j in (1,2))

    def allows(self, side, pair, tolerance=1e-6):
        b=self.bounds(side,pair[0])
        return b is not None and b[0]-tolerance<=pair[1]<=b[1]+tolerance

    def limit_segment(self, side, previous, proposed):
        if not self.allows(side,previous):
            raise ValueError('wrist command outside verified envelope; reset to a valid startup')
        # Per-physics slew is <0.2 deg, below the 5 deg knots. Check midpoint
        # as well so a move across a knot does not skip a narrower constraint.
        def interpolate(u):return tuple(a+u*(b-a) for a,b in zip(previous,proposed))
        # Stored targets are float32. Check their validity with roundoff tolerance,
        # but choose NEW boundary targets against the strict envelope so the
        # tolerance cannot accumulate on every step.
        def strict(pair):return self.allows(side,pair,tolerance=0.)
        if strict(proposed) and strict(interpolate(.5)):return proposed,False
        lo,hi=0.,1.
        for _ in range(16):
            mid=(lo+hi)/2
            if strict(interpolate(mid)):lo=mid
            else:hi=mid
        return interpolate(lo),True
