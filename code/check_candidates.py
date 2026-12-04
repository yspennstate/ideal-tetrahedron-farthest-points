"""Local test of the candidate maximizers of the distance to the six edges of an ideal tetrahedron.

For each link triangle (angles A at P1, B at P2, C = 180 - A - B at P3, in degrees):
 1. candidates: multistart Nelder-Mead on the distance to the edges (fo_test.candidates), clustered at hyperbolic
    distance 1e-4;
 2. local test of each candidate z0: maximize tau subject to  d_e(z) >= tau  (six edges),  the four constraints of the
    closed tetrahedron, and  |z - z0| <= r  (coordinates x, y, log t), by SLSQP from 12 starts in the ball, for
    r = 1e-2 and r = 1e-3. The candidate is accepted as a local maximizer if no start improves on its value by more
    than 1e-9 for either radius;
 3. global maximizers: accepted candidates whose value is within 1e-7 of the largest accepted value;
 4. the counts predicted by Theorem 1.1 of the paper.
usage: python3 check_candidates.py STARTS SEED [FIRST_CASE]"""
import math, sys
import numpy as np
from scipy.optimize import minimize
from ideal_tet import Tet, tri_from_angles
from fo_test import candidates, edge_d, cons


def ball_gain(T, z0, r, rng, starts=12):
    v0 = float(edge_d(T, z0).min())
    best = v0
    def cl(w):  # keep trial steps finite: log-height clamped to within 1 of the candidate's
        return np.array([w[0], w[1], min(max(w[2], z0[2] - 1.0), z0[2] + 1.0)])
    cs = [{"type": "ineq", "fun": lambda w: edge_d(T, cl(w)) - w[3]},
          {"type": "ineq", "fun": lambda w: cons(T, cl(w))},
          {"type": "ineq", "fun": lambda w: r * r - float((w[:3] - z0) @ (w[:3] - z0))}]
    for k in range(starts):
        u = rng.normal(size=3); u *= (0.0 if k == 0 else rng.uniform(0, 0.9) * r) / max(np.linalg.norm(u), 1e-300)
        w0 = np.append(z0 + u, 0.0)
        w0[3] = float(edge_d(T, w0[:3]).min()) - 1e-12
        if (cons(T, w0[:3]) < -1e-12).any():
            continue
        res = minimize(lambda w: -w[3], w0, method="SLSQP", constraints=cs,
                       options={"ftol": 1e-14, "maxiter": 500})
        w = res.x
        if (cons(T, w[:3]) >= -1e-10).all() and float((w[:3] - z0) @ (w[:3] - z0)) <= r * r * (1 + 1e-9):
            best = max(best, float(edge_d(T, w[:3]).min()))
    return best - v0


def predicted(A, B):
    C = 180.0 - A - B
    ang = sorted([A, B, C])
    if ang[2] < 90 - 1e-9:
        top = ang[2]
        j = sum(1 for a in (A, B, C) if abs(a - top) < 1e-9)
        n = {1: 4, 2: 2, 3: 1}[j]
        return n, n
    if abs(ang[2] - 90) < 1e-9:
        return 4, 4
    # obtuse at the vertex with angle C' = max; normalize the other two vertices to 0, 1
    al, be = [a for a in (A, B, C) if a != ang[2]] if ang[0] != ang[1] else (ang[0], ang[1])
    ta, tb = math.tan(math.radians(al)), math.tan(math.radians(be))
    d = tb / (ta + tb); b2 = (ta * tb / (ta + tb)) ** 2
    if abs(al - be) < 1e-9:
        return 8, 8
    ok = lambda d: b2 < d * d * (2 - d) / (1 + d)
    return 4 * (ok(d) + ok(1 - d)), 4


if __name__ == "__main__":
    starts, seed = int(sys.argv[1]), int(sys.argv[2])
    rng = np.random.default_rng(seed)
    cases = [("equilateral", 60, 60), ("acute, two longest sides", 50, 65), ("acute, one longest side", 70, 55),
             ("acute scalene", 55, 70.5), ("right isosceles", 45, 45), ("right scalene", 60, 30),
             ("obtuse isosceles", 30, 30), ("obtuse scalene", 40, 30), ("obtuse scalene", 20, 30),
             ("obtuse scalene", 50, 30), ("obtuse scalene, z=-0.2+1.1i", 33.09, 22.40),
             ("obtuse scalene, z=0.3+1.2i", 49.98, 28.18)]
    for name, A, B in cases[int(sys.argv[3]) if len(sys.argv) > 3 else 0:]:
        T = Tet(tri_from_angles(math.radians(A), math.radians(B)))
        cl = candidates(T, starts, rng)
        acc = []
        for v, z in cl:
            g = max(ball_gain(T, z, 1e-2, rng), ball_gain(T, z, 1e-3, rng))
            if g <= 1e-9:
                acc.append(v)
        top = max(acc) if acc else float("nan")
        glob = sum(1 for v in acc if v > top - 1e-7)
        pl, pg = predicted(A, B)
        C = round(180 - A - B, 2)
        print(f"{name} ({A},{B},{C}): candidates {len(cl)}, local maximizers {len(acc)} (predicted {pl}), "
              f"global {glob} (predicted {pg}), max distance {top:.9f}", flush=True)
