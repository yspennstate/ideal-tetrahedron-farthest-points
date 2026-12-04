"""Candidate maximizers of the distance to the edges (candidates), and helpers edge_d, cons used by
check_candidates.py. verdict() is a first-order filter only: it is necessary, not sufficient, for a local maximum;
local maximality is decided by check_candidates.py."""
import math, sys
import numpy as np
from scipy.optimize import minimize, linprog
from ideal_tet import Tet, tri_from_angles, hyp, lor


def edge_d(T, z):
    x, y, s = z; X = hyp(x, y, math.exp(s))
    return np.array([math.acosh(math.sqrt(max(1.0, 2 * lor(X, Ui) * lor(X, Uj) / g))) for Ui, Uj, g in T.edges])


def cons(T, z):
    x, y, s = z; t = math.exp(s); p = np.array([x, y]); a, b, c = T.P
    def cr(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    sg = np.sign(cr(a, b, c))
    side = [sg * cr(u, v, p) / np.linalg.norm(v - u) for u, v in ((a, b), (b, c), (c, a))]
    return np.array(side + [(p - T.cc) @ (p - T.cc) + t * t - T.R2])


def grad(f, z, h=1e-7):
    g = []
    for i in range(3):
        e = np.zeros(3); e[i] = h
        g.append((f(z + e) - f(z - e)) / (2 * h))
    return np.array(g).T


def candidates(T, starts, rng):
    def obj(z):
        x, y, s = z; t = math.exp(s)
        return 10.0 if not T.inside(x, y, t) else -T.F(x, y, t)
    out = []
    a, b, c = T.P
    for _ in range(starts):
        w = rng.dirichlet([1, 1, 1]); xy = w[0] * a + w[1] * b + w[2] * c
        r2 = T.R2 - (xy - T.cc) @ (xy - T.cc)
        z0 = np.array([xy[0], xy[1], math.log(math.sqrt(max(r2, 0)) * math.exp(rng.uniform(0.01, 1.5)) + 1e-3)])
        r = minimize(obj, z0, method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-14, "maxiter": 8000})
        r = minimize(obj, r.x, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 8000})
        if r.fun < 9:
            out.append((-r.fun, r.x))
    cl = []
    for v, z in sorted(out, key=lambda q: -q[0]):
        X = hyp(z[0], z[1], math.exp(z[2]))
        if all(math.acosh(max(1.0, lor(X, hyp(w[0], w[1], math.exp(w[2]))))) > 1e-4 for _, w in cl):
            cl.append((v, z))
    return cl


def verdict(T, z):
    d = edge_d(T, z); m = d.min()
    act = np.where(d < m + 1e-6)[0]
    G = grad(lambda w: edge_d(T, w), z)[act]
    cv = cons(T, z); cact = np.where(cv < 1e-7 * max(1, abs(T.R2)))[0]
    C = grad(lambda w: cons(T, w), z)[cact] if len(cact) else np.zeros((0, 3))
    # variables v (3), tau; minimize -tau
    A_ub = np.vstack([np.hstack([-G, np.ones((len(G), 1))]), np.hstack([-C, np.zeros((len(C), 1))])]) if len(C) else \
        np.hstack([-G, np.ones((len(G), 1))])
    b_ub = np.zeros(len(A_ub))
    r = linprog([0, 0, 0, -1], A_ub=A_ub, b_ub=b_ub, bounds=[(-1, 1)] * 3 + [(None, 1)], method="highs")
    tau = -r.fun if r.status == 0 else float("nan")
    return m, len(act), len(cact), tau
