"""Numerics for Duchesne-Simon Problem 2.11 for ideal tetrahedra and their edges.
Upper half-space model, one vertex at infinity, the others p1,p2,p3 in the boundary plane (the link triangle).
F(X) = min over the six edges of the hyperbolic distance; cosh^2 d(X, geodesic ij) = 2<X,U_i><X,U_j>/<U_i,U_j>
(Lorentz model, U null vectors of the ideal endpoints; checked on the vertical geodesic 0-infinity, where it gives
(|x|^2+t^2)/t^2). The closed tetrahedron is {x in triangle, |x-c|^2+t^2 >= R^2} (c, R: circumcircle).
Local maxima of F: multistart Nelder-Mead on a penalised objective, clustering, then a perturbation test (no point in a
small ball, inside the tetrahedron, has larger F). Reports local and global counts per link triangle.
usage: python3 ideal_tet.py STARTS SEED"""
import math, sys
import numpy as np
from scipy.optimize import minimize


def lor(a, b):
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


def hyp(x, y, t):
    r2 = x * x + y * y + t * t
    return np.array([(r2 + 1) / (2 * t), (r2 - 1) / (2 * t), x / t, y / t])


def null_pt(p):
    s = p[0] ** 2 + p[1] ** 2
    return np.array([(s + 1) / 2, (s - 1) / 2, p[0], p[1]])


INF = np.array([1.0, 1.0, 0.0, 0.0])


class Tet:
    def __init__(self, P):
        self.P = [np.array(p, float) for p in P]
        U = [INF] + [null_pt(p) for p in self.P]
        self.edges = [(U[i], U[j], lor(U[i], U[j])) for i in range(4) for j in range(i + 1, 4)]
        a, b, c = self.P
        d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        ux = ((a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])) / d
        uy = ((a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])) / d
        self.cc = np.array([ux, uy]); self.R2 = float((a - self.cc) @ (a - self.cc))

    def inside(self, x, y, t, tol=0.0):
        p = np.array([x, y])
        a, b, c = self.P
        def cr(o, u, v):
            return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
        s = cr(a, b, c)
        ok = all(np.sign(s) * cr(u, v, p) >= -tol for u, v in ((a, b), (b, c), (c, a)))
        return t > 0 and ok and ((p - self.cc) @ (p - self.cc) + t * t >= self.R2 - tol)

    def F(self, x, y, t):
        X = hyp(x, y, t)
        return min(math.acosh(math.sqrt(max(1.0, 2 * lor(X, Ui) * lor(X, Uj) / g))) for Ui, Uj, g in self.edges)


def local_maxima(T, starts, rng):
    def obj(z):
        x, y, s = z; t = math.exp(s)
        if not T.inside(x, y, t):
            # distance-like penalty to stay inside
            return 10.0
        return -T.F(x, y, t)
    found = []
    a, b, c = T.P
    for _ in range(starts):
        w = rng.dirichlet([1, 1, 1]); xy = w[0] * a + w[1] * b + w[2] * c
        r2 = T.R2 - (xy - T.cc) @ (xy - T.cc)
        t0 = math.sqrt(max(r2, 0)) * math.exp(rng.uniform(0.01, 1.5)) + 1e-3
        z0 = np.array([xy[0], xy[1], math.log(t0)])
        r = minimize(obj, z0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 6000})
        r = minimize(obj, r.x, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 6000})
        if r.fun < 9:
            found.append((-r.fun, r.x))
    # cluster in the hyperboloid
    clusters = []
    for v, z in sorted(found, key=lambda q: -q[0]):
        X = hyp(z[0], z[1], math.exp(z[2]))
        for cl in clusters:
            if math.acosh(max(1.0, lor(X, cl[1]))) < 1e-4:
                break
        else:
            clusters.append((v, X, z))
    # perturbation test
    maxima = []
    for v, X, z in clusters:
        ok = True
        for _ in range(400):
            dz = rng.normal(size=3) * 10 ** rng.uniform(-6, -3)
            x, y, s = z + dz; t = math.exp(s)
            if T.inside(x, y, t) and T.F(x, y, t) > v + 1e-10:
                ok = False; break
        if ok:
            maxima.append(v)
    if not maxima:
        return 0, 0, None
    best = max(maxima)
    return len(maxima), sum(1 for v in maxima if v > best - 1e-7), best


def tri_from_angles(A, B):
    C = math.pi - A - B
    # side lengths opposite angles, place vertices
    a, b, c = math.sin(A), math.sin(B), math.sin(C)
    P1 = (0.0, 0.0); P2 = (c, 0.0)
    P3 = (b * math.cos(A), b * math.sin(A))
    return [P1, P2, P3]
