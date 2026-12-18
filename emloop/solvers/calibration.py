"""Fits for instrument calibration measurements (used by ``emloop.calibrate``): numbers in, numbers out.

* ``fit_linear_response``  displacement = M @ step + c from several control steps (2x2 response with covariance).
* ``fit_response_with_drift``  the same with a constant drift velocity of the observed object as a nuisance term.
* ``centroid_step``        centre of a signal profile along a scan line.
* ``similarity``           gain, rotation and departure from a rotation-scaling of a 2x2 response.
* ``compose_compensation`` K = -J^-1 (B - C): the change of one control that cancels the effect of another, with the
                           uncertainty propagated from the three fitted responses.
* ``fit_radius_law``       r^2 = w0^2 + k^2 (I - Ic)^2 around a crossover, uncertainties by leave-one-out;
                           ``fit_radius_law_linear``: r = offset + k |I - Ic| (constant edge broadening).
* ``fit_drift_decay``      position(t) after a disturbance: exponential velocity decay against constant velocity and
                           no motion, with the interval of the decay time the data allow.

No pixels, no instrument, no specimen knowledge.
"""
from __future__ import annotations

import math

import numpy as np


# --------------------------------------------------------------------------------------------- linear 2x2 response
def fit_linear_response(steps, displacements, with_offset=True) -> dict:
    """Least squares for  d_i = M @ s_i (+ c).  steps, displacements: (n, 2).

    Returns M (2x2), c (2,), cov_M (4x4 for M.ravel(), row-major), rms (per component, same unit as d), n,
    max_residual, ok (False when the steps do not span two dimensions)."""
    S = np.asarray(steps, float).reshape(-1, 2)
    D = np.asarray(displacements, float).reshape(-1, 2)
    good = np.isfinite(S).all(axis=1) & np.isfinite(D).all(axis=1)
    S, D = S[good], D[good]
    n = len(S)
    out = {"M": np.full((2, 2), np.nan), "c": np.zeros(2), "cov_M": np.full((4, 4), np.nan), "rms": math.nan,
           "max_residual": math.nan, "n": int(n), "ok": False}
    p = 3 if with_offset else 2
    if n < p:
        return out
    A = np.hstack([S, np.ones((n, 1))]) if with_offset else S
    if np.linalg.matrix_rank(A, tol=1e-9 * max(1.0, float(np.abs(A).max()))) < p:
        return out
    X, *_ = np.linalg.lstsq(A, D, rcond=None)                    # (p, 2): columns = components of d
    res = D - A @ X
    dof = max(n - p, 1)
    s2 = (res ** 2).sum(axis=0) / dof                            # variance per component
    AtA_inv = np.linalg.inv(A.T @ A)
    M = X[:2].T                                                  # M[i, j] = d d_i / d s_j
    cov = np.zeros((4, 4))
    for i in range(2):                                           # row i of M depends on component i only
        cov[2 * i:2 * i + 2, 2 * i:2 * i + 2] = AtA_inv[:2, :2] * s2[i]
    out.update(M=M, c=X[2] if with_offset else np.zeros(2), cov_M=cov, rms=float(np.sqrt(s2.mean())),
               max_residual=float(np.abs(res).max()) if n else math.nan, ok=True,
               exact=bool(n == p))                               # exact: no residual degrees of freedom
    return out


def fit_response_with_drift(steps, times_s, positions) -> dict:
    """p_i = p0 + M @ s_i + v * t_i: a 2x2 response measured over minutes on an object that drifts with a constant
    velocity v. steps (n, 2), times (n,), positions (n, 2). Same keys as ``fit_linear_response`` plus ``v`` (2,) and
    ``sigma_v``; needs steps in two directions that are not proportional to the time (e.g. out and back)."""
    S = np.asarray(steps, float).reshape(-1, 2)
    D = np.asarray(positions, float).reshape(-1, 2)
    t = np.asarray(times_s, float).reshape(-1)
    good = np.isfinite(S).all(axis=1) & np.isfinite(D).all(axis=1) & np.isfinite(t)
    S, D, t = S[good], D[good], t[good] - (t[good].mean() if good.any() else 0.0)
    n = len(S)
    out = {"M": np.full((2, 2), np.nan), "c": np.zeros(2), "v": np.zeros(2), "sigma_v": np.full(2, np.nan),
           "cov_M": np.full((4, 4), np.nan), "rms": math.nan, "max_residual": math.nan, "n": int(n), "ok": False}
    if n < 5:
        return out
    ts = float(np.abs(t).max()) or 1.0
    A = np.hstack([S, np.ones((n, 1)), (t / ts)[:, None]])
    if np.linalg.matrix_rank(A, tol=1e-9 * float(np.abs(A).max())) < 4 or np.linalg.cond(A / np.abs(A).max(axis=0)) > 50.0:
        return out
    X, *_ = np.linalg.lstsq(A, D, rcond=None)
    res = D - A @ X
    s2 = (res ** 2).sum(axis=0) / max(n - 4, 1)
    AtA_inv = np.linalg.inv(A.T @ A)
    cov = np.zeros((4, 4))
    for i in range(2):
        cov[2 * i:2 * i + 2, 2 * i:2 * i + 2] = AtA_inv[:2, :2] * s2[i]
    out.update(M=X[:2].T, c=X[2], v=X[3] / ts, sigma_v=np.sqrt(AtA_inv[3, 3] * s2) / ts, cov_M=cov,
               rms=float(np.sqrt(s2.mean())), max_residual=float(np.abs(res).max()), ok=True, exact=bool(n == 4))
    return out


def centroid_step(offsets, signals) -> float | None:
    """Signal-weighted mean of the scan offsets along one line (the centre of a symmetric profile when the scan
    covers it; otherwise a step towards it). None when the line shows no signal."""
    x, w = np.asarray(offsets, float), np.clip(np.asarray(signals, float), 0.0, None)
    tot = float(w.sum())
    return None if tot <= 0 else float((w * x).sum() / tot)


def similarity(M) -> dict:
    """Closest rotation-scaling  g * Rot(theta)  to M (least squares), and how far M is from it.

    Returns gain, rot_deg, nonconformity (|M - g Rot| / |M|, Frobenius; 0 for a pure rotation-scaling),
    det_sign (-1: M contains a mirror, then a rotation-scaling is the wrong model)."""
    M = np.asarray(M, float).reshape(2, 2)
    a = 0.5 * (M[0, 0] + M[1, 1])
    b = 0.5 * (M[1, 0] - M[0, 1])
    g, th = math.hypot(a, b), math.atan2(b, a)
    R = g * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    nrm = float(np.linalg.norm(M))
    return {"gain": float(g), "rot_deg": float(math.degrees(th)),
            "nonconformity": float(np.linalg.norm(M - R) / nrm) if nrm > 0 else math.nan,
            "det_sign": float(np.sign(np.linalg.det(M)))}


def _draw(fit, rng):
    cov = np.asarray(fit["cov_M"], float)
    if not np.isfinite(cov).all():
        return np.asarray(fit["M"], float)
    return rng.multivariate_normal(np.asarray(fit["M"], float).ravel(), cov).reshape(2, 2)


def compose_compensation(J_fit, B_fit, C_fit=None, n_draw=4000, seed=0) -> dict:
    """K = -J^-1 (B - C).

    J: effect of the compensating control on the observed position, B: effect of the disturbing control on it,
    C: the part of B that is no displacement relative to the object (e.g. the scene moving with the view); all three
    in the same frame and unit. K maps a change of the disturbing control onto the change of the compensating control
    that keeps the observed point on the object. Uncertainties by sampling the fitted covariances."""
    def K_of(J, B, C):
        return -np.linalg.solve(J, B - C)
    J, B = np.asarray(J_fit["M"], float), np.asarray(B_fit["M"], float)
    C = np.zeros((2, 2)) if C_fit is None else np.asarray(C_fit["M"], float)
    K = K_of(J, B, C)
    sim = similarity(K)
    rng = np.random.default_rng(seed)
    Ks, gs, rs = [], [], []
    for _ in range(int(n_draw)):
        Kd = K_of(_draw(J_fit, rng), _draw(B_fit, rng), C if C_fit is None else _draw(C_fit, rng))
        s = similarity(Kd)
        Ks.append(Kd)
        gs.append(s["gain"])
        rs.append((s["rot_deg"] - sim["rot_deg"] + 180.0) % 360.0 - 180.0)
    Ks = np.array(Ks)
    return {"K": K, "sigma_K": Ks.std(axis=0), "gain": sim["gain"], "sigma_gain": float(np.std(gs)),
            "rot_deg": sim["rot_deg"], "sigma_rot_deg": float(np.std(rs)), "nonconformity": sim["nonconformity"],
            "det_sign": sim["det_sign"]}


# --------------------------------------------------------------------------------------------- slope
def fit_line(x, y) -> dict:
    """y = a + b x. Returns slope b, sigma_slope, intercept, rms, n."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    n = len(x)
    if n < 2 or np.ptp(x) == 0:
        return {"slope": math.nan, "sigma_slope": math.nan, "intercept": math.nan, "rms": math.nan, "n": int(n)}
    A = np.vstack([x, np.ones(n)]).T
    (b, a), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - (a + b * x)
    s2 = float((res ** 2).sum() / max(n - 2, 1))
    return {"slope": float(b), "sigma_slope": float(math.sqrt(s2 / ((x - x.mean()) ** 2).sum())) if n > 2 else math.nan,
            "intercept": float(a), "rms": float(math.sqrt(s2)), "n": int(n)}


# --------------------------------------------------------------------------------------------- radius law
def _hyperbola(s, r):
    s0 = float(s.mean())
    a, b, c = np.polyfit(s - s0, r ** 2, 2)
    if a <= 0:
        return None
    Ic = s0 - b / (2 * a)
    w2 = c - b * b / (4 * a)
    return float(Ic), float(math.sqrt(a)), float(math.sqrt(max(w2, 0.0)))


def fit_radius_law(settings, radii_nm, valid=None) -> dict:
    """r^2 = w0^2 + k^2 (I - Ic)^2  ->  Ic, k (nm per unit), w0 (nm) with leave-one-out uncertainties.

    Needs >= 5 valid points with the minimum inside the scanned range. ``rms_nm`` is the residual of the radius;
    ``n_below`` / ``n_above`` count the points on either side of the crossover."""
    s, r = np.asarray(settings, float), np.asarray(radii_nm, float)
    ok = np.isfinite(r) & np.isfinite(s) & (np.ones(len(r), bool) if valid is None else np.asarray(valid, bool))
    s, r = s[ok], r[ok]
    out = {"Ic": math.nan, "k": math.nan, "w0": math.nan, "sigma_Ic": math.nan, "sigma_k": math.nan,
           "sigma_w0": math.nan, "rms_nm": math.nan, "n": int(len(s)), "n_below": 0, "n_above": 0, "ok": False}
    if len(s) < 5:
        return out
    full = _hyperbola(s, r)
    if full is None:
        return out
    Ic, k, w0 = full
    pred = np.sqrt(w0 ** 2 + k ** 2 * (s - Ic) ** 2)
    loo = [f for f in (_hyperbola(np.delete(s, i), np.delete(r, i)) for i in range(len(s))) if f is not None]
    n = len(loo)
    if n >= 3:
        L = np.array(loo)
        sig = np.sqrt((n - 1) / n * ((L - L.mean(axis=0)) ** 2).sum(axis=0))        # jackknife
    else:
        sig = np.full(3, math.nan)
    out.update(Ic=Ic, k=k, w0=w0, sigma_Ic=float(sig[0]), sigma_k=float(sig[1]), sigma_w0=float(sig[2]),
               rms_nm=float(np.sqrt(np.mean((pred - r) ** 2))), n_below=int((s < Ic).sum()), n_above=int((s > Ic).sum()),
               ok=bool(s.min() < Ic < s.max()))
    return out


def _vee(s, r):
    """r = c + k |I - Ic|: for a given Ic linear in (c, k); Ic by a bracketed search on the residual."""
    def sse(Ic):
        A = np.vstack([np.ones(len(s)), np.abs(s - Ic)]).T
        X, *_ = np.linalg.lstsq(A, r, rcond=None)
        return float(((r - A @ X) ** 2).sum()), X
    grid = np.linspace(s.min(), s.max(), 201)
    j = int(np.argmin([sse(g)[0] for g in grid]))
    lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    for _ in range(60):                                          # golden-section refinement
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if sse(a)[0] < sse(b)[0]:
            hi = b
        else:
            lo = a
    Ic = 0.5 * (lo + hi)
    e, X = sse(Ic)
    return float(Ic), float(X[1]), float(X[0]), e


def fit_radius_law_linear(settings, radii_nm, valid=None) -> dict:
    """r = offset + k |I - Ic|  ->  Ic, k (nm per unit), offset (nm; edge broadening of the measured disc) with
    leave-one-out uncertainties. Same conditions and keys as ``fit_radius_law`` (``offset`` in place of ``w0``)."""
    s, r = np.asarray(settings, float), np.asarray(radii_nm, float)
    ok = np.isfinite(r) & np.isfinite(s) & (np.ones(len(r), bool) if valid is None else np.asarray(valid, bool))
    s, r = s[ok], r[ok]
    out = {"Ic": math.nan, "k": math.nan, "offset": math.nan, "sigma_Ic": math.nan, "sigma_k": math.nan,
           "sigma_offset": math.nan, "rms_nm": math.nan, "n": int(len(s)), "n_below": 0, "n_above": 0, "ok": False}
    if len(s) < 5:
        return out
    Ic, k, c, e = _vee(s, r)
    L = np.array([_vee(np.delete(s, i), np.delete(r, i))[:3] for i in range(len(s))])
    n = len(L)
    sig = np.sqrt((n - 1) / n * ((L - L.mean(axis=0)) ** 2).sum(axis=0))
    nb, na = int((s < Ic).sum()), int((s > Ic).sum())
    out.update(Ic=Ic, k=k, offset=c, sigma_Ic=float(sig[0]), sigma_k=float(sig[1]), sigma_offset=float(sig[2]),
               rms_nm=float(math.sqrt(e / len(s))), n_below=nb, n_above=na, ok=bool(k > 0 and nb >= 2 and na >= 2))
    return out


# --------------------------------------------------------------------------------------------- drift decay
def _lin_sse(A, P):
    X, *_ = np.linalg.lstsq(A, P, rcond=None)
    res = P - A @ X
    return float((res ** 2).sum()), X


def fit_drift_decay(t_s, pos_nm, tau_grid_s=None, min_amplitude_sigma=5.0) -> dict:
    """Position after a disturbance at t = 0:  p(t) = p_inf + a * exp(-t / tau)  (velocity decays with tau; one tau
    for both axes), compared with constant velocity  p = p0 + v t  and with no motion.

    t_s (n,), pos_nm (n, 2). Returns
      tau_s, tau_lo_s, tau_hi_s   best decay time and the interval with chi^2 <= chi^2_min + 1 (noise from the best
                                  fit's residuals); tau_hi_s = inf when the grid's upper end is still inside,
      v0_nm_s                     initial velocity -a / tau (2,), speed0_nm_s,
      rms_decay_nm, rms_linear_nm, rms_static_nm   residual per component of the three models,
      travel_nm                   |p(last) - p(first)|,
      constrained                 True when tau is bounded on both sides inside the grid AND the decaying part is
                                  larger than ``min_amplitude_sigma`` x the residual AND it fits better than the
                                  straight line; otherwise the data do not determine a decay time,
      verdict                     one of "decay", "constant_velocity", "no_drift", "too_few_points"."""
    t = np.asarray(t_s, float)
    P = np.asarray(pos_nm, float).reshape(-1, 2)
    good = np.isfinite(t) & np.isfinite(P).all(axis=1)
    t, P = t[good], P[good]
    n = len(t)
    out = {"tau_s": math.nan, "tau_lo_s": math.nan, "tau_hi_s": math.nan, "v0_nm_s": [math.nan, math.nan],
           "speed0_nm_s": math.nan, "rms_decay_nm": math.nan, "rms_linear_nm": math.nan, "rms_static_nm": math.nan,
           "travel_nm": math.nan, "amplitude_nm": math.nan, "n": int(n), "span_s": float(np.ptp(t)) if n else 0.0,
           "constrained": False, "verdict": "too_few_points"}
    if n < 6:
        return out
    one = np.ones((n, 1))
    sse_static, _ = _lin_sse(one, P)
    sse_lin, Xl = _lin_sse(np.hstack([one, t[:, None]]), P)
    span = float(np.ptp(t))
    grid = np.asarray(tau_grid_s if tau_grid_s is not None else np.geomspace(span / 60.0, span * 30.0, 240), float)
    sse = np.empty(len(grid))
    Xs = []
    for i, tau in enumerate(grid):
        sse[i], X = _lin_sse(np.hstack([one, np.exp(-t / tau)[:, None]]), P)
        Xs.append(X)
    j = int(np.argmin(sse))
    tau, X = float(grid[j]), Xs[j]
    a = X[1]
    dof = max(2 * n - 5, 1)                                      # 2 p_inf + 2 a + tau
    s2 = sse[j] / dof
    inside = np.nonzero(sse <= sse[j] + max(s2, 1e-300))[0]
    lo, hi = float(grid[max(inside[0] - 1, 0)]), float(grid[min(inside[-1] + 1, len(grid) - 1)])   # + one grid step
    bounded = inside[0] > 0 and inside[-1] < len(grid) - 1
    rms_d = math.sqrt(sse[j] / (2 * n))
    rms_l, rms_s = math.sqrt(sse_lin / (2 * n)), math.sqrt(sse_static / (2 * n))
    amp = float(np.hypot(*a)) * (1.0 - math.exp(-span / tau))     # decaying travel inside the observed span
    v0 = -a / tau
    travel = float(np.hypot(*(P[-1] - P[0])))
    noise = max(rms_d, 1e-12)
    moving = max(amp, travel) > min_amplitude_sigma * noise and rms_s > 1.5 * noise
    constrained = bool(bounded and moving and rms_l > 1.2 * noise)
    verdict = "decay" if constrained else ("constant_velocity" if moving else "no_drift")
    out.update(tau_s=tau, tau_lo_s=lo, tau_hi_s=hi if inside[-1] < len(grid) - 1 else math.inf,
               v0_nm_s=[float(v0[0]), float(v0[1])], speed0_nm_s=float(np.hypot(*v0)),
               v_linear_nm_s=[float(Xl[1][0]), float(Xl[1][1])], rms_decay_nm=rms_d, rms_linear_nm=rms_l,
               rms_static_nm=rms_s, travel_nm=travel, amplitude_nm=amp, constrained=constrained, verdict=verdict)
    return out
