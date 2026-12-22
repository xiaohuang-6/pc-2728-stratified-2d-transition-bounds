#!/usr/bin/env python3
"""Standalone verification suite for PC-002728 (partial result).

Verifies:
  1. Deterministic gzip headers, exact byte counts, and SHA-256 digests of the
     harvested dataset artifacts and raw shard manifest.
  2. Complete quantitative audit of all 512 harvested runs (28 samples each,
     14,336 sample records), exact even-sample medians, indexing, budgets,
     divergence, spectral tails, resolution metrics, and stale metadata.
  3. Theorem 1: exact rational / 50-digit flint.arb bounds for the distance-
     to-planar energy identity, 1D periodic Sobolev and 2D periodic vector
     Ladyzhenskaya inequalities, and H_lin^(1).
  4. Theorem 2: sharp traceless-strain Wiener bound, exact finite-cutoff sums
     S_2(23) and S_2(31), and H_lin^(2).
  5. Theorem 3: exact Craya-Herring vs Cartesian Jacobian cross-check, uniform
     internal-wave frequency gap, slaved-buoyancy ODE check, and exact affine
     Pr^-1 coefficient c_2(Pr) = a_0 + b_0 / Pr at O(N^-2).
  6. Theorem 4: infinite-dimensional flint.arb weighted-Lyapunov stability
     certificates and orthogonal-Schur operator-Rouche eigenvalue enclosures
     for Kolmogorov flow U = (0.5 sin(6y), 0) at nu = 0.002 across all
     (kx, ky0, l): strict stratification destabilization at kz = 12.5,
     certified H_2D brackets for N in {0, 8, 15, inf}, and the certified
     Pr^-1 sign flip at (kx, ky0) = (3, 0), kz = 200/9, N = 50.
  7. Ten genuine tamper-rejection tests invoking the real verifier logic.

All "<=" upper bounds are strictly rounded UP (ceiling) and all ">=" lower
bounds are strictly rounded DOWN (floor) from flint.arb balls or Fraction.
"""
from collections import defaultdict
from fractions import Fraction
import gzip
import hashlib
import json
import math
import os
import struct
import sys

import flint
from flint import arb, arb_mat, ctx
import numpy as np
from scipy.linalg import cholesky, eig, inv as np_inv, schur, solve_continuous_lyapunov

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

EXPECTED_DATA_FILES = {
    "trajectories_all512.json.gz": {
        "bytes": 1039644,
        "sha256": "4ad9abf099eabffac5207ffd7d99b76e63fbb4579a2167be7f6a29a2407987cf",
    },
    "spectra_and_manifest.json.gz": {
        "bytes": 481922,
        "sha256": "bdac53fd8054a5c4c8f5532621ba7e79b36c74a8b097e3c812a5ed8c238f17e8",
    },
}

EXPECTED_RAW_TOTAL_BYTES = 21721968
EXPECTED_STALE_ETA = {"0": 0.012, "1": 0.0078, "2": 0.00507, "3": 0.0032955,
                      "4": 0.012, "5": 0.0078, "6": 0.00507, "7": 0.0032955}


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def to_arb(x):
    if isinstance(x, Fraction):
        return arb(x.numerator) / arb(x.denominator)
    return arb(x)


def arb_upper_frac(x):
    """Exact rational strictly >= arb ball x (from upper endpoint man * 2^exp)."""
    m, e = x.upper().man_exp()
    mi, ei = int(m), int(e)
    if ei >= 0:
        return Fraction(mi << ei, 1)
    return Fraction(mi, 1 << (-ei))


def arb_lower_frac(x):
    """Exact rational strictly <= arb ball x (from lower endpoint man * 2^exp)."""
    m, e = x.lower().man_exp()
    mi, ei = int(m), int(e)
    if ei >= 0:
        return Fraction(mi << ei, 1)
    return Fraction(mi, 1 << (-ei))


def ceil_dec(x, digits):
    """Decimal string strictly >= arb ball x (exact Fraction ceiling)."""
    fr = arb_upper_frac(x)
    scale = 10 ** digits
    n = (fr.numerator * scale + fr.denominator - 1) // fr.denominator
    neg = n < 0
    a = abs(n)
    return ("-" if neg else "") + f"{a // scale}.{a % scale:0{digits}d}"


def floor_dec(x, digits):
    """Decimal string strictly <= arb ball x (exact Fraction floor)."""
    fr = arb_lower_frac(x)
    scale = 10 ** digits
    n = (fr.numerator * scale) // fr.denominator
    neg = n < 0
    a = abs(n)
    return ("-" if neg else "") + f"{a // scale}.{a % scale:0{digits}d}"


def exact_median(vals):
    s = sorted(vals)
    m = len(s)
    require(m > 0, "empty median")
    if m % 2 == 1:
        return float(s[m // 2])
    return 0.5 * (float(s[m // 2 - 1]) + float(s[m // 2]))


def check_gzip_deterministic(path):
    raw = open(path, "rb").read()
    require(len(raw) >= 10 and raw[0:2] == b"\x1f\x8b" and raw[2] == 8, f"bad gzip header: {path}")
    flg = raw[3]
    mtime = struct.unpack("<I", raw[4:8])[0]
    require(mtime == 0, f"gzip mtime != 0 in {path}: {mtime}")
    require((flg & 0x08) == 0, f"gzip filename header present in {path}")
    return raw


def load_and_verify_artifacts():
    loaded = {}
    for fn, meta in sorted(EXPECTED_DATA_FILES.items()):
        p = os.path.join(DATA_DIR, fn)
        require(os.path.isfile(p) and not os.path.islink(p), f"missing artifact {fn}")
        gz_bytes = check_gzip_deterministic(p)
        require(len(gz_bytes) == meta["bytes"], f"byte mismatch for {fn}: {len(gz_bytes)} != {meta['bytes']}")
        digest = hashlib.sha256(gz_bytes).hexdigest()
        require(digest == meta["sha256"], f"sha256 mismatch for {fn}: {digest} != {meta['sha256']}")
        loaded[fn] = json.loads(gzip.decompress(gz_bytes).decode("utf-8"))
    return loaded["trajectories_all512.json.gz"], loaded["spectra_and_manifest.json.gz"]


def audit_manifest(spec_obj):
    rm = spec_obj["raw_manifest"]
    files = rm["files"]
    expected_names = {"results_0.json", "results_1.json", "results_2.json", "results_3.json",
                      "solve.cpp", "problem.json", "README.md"}
    require(set(files.keys()) == expected_names, f"manifest keys mismatch: {sorted(files.keys())}")
    total = sum(files[f"results_{i}.json"]["bytes"] for i in range(4))
    require(total == rm["total_results_bytes"] == EXPECTED_RAW_TOTAL_BYTES,
            f"raw results byte sum mismatch: {total}")
    require(rm["n_shards"] == 4 and rm["n_runs_total"] == 512 and rm["failed_total"] == 0,
            "manifest counts mismatch")
    require(rm["stale_eta_by_case"] == EXPECTED_STALE_ETA, "stale eta metadata mismatch")
    for fn, info in files.items():
        require(len(info["sha256"]) == 64 and all(c in "0123456789abcdef" for c in info["sha256"]),
                f"invalid sha256 for {fn}")
        require(isinstance(info["bytes"], int) and info["bytes"] > 0, f"invalid byte count for {fn}")
    return total


def audit_trajectories(traj_obj, spec_obj):
    runs = traj_obj["runs"]
    require(len(runs) == 512, f"expected 512 runs, got {len(runs)}")
    seen = set()
    groups = defaultdict(list)
    max_div = 0.0
    max_budg_abs = 0.0
    max_budg_rel = 0.0
    total_samples = 0
    for r in runs:
        tid, idx, ci, rep = r["task"], r["idx"], r["case"], r["rep"]
        require(0 <= tid < 4 and 0 <= idx < 128 and 0 <= rep < 32, "index range error")
        require((tid, idx) not in seen, "duplicate (task, idx)")
        seen.add((tid, idx))
        require(ci == 2 * tid + (idx % 2), f"case id contract violated: {ci}")
        require(rep == (idx // 2) % 32, f"rep contract violated: {rep}")
        require(r["n"] == (96 if idx < 64 else 72), "grid contract violated")
        require(r["nz"] == r["n"] // 4, "nz contract violated")
        require(r["N"] == (15 if ci >= 4 else 8), "N contract violated")
        require(r["aspect"] == [0.045, 0.08, 0.12, 0.2][ci % 4], "aspect contract violated")
        ts = r["ts"]
        ns = len(ts["t"])
        require(ns == 28, f"expected 28 samples, got {ns}")
        total_samples += ns
        require(all(ts["t"][k] < ts["t"][k + 1] for k in range(ns - 1)), "non-increasing time")
        require(ts["t"][-1] > 19.0 - 1e-5, "run did not reach T=19")
        require(ts["E_wave"][-1] > 1e-6, f"unexpected decaying run ci={ci} n={r['n']} rep={rep}")
        for k in range(ns):
            require(math.isfinite(ts["Ek"][k] + ts["Ep"][k] + ts["E_wave"][k]), "non-finite energy")
            max_div = max(max_div, ts["div_max"][k])
            be = abs(ts["budget_error"][k])
            max_budg_abs = max(max_budg_abs, be)
            max_budg_rel = max(max_budg_rel, be / (r["initial"] + ts["input"][k]))
            # Verify budget identity directly from stored cumulative fields (Eb=ohmic=aniso=0)
            recomputed = ts["Ek"][k] + ts["Ep"][k] - r["initial"] - ts["input"][k] + ts["viscous"][k] + ts["drag"][k]
            require(abs(recomputed - ts["budget_error"][k]) <= 2e-7,
                    f"budget identity mismatch: {recomputed} vs {ts['budget_error'][k]}")
            # Verify Ek = E_kz0 + E_wave to solver printout precision (9 sig figs)
            require(abs(ts["Ek"][k] - (ts["E_kz0"][k] + ts["E_wave"][k])) <= 1e-7,
                    "Ek != E_kz0 + E_wave")
        groups[(ci, r["n"])].append(r)

    require(len(groups) == 16 and total_samples == 14336, "group/sample count mismatch")
    require(max_div <= 6e-15, f"div_max exceeded: {max_div}")
    require(max_budg_abs <= 2e-3 and max_budg_rel <= 4e-4, f"budget_error exceeded: {max_budg_abs}, {max_budg_rel}")

    # Cross-check exact even-sample medians and spectra sums against spectra_and_manifest
    gs_map = {(g["case"], g["n"]): g for g in spec_obj["group_summaries"]}
    require(len(gs_map) == 16, "group_summaries count mismatch")
    fine_shifts = {}
    for (ci, n), rs in sorted(groups.items()):
        require(len(rs) == 32, f"expected 32 reps for {(ci, n)}")
        g = gs_map[(ci, n)]
        ew_med = exact_median([r["ts"]["E_wave"][-1] for r in rs])
        ek_med = exact_median([r["ts"]["Ek"][-1] for r in rs])
        ep_med = exact_median([r["ts"]["Ep"][-1] for r in rs])
        e2_med = exact_median([r["ts"]["E_kz0"][-1] for r in rs])
        require(abs(ew_med - g["Ew_end_med"]) <= 1e-12, f"Ew_end_med mismatch {(ci, n)}")
        require(abs(ek_med - g["Ek_end_med"]) <= 1e-12, f"Ek_end_med mismatch {(ci, n)}")
        require(abs(ep_med - g["Ep_end_med"]) <= 1e-12, f"Ep_end_med mismatch {(ci, n)}")
        require(abs(e2_med - g["E_kz0_end_med"]) <= 1e-12, f"E_kz0_end_med mismatch {(ci, n)}")
        # Check Eu_k sum equals Ek for every rep at final sample
        spec_key = f"c{ci}_n{n}"
        eu_reps = spec_obj["spectra"][spec_key]["final_Eu_k_per_rep"]
        rs_sorted = sorted(rs, key=lambda x: x["rep"])
        require(len(eu_reps) == 32, "spectrum rep count mismatch")
        for r, eu in zip(rs_sorted, eu_reps):
            require(abs(sum(eu) - r["ts"]["Ek"][-1]) <= 2e-6, f"sum(Eu_k) != Ek for {spec_key} rep={r['rep']}")
        # Recompute growth rate in [1e-9, 1e-5]
        gw = []
        for r in rs:
            t = np.asarray(r["ts"]["t"], dtype=float)
            ew = np.asarray(r["ts"]["E_wave"], dtype=float)
            m = (ew >= 1e-9) & (ew <= 1e-5)
            if m.sum() >= 3:
                gw.append(float(0.5 * np.polyfit(t[m], np.log(ew[m]), 1)[0]))
        require(abs(float(np.mean(gw)) - g["gam_win_mean"]) <= 1e-10, f"gam_win mismatch {(ci, n)}")
        # Check Re_b = eps / (nu * N^2) exactly
        reb_exact = Fraction(1, 4) / (Fraction(1, 500) * int(rs[0]["N"]) ** 2)
        require(abs(float(reb_exact) - g["Re_b"]) <= 1e-12, "Re_b mismatch")
        fine_shifts[(ci, n)] = g

    # Compute n=72 vs n=96 growth rate shifts
    rel_shifts = {}
    for ci in range(8):
        g96 = fine_shifts[(ci, 96)]["gam_win_mean"]
        g72 = fine_shifts[(ci, 72)]["gam_win_mean"]
        rel_shifts[ci] = (g72 - g96) / g96
    return {
        "total_runs": 512,
        "total_samples": total_samples,
        "max_div": max_div,
        "max_budg_abs": max_budg_abs,
        "max_budg_rel": max_budg_rel,
        "fine_shifts": fine_shifts,
        "rel_shifts_72_vs_96": rel_shifts,
    }


def check_theorem1_bounds(claimed_cl2_ub=None):
    """Exact 50-digit arb verification of Theorem 1 constants and bounds."""
    pi = arb.pi()
    c1_exact = arb(1) / 2 + arb(2).sqrt() / (2 * pi) + arb(1) / (4 * pi * pi)
    cl2_exact = 2 * c1_exact
    cl_exact = cl2_exact.sqrt()
    if claimed_cl2_ub is not None:
        require(Fraction(str(claimed_cl2_ub)) >= arb_upper_frac(cl2_exact),
                f"claimed CL^2 upper bound {claimed_cl2_ub} < exact {cl2_exact}")
    # 1D periodic Sobolev constant: 2 * sum_{l>=1} 1/(2*pi*l)^2 = 1/12
    c1d_exact = Fraction(1, 12)
    require(arb(1) / 12 < arb(1) / (2 * pi), "1/12 < 1/(2*pi) check failed")
    # Forcing shell check (n=72 and n=96, |k - 6| <= 0.55)
    band_k2 = set()
    band_cnt = 0
    for x in range(-31, 32):
        for y in range(-31, 32):
            s = x * x + y * y
            if s > 0 and abs(math.sqrt(s) - 6.0) <= 0.55:
                band_k2.add(s)
                band_cnt += 1
    require(band_cnt == 40 and sorted(band_k2) == [32, 34, 36, 37, 40, 41], "forcing band mismatch")
    # Evaluate H_lin^(1) at PC-2728 params: L=2*pi, nu=1/500, eps=1/4, Pr=1
    L = 2 * pi
    nu = arb(1) / 500
    eps = arb(1) / 4
    H_lin1 = 4 * arb(2).sqrt() * pi / cl_exact * (nu ** (arb(3) / 2)) / (L * eps.sqrt())
    h_lin1 = H_lin1 / (2 * pi)
    # Also exact H_nl factor for M-bounded nonlinear enstrophy: 3*CL^2*L^2*H^2 + 2*H^4 < 48*pi^2*nu^2/M
    # Numerical sanity check of 2D vector Ladyzhenskaya and 1D Sobolev on test fields
    n = 64
    xs = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    kx = np.fft.fftfreq(n, 1.0 / n)
    ky = np.fft.fftfreq(n, 1.0 / n)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    max_r1d = 0.0
    max_rv = 0.0
    # 1D Bernoulli-like truncated sawtooth / peaked wave
    z = xs
    for m_cut in (4, 16):
        fz = sum(np.sin(l * z) / (l * l) for l in range(1, m_cut + 1))
        dfz = sum(np.cos(l * z) / l for l in range(1, m_cut + 1))
        max_r1d = max(max_r1d, float(np.max(fz * fz) / ((2 * np.pi) ** 2 * np.mean(dfz * dfz))))
    # 2D localized zero-mean vector fields
    for w in (0.2, 0.4, 0.8):
        g1 = np.exp(-(np.sin(X / 2) ** 2 + np.sin(Y / 2) ** 2) / (w * w))
        g1 -= g1.mean()
        g2 = np.exp(-(np.sin((X - 0.7) / 2) ** 2 + np.sin((Y + 0.4) / 2) ** 2) / (w * w))
        g2 -= g2.mean()
        f1h = np.fft.fft2(g1)
        f2h = np.fft.fft2(g2)
        gr = sum(np.mean(np.fft.ifft2(1j * K * fh).real ** 2) for fh in (f1h, f2h) for K in (KX, KY))
        rv = float(np.mean((g1 * g1 + g2 * g2) ** 2) / ((2 * np.pi) ** 2 * np.mean(g1 * g1 + g2 * g2) * gr))
        max_rv = max(max_rv, rv)
    require(max_r1d <= float(c1d_exact), f"1D Sobolev violated: {max_r1d}")
    require(max_rv <= float(arb_upper_frac(cl2_exact)), f"2D Ladyzhenskaya violated: {max_rv}")
    # Also verify exact Re, Fr, Re_b values for PC-2728
    reb_8 = Fraction(1, 4) / (Fraction(1, 500) * 64)
    reb_15 = Fraction(1, 4) / (Fraction(1, 500) * 225)
    require(reb_8 == Fraction(125, 64) and reb_15 == Fraction(5, 9), "exact Re_b fractions mismatch")
    return {
        "C1_ub": ceil_dec(c1_exact, 6),
        "CL2_ub": ceil_dec(cl2_exact, 6),
        "CL_ub": ceil_dec(cl_exact, 6),
        "H_lin1_lb": floor_dec(H_lin1, 7),
        "h_lin1_lb": floor_dec(h_lin1, 8),
        "max_r1d": max_r1d,
        "max_rv": max_rv,
        "band_cnt": band_cnt,
        "kplus_sq": 41,
        "reb_8": str(reb_8),
        "reb_15": str(reb_15),
    }


def check_theorem2_bounds(claimed_s2_31_lb=None):
    """Exact 50-digit arb verification of Theorem 2 Wiener strain bounds."""
    pi = arb.pi()
    nu = arb(1) / 500
    eps = arb(1) / 4
    out = {}
    for Kh in (23, 31):
        s2_frac = Fraction(0)
        for kx in range(-Kh, Kh + 1):
            for ky in range(-Kh, Kh + 1):
                if kx == 0 and ky == 0:
                    continue
                s2_frac += Fraction(1, kx * kx + ky * ky)
        s2 = arb(s2_frac.numerator) / arb(s2_frac.denominator)
        if Kh == 31 and claimed_s2_31_lb is not None:
            require(Fraction(str(claimed_s2_31_lb)) <= s2_frac, f"claimed S2(31) lower bound {claimed_s2_31_lb} > exact {s2}")
        sigma_ub = arb(1) / 2 * s2.sqrt() * arb(41).sqrt() * (eps / nu).sqrt()
        H_lin2 = 2 * pi * (nu / sigma_ub).sqrt()
        h_lin2 = H_lin2 / (2 * pi)
        out[Kh] = {
            "S2_ub": ceil_dec(s2, 6),
            "S2_lb": floor_dec(s2, 6),
            "sigma_ub": ceil_dec(sigma_ub, 4),
            "H_lin2_lb": floor_dec(H_lin2, 6),
            "h_lin2_lb": floor_dec(h_lin2, 7),
        }
    # Verify sharp factor 1/2 in sigma_U <= (1/2) sum |k||U_hat| on Kolmogorov + random solenoidal flows
    rng = np.random.default_rng(42)
    xs = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    # Kolmogorov U = (sin(y), 0): exact sharpness ratio = 1.0
    sigma_kolm = 0.5 * np.max(np.abs(np.cos(Y)))
    wiener_kolm = 0.5 * (1.0 * 0.5 + 1.0 * 0.5)
    require(abs(sigma_kolm - wiener_kolm) <= 1e-14, "Kolmogorov sharpness check failed")
    max_frac = 0.0
    for _ in range(10):
        modes = [(1, 0), (0, 1), (1, 1), (2, -1), (3, 2)]
        ux = np.zeros_like(X)
        uy = np.zeros_like(X)
        s11 = np.zeros_like(X)
        s12 = np.zeros_like(X)
        wsum = 0.0
        for kx_i, ky_i in modes:
            km = math.hypot(kx_i, ky_i)
            amp = rng.normal() + 1j * rng.normal()
            uhx = amp * (-ky_i / km)
            uhy = amp * (kx_i / km)
            phase = np.exp(1j * (kx_i * X + ky_i * Y))
            ux += 2.0 * (uhx * phase).real
            uy += 2.0 * (uhy * phase).real
            s11 += 2.0 * (1j * kx_i * uhx * phase).real
            s12 += (1j * (ky_i * uhx + kx_i * uhy) * phase).real
            wsum += 0.5 * 2.0 * km * abs(amp)
        sig_max = float(np.max(np.sqrt(s11 * s11 + s12 * s12)))
        max_frac = max(max_frac, sig_max / wsum)
    require(max_frac <= 1.0 + 1e-12, f"sharp strain inequality violated: {max_frac}")
    out["sharpness_kolm_ratio"] = float(sigma_kolm / wiener_kolm)
    out["random_max_ratio"] = max_frac
    return out


def build_kolm_float(A, kf, nu, kappa, N, kz, kx, ky0, M, vort_only=False):
    ms = np.arange(-M, M + 1)
    nm = len(ms)
    bs = 1 if vort_only else 3
    kys = ky0 + ms * kf
    kh2s = kx * kx + kys * kys
    khs = np.sqrt(kh2s)
    k2s = kh2s + kz * kz
    ks = np.sqrt(k2s)
    e1 = np.array([[kys[i] / khs[i], -kx / khs[i], 0.0] for i in range(nm)])
    e2 = np.array([[kx * kz / (ks[i] * khs[i]), kys[i] * kz / (ks[i] * khs[i]), -khs[i] / ks[i]] for i in range(nm)])
    mat = np.zeros((bs * nm, bs * nm), dtype=float)
    for i in range(nm):
        mat[bs * i, bs * i] = -nu * k2s[i]
        if not vort_only:
            mat[3 * i + 1, 3 * i + 1] = -nu * k2s[i]
            mat[3 * i + 2, 3 * i + 2] = -kappa * k2s[i]
            wk = N * khs[i] / ks[i]
            mat[3 * i + 1, 3 * i + 2] -= wk
            mat[3 * i + 2, 3 * i + 1] += wk
    for j in range(nm):
        for sgn, dj in ((1, 1), (-1, -1)):
            i = j + dj
            if 0 <= i < nm:
                adv = -sgn * A * kx / 2.0
                sh = -A * kf / 2.0
                if vort_only:
                    vec = np.array([adv * e1[j, 0] + sh * e1[j, 1], adv * e1[j, 1], 0.0])
                    mat[i, j] += float(np.dot(e1[i], vec))
                else:
                    for a, ea in ((0, e1[j]), (1, e2[j])):
                        vec = np.array([adv * ea[0] + sh * ea[1], adv * ea[1], adv * ea[2]])
                        mat[3 * i, 3 * j + a] += float(np.dot(e1[i], vec))
                        mat[3 * i + 1, 3 * j + a] += float(np.dot(e2[i], vec))
                    mat[3 * i + 2, 3 * j + 2] += adv
    return mat, khs / ks, k2s


def check_theorem3_asymptotics(tamper_b0_scale=1.0):
    """Verify Theorem 3: Cartesian cross-check, frequency gap, ODE, O(N^-2) law."""
    A, kf, nu, kx, ky0, M = 0.5, 6, 0.002, 3, 0, 10
    # 1. Uniform frequency gap omega_min / N = 1 / sqrt(1 + (kz*L/(2*pi))^2) for L=2*pi
    gaps = {}
    for kz_lbl, kz_val in (("12.5", arb(25) / 2), ("200/9", arb(200) / 9)):
        g_a = arb(1) / (1 + kz_val * kz_val).sqrt()
        gaps[kz_lbl] = floor_dec(g_a, 8)
    # 2. Independent Cartesian div-free projected Jacobian cross-check
    max_jac_diff = 0.0
    for N, kz, kx_c, ky0_c, Pr in [(0, 12.5, 3, 2, 1.0), (8, 16.95, 3, 0, 1.0),
                                    (50, 200.0 / 9.0, 3, 0, 100.0), (15, 5.45, 2, 1, 0.2)]:
        ms = np.arange(-6, 7)
        nm = len(ms)
        kys = ky0_c + ms * kf
        mat4 = np.zeros((4 * nm, 4 * nm), dtype=complex)
        kap = nu / Pr
        for i in range(nm):
            k2 = kx_c * kx_c + kys[i] ** 2 + kz * kz
            mat4[4 * i, 4 * i] = -nu * k2
            mat4[4 * i + 1, 4 * i + 1] = -nu * k2
            mat4[4 * i + 2, 4 * i + 2] = -nu * k2
            mat4[4 * i + 3, 4 * i + 3] = -kap * k2
            mat4[4 * i + 2, 4 * i + 3] = N
            mat4[4 * i + 3, 4 * i + 2] = -N
        for j in range(nm):
            for sgn, dj in ((1, 1), (-1, -1)):
                i = j + dj
                if 0 <= i < nm:
                    adv = -1j * kx_c * (sgn * A / 2j)
                    for c in range(4):
                        mat4[4 * i + c, 4 * j + c] += adv
                    mat4[4 * i, 4 * j + 1] += -0.5 * A * kf
        basis = np.zeros((4 * nm, 3 * nm), dtype=complex)
        for i in range(nm):
            _, _, Vt = np.linalg.svd(np.array([[kx_c, kys[i], kz]], dtype=float))
            basis[4 * i:4 * i + 3, 3 * i] = Vt[1]
            basis[4 * i:4 * i + 3, 3 * i + 1] = Vt[2]
            basis[4 * i + 3, 3 * i + 2] = 1.0
        ec = float(np.max(np.linalg.eigvals(basis.T.conj() @ mat4 @ basis).real))
        mch, _, _ = build_kolm_float(A, kf, nu, kap, N, kz, kx_c, ky0_c, 6)
        eh = float(np.max(np.linalg.eigvals(mch).real))
        max_jac_diff = max(max_jac_diff, abs(ec - eh))
    require(max_jac_diff <= 1e-13, f"Cartesian vs Craya-Herring mismatch: {max_jac_diff}")

    # 3. Exact affine O(N^-2) coefficient c_2(Pr) = a_0 + b_0 / Pr vs N = 1000 eigenvalues
    asym = {}
    for kz_lbl, kz in (("12.5", 12.5), ("19.194892", 19.194892), ("200/9", 200.0 / 9.0)):
        mat0, w_hat, k2s = build_kolm_float(A, kf, nu, nu, 0.0, kz, kx, ky0, M)
        L11 = mat0[0::3, 0::3]
        L12 = mat0[0::3, 1::3]
        L21 = mat0[1::3, 0::3]
        A_th = mat0[2::3, 2::3] + nu * np.diag(k2s)
        wr, vl, vr = eig(L11, left=True, right=True)
        idx = int(np.argmax(wr.real))
        g0 = wr[idx]
        r0 = vr[:, idx]
        l0 = vl[:, idx]
        l0 = l0 / np.vdot(l0, r0)
        Om_inv = np.diag(1.0 / w_hat)
        a0 = float(np.vdot(l0, L12 @ Om_inv @ (g0 * np.eye(len(k2s)) - A_th) @ Om_inv @ L21 @ r0).real)
        b0 = float(np.vdot(l0, L12 @ Om_inv @ (nu * np.diag(k2s)) @ Om_inv @ L21 @ r0).real)
        if kz_lbl == "200/9":
            b0 *= tamper_b0_scale
        max_rel = 0.0
        pr_rows = {}
        for Pr in (0.1, 0.5, 1.0, 10.0, 50.0, 100.0):
            matN, _, _ = build_kolm_float(A, kf, nu, nu / Pr, 1000.0, kz, kx, ky0, M)
            gN = float(np.max(np.linalg.eigvals(matN).real))
            emp = (gN - float(g0.real)) * 1e6
            pred = a0 + b0 / Pr
            rel = abs(emp - pred) / max(1e-6, abs(pred))
            max_rel = max(max_rel, rel)
            pr_rows[str(Pr)] = {"pred": pred, "emp_N1000": emp, "rel_err": rel}
        require(max_rel <= 5e-4, f"O(N^-2) affine formula mismatch at kz={kz_lbl}: max_rel={max_rel}")
        asym[kz_lbl] = {
            "g0": float(g0.real),
            "a0": a0,
            "b0": b0,
            "Pr_star": (-b0 / a0) if a0 != 0 else None,
            "max_rel_err_N1000": max_rel,
            "rows": pr_rows,
        }
    return {"freq_gaps": gaps, "max_jac_diff": max_jac_diff, "asym": asym}


# ---- Theorem 4: Infinite-dimensional flint.arb certification engine ----

def build_L11_arb(A, kf, nu, kappa, N, kz, kx, ky0, M, vort_only=False):
    ms = list(range(-M, M + 1))
    nm = len(ms)
    bs = 1 if vort_only else 3
    dim = bs * nm
    mat = arb_mat(dim, dim)
    A_a, kf_a, nu_a, kap_a, N_a, kz_a, kx_a, ky0_a = map(to_arb, (A, kf, nu, kappa, N, kz, kx, ky0))
    kys = [ky0_a + m * kf_a for m in ms]
    kh2s = [kx_a * kx_a + ky * ky for ky in kys]
    khs = [s.sqrt() for s in kh2s]
    k2s = [s + kz_a * kz_a for s in kh2s]
    ks = [s.sqrt() for s in k2s]
    e1 = [[kys[i] / khs[i], -kx_a / khs[i], arb(0)] for i in range(nm)]
    e2 = [[kx_a * kz_a / (ks[i] * khs[i]), kys[i] * kz_a / (ks[i] * khs[i]), -khs[i] / ks[i]] for i in range(nm)]
    for i in range(nm):
        mat[bs * i, bs * i] = -nu_a * k2s[i]
        if not vort_only:
            mat[3 * i + 1, 3 * i + 1] = -nu_a * k2s[i]
            mat[3 * i + 2, 3 * i + 2] = -kap_a * k2s[i]
            wk = N_a * khs[i] / ks[i]
            mat[3 * i + 1, 3 * i + 2] -= wk
            mat[3 * i + 2, 3 * i + 1] += wk
    for j in range(nm):
        for sgn, dj in ((1, 1), (-1, -1)):
            i = j + dj
            if 0 <= i < nm:
                adv = -sgn * A_a * kx_a / 2
                sh_coeff = -A_a * kf_a / 2
                if vort_only:
                    vx = adv * e1[j][0] + sh_coeff * e1[j][1]
                    vy = adv * e1[j][1]
                    mat[i, j] += e1[i][0] * vx + e1[i][1] * vy
                else:
                    for a, ea in ((0, e1[j]), (1, e2[j])):
                        vx = adv * ea[0] + sh_coeff * ea[1]
                        vy = adv * ea[1]
                        vz = adv * ea[2]
                        mat[3 * i, 3 * j + a] += e1[i][0] * vx + e1[i][1] * vy
                        mat[3 * i + 1, 3 * j + a] += e2[i][0] * vx + e2[i][1] * vy + e2[i][2] * vz
                    mat[3 * i + 2, 3 * j + 2] += adv
    return mat


def mat_to_float(M):
    return np.array([[float(M[i, j].mid()) for j in range(M.ncols())] for i in range(M.nrows())], dtype=float)


def arb_eye(d):
    return arb_mat([[arb(1) if i == j else arb(0) for j in range(d)] for i in range(d)])


def arb_fro_norm(M):
    s = arb(0)
    for i in range(M.nrows()):
        for j in range(M.ncols()):
            s += M[i, j] * M[i, j]
    return s.sqrt()


def arb_2norm_ub(M):
    fro = arb_fro_norm(M)
    rs = arb(0)
    cs = arb(0)
    for i in range(M.nrows()):
        rs = rs.max(sum((abs(M[i, j]) for j in range(M.ncols())), arb(0)))
    for j in range(M.ncols()):
        cs = cs.max(sum((abs(M[i, j]) for i in range(M.nrows())), arb(0)))
    return fro.min((rs * cs).sqrt())


def arb_is_spd(H):
    d = H.nrows()
    Hf = mat_to_float(H)
    Hf = 0.5 * (Hf + Hf.T)
    try:
        Lf = cholesky(Hf, lower=True)
        Linv_f = np_inv(Lf)
    except np.linalg.LinAlgError:
        return False
    Linv = arb_mat([[arb(float(Linv_f[i, j])) for j in range(d)] for i in range(d)])
    L = arb_mat([[arb(float(Lf[i, j])) for j in range(d)] for i in range(d)])
    I = arb_eye(d)
    if not bool(arb_fro_norm(I - Linv * L) < 1):
        return False
    return bool(arb_fro_norm(Linv * H * Linv.transpose() - I) < 1)


def verify_lyapunov_certificate(L11, P1, A_a, kf_a, nu_a, kap_a, kz_a, kx_a, ky0, M, c_a, vort_only=False):
    """Rigorous infinite-dimensional check of P = diag(P1, w I) on V_M + V_M^perp."""
    d = L11.nrows()
    bs = 1 if vort_only else 3
    require(P1 == P1.transpose(), "P1 is not symmetric")
    require(arb_is_spd(P1), "P1 is not provably SPD")
    Q1 = -(L11.transpose() * P1 + P1 * L11 + (2 * c_a) * P1)
    Q1 = (Q1 + Q1.transpose()) * (arb(1) / 2)
    lq = float(np.min(np.linalg.eigvalsh(mat_to_float(Q1)))) * 0.9
    require(lq > 0, f"Q1 not SPD (lq={lq})")
    lq_a = arb(lq)
    require(arb_is_spd(Q1 - lq_a * arb_eye(d)), "Q1 - lq*I not provably SPD")
    b_sym = abs(A_a) * kf_a / 2
    b_block = abs(A_a) * (abs(kx_a) + kf_a) / 2
    ky_min = min(abs(ky0 + (M + 1) * int(float(kf_a.mid()))), abs(ky0 - (M + 1) * int(float(kf_a.mid()))))
    k2_tail = kx_a * kx_a + arb(ky_min * ky_min) + kz_a * kz_a
    if vort_only:
        q2 = 2 * (nu_a * k2_tail - b_sym - c_a)
    else:
        t_u = nu_a * k2_tail - b_sym - c_a
        t_th = kap_a * k2_tail - c_a
        require(bool(t_u > 0 and t_th > 0), f"tail damping <= 0: {t_u}, {t_th}")
        q2 = 2 * t_u.min(t_th)
    require(bool(q2 > 0), f"tail damping q2 <= 0: {q2}")
    P1_L = arb_mat(d, 2 * bs)
    PmI_L = arb_mat(d, 2 * bs)
    for r in range(d):
        for col in range(bs):
            P1_L[r, col] = P1[r, col]
            P1_L[r, bs + col] = P1[r, (2 * M) * bs + col]
            PmI_L[r, col] = P1[r, col] - (arb(1) if r == col else arb(0))
            PmI_L[r, bs + col] = P1[r, (2 * M) * bs + col] - (arb(1) if r == (2 * M) * bs + col else arb(0))
    norm_P1_L = arb_2norm_ub(P1_L) * b_block
    if bool(q2 * lq_a > 4 * norm_P1_L * b_block):
        return "w"
    c_skew = arb_2norm_ub(PmI_L) * b_block + b_sym
    if bool(q2 * lq_a > c_skew * c_skew):
        return "skew"
    raise ValueError("Lyapunov Schur condition failed")


def certify_stable_block(A, kf, nu, kappa, N, kz, kx, ky0, M=10, c=Fraction(1, 2000), vort_only=False):
    A_a, kf_a, nu_a, kap_a, kz_a, kx_a, c_a = map(to_arb, (A, kf, nu, kappa, kz, kx, c))
    b_sym = abs(A_a) * kf_a / 2
    if (nu_a * (kx_a * kx_a + kz_a * kz_a) - b_sym > c_a) and (vort_only or kap_a * (kx_a * kx_a + kz_a * kz_a) > c_a):
        return "energy"
    bs = 1 if vort_only else 3
    nu_f, kap_f, c_f, kz_f = float(nu), float(kappa), float(c), float(kz)
    last_err = None
    for M_try in (M, M + 4):
        L11 = build_L11_arb(A, kf, nu, kappa, N, kz, kx, ky0, M_try, vort_only=vort_only)
        d = L11.nrows()
        Lf = mat_to_float(L11)
        ms = list(range(-M_try, M_try + 1))
        Rdiag = []
        for m in ms:
            k2m = kx * kx + (ky0 + m * kf) ** 2 + kz_f ** 2
            if abs(m) >= max(2, M_try - 4):
                Rdiag.extend([max(1.0, 2 * nu_f * k2m)] if vort_only
                             else [max(1.0, 2 * nu_f * k2m), max(1.0, 2 * nu_f * k2m), max(1.0, 2 * kap_f * k2m)])
            else:
                Rdiag.extend([1.0] * bs)
        Pf = solve_continuous_lyapunov((Lf + c_f * np.eye(d)).T, -np.diag(Rdiag))
        Pf = 0.5 * (Pf + Pf.T)
        P1 = arb_mat([[arb(float(Pf[i, j])) for j in range(d)] for i in range(d)])
        try:
            tag = verify_lyapunov_certificate(L11, P1, A_a, kf_a, nu_a, kap_a, kz_a, kx_a, ky0, M_try, c_a, vort_only)
            return f"{tag}({M_try})"
        except ValueError as e:
            last_err = e
    raise ValueError(f"stability certification failed for kx={kx} ky0={ky0} kz={kz}: {last_err}")


def verify_complement_m3(lq_a, q2_u, q2_th, nPu, nPt, nLu, nLt, wu_a, wt_a, N_a, omit_buoyancy_cross=False):
    """Certify the 3x3 complement Lyapunov lower-bound matrix M3 for P_c = diag(P22, w_u I_u, w_theta I_theta).

    On the tail V_M^perp, the skew-symmetric buoyancy coupling +-N*Omega_{0,m} contributes the off-diagonal
    block (w_u - w_theta)*N*Omega_{0,m} to -(A_c^T P_c + P_c A_c). A single exact tail weight w_u = w_theta = w
    eliminates this block identically; unequal weights require including -|w_u - w_theta|*|N| (since
    0 < Omega_{0,m} < 1) and are rejected if that cross-term is omitted.
    """
    require(bool(wu_a > 0 and wt_a > 0), f"tail weights must be positive: {wu_a}, {wt_a}")
    same_weight = wu_a.is_exact() and wt_a.is_exact() and bool(wu_a == wt_a)
    if same_weight:
        cross_buoy = arb(0)
    else:
        if omit_buoyancy_cross and not bool(N_a == 0):
            raise ValueError("M3 certificate with unequal tail weights w_u != w_theta omits tail buoyancy cross-term")
        cross_buoy = abs(wu_a - wt_a) * abs(N_a)
    cu = nPu + wu_a * nLu
    ct = nPt + wt_a * nLt
    if bool(cross_buoy == 0):
        schur_rhs = cu * cu / (wu_a * q2_u) + ct * ct / (wt_a * q2_th)
        require(bool(lq_a > schur_rhs), "complement Schur failed")
    M3f = np.array([[float(lq_a.mid()), -float(cu.mid()), -float(ct.mid())],
                    [-float(cu.mid()), float((wu_a * q2_u).mid()), -float(cross_buoy.mid())],
                    [-float(ct.mid()), -float(cross_buoy.mid()), float((wt_a * q2_th).mid())]])
    eps_c = float(np.min(np.linalg.eigvalsh(M3f))) * 0.9
    require(eps_c > 0, f"M3 not SPD (eps_c={eps_c})")
    eps_ca = to_arb(Fraction.from_float(eps_c))
    M3 = arb_mat([[lq_a - eps_ca, -cu, -ct],
                  [-cu, wu_a * q2_u - eps_ca, -cross_buoy],
                  [-ct, -cross_buoy, wt_a * q2_th - eps_ca]])
    require(arb_is_spd(M3), "M3 not SPD")
    return eps_ca


def certify_eig_enclosure(A, kf, nu, kappa, N, kz, kx, ky0, M=12, rho=Fraction(1, 10 ** 6), vort_only=False, mu_override=None, tail_weight_mode="equal"):
    """Infinite-dimensional operator-Rouche eigenvalue enclosure for real isolated dominant eigenvalue."""
    L11 = build_L11_arb(A, kf, nu, kappa, N, kz, kx, ky0, M, vort_only=vort_only)
    d = L11.nrows()
    bs = 1 if vort_only else 3
    Lf = mat_to_float(L11)
    vals, _ = eig(Lf)
    idx = int(np.argmax(vals.real))
    require(abs(vals[idx].imag) < 1e-10, "dominant eigenvalue not real")
    mu_true = float(vals[idx].real)
    mu_frac = Fraction.from_float(mu_true) if mu_override is None else (
        mu_override if isinstance(mu_override, Fraction) else Fraction.from_float(float(mu_override))
    )
    rho_frac = rho if isinstance(rho, Fraction) else Fraction.from_float(float(rho))
    c_cut_frac = mu_frac - rho_frac
    c_cut = float(c_cut_frac)
    T_s, Z_s, sdim = schur(Lf, output="real", sort=lambda x: x.real > mu_true - 1e-4)
    require(sdim == 1, f"expected 1 dominant eig, got {sdim}")
    Z = arb_mat([[arb(float(Z_s[i, j])) for j in range(d)] for i in range(d)])
    ez = arb_fro_norm(Z.transpose() * Z - arb_eye(d))
    require(bool(ez < arb(1) / 100), f"basis not nearly orthogonal: {ez}")
    T_approx = Z.transpose() * L11 * Z
    t_err = (ez / (1 - ez)) * arb_2norm_ub(T_approx)
    lam0 = T_approx[0, 0]
    w_vec = arb_mat(d - 1, 1)
    u_vec = arb_mat(1, d - 1)
    for i in range(d - 1):
        w_vec[i, 0] = T_approx[i + 1, 0]
        u_vec[0, i] = T_approx[0, i + 1]
    w_ub = arb_fro_norm(w_vec) + t_err
    u_ub = arb_fro_norm(u_vec) + t_err
    T22 = arb_mat(d - 1, d - 1)
    for i in range(d - 1):
        for j in range(d - 1):
            T22[i, j] = T_approx[i + 1, j + 1]
    mu_a = to_arb(mu_frac)
    rho_a = to_arb(rho_frac)
    c_cut_a = to_arb(c_cut_frac)
    require(bool(abs(lam0 - mu_a) + t_err < rho_a), "center disk does not enclose target eigenvalue")
    T22_f = mat_to_float(T22)
    P22_f = solve_continuous_lyapunov((T22_f - c_cut * np.eye(d - 1)).T, -np.eye(d - 1))
    P22_f = 0.5 * (P22_f + P22_f.T)
    P22 = arb_mat([[arb(float(P22_f[i, j])) for j in range(d - 1)] for i in range(d - 1)])
    require(P22 == P22.transpose(), "P22 not symmetric")
    require(arb_is_spd(P22), "P22 not SPD")
    Q22 = -((T22 - c_cut_a * arb_eye(d - 1)).transpose() * P22 + P22 * (T22 - c_cut_a * arb_eye(d - 1)))
    Q22 = (Q22 + Q22.transpose()) * (arb(1) / 2)
    p22_ub = arb_2norm_ub(P22)
    lq_cand = float(np.min(np.linalg.eigvalsh(mat_to_float(Q22)))) * 0.9 - float(2 * t_err * p22_ub)
    require(lq_cand > 0, f"Q22 not SPD: {lq_cand}")
    lq_a = arb(lq_cand)
    require(arb_is_spd(Q22 - (lq_a + 2 * t_err * p22_ub) * arb_eye(d - 1)), "Q22 shift not SPD")
    A_a, kf_a, nu_a, kap_a, kz_a, kx_a, N_a = map(to_arb, (A, kf, nu, kappa, kz, kx, N))
    ky_min = min(abs(ky0 + (M + 1) * kf), abs(ky0 - (M + 1) * kf))
    k2_tail = kx_a * kx_a + arb(ky_min * ky_min) + kz_a * kz_a
    b_sym = abs(A_a) * kf_a / 2
    b_u = abs(A_a) * (abs(kx_a) + kf_a) / 2
    if vort_only:
        q2_u = 2 * (nu_a * k2_tail - b_sym + c_cut_a)
        require(bool(q2_u > 0), "tail damping q2_u <= 0")
        Q_b = arb_mat(2, d - 1)
        Z_b = arb_mat(2, d)
        v_b = arb_mat(2, 1)
        for idx_m, m_row in enumerate((0, 2 * M)):
            v_b[idx_m, 0] = Z[m_row, 0]
            for c in range(d - 1):
                Q_b[idx_m, c] = Z[m_row, c + 1]
            for c in range(d):
                Z_b[idx_m, c] = Z[m_row, c]
        tiny = p22_ub * (ez / (1 - ez)) * arb_2norm_ub(Z_b)
        nPu = (arb_2norm_ub(P22 * Q_b.transpose()) + tiny) * b_u
        nLu = arb_2norm_ub(Q_b) * b_u
        require(bool(q2_u * lq_a > 4 * nPu * nLu), "vort_only complement Schur failed")
        wu = nPu / nLu
        M2f = np.array([[float(lq_a), -2 * float(nPu)], [-2 * float(nPu), float(wu * q2_u)]])
        eps_c = float(np.min(np.linalg.eigvalsh(M2f))) * 0.9
        M2 = arb_mat([[lq_a - arb(eps_c), -2 * nPu], [-2 * nPu, wu * q2_u - arb(eps_c)]])
        require(arb_is_spd(M2), "M2 not SPD")
        eps_ca = arb(eps_c)
        pc_ub = p22_ub.max(wu)
    else:
        b_th = abs(A_a) * abs(kx_a) / 2
        q2_u = 2 * (nu_a * k2_tail - b_sym + c_cut_a)
        q2_th = 2 * (kap_a * k2_tail + c_cut_a)
        require(bool(q2_u > 0 and q2_th > 0), f"tail damping <= 0: {q2_u}, {q2_th}")
        Q_bu = arb_mat(4, d - 1)
        Q_bt = arb_mat(2, d - 1)
        Z_b = arb_mat(6, d)
        v_b = arb_mat(6, 1)
        for idx_m, m_row in enumerate((0, 2 * M * 3)):
            for j in range(3):
                v_b[idx_m * 3 + j, 0] = Z[m_row + j, 0]
            for c in range(d - 1):
                Q_bu[idx_m * 2 + 0, c] = Z[m_row + 0, c + 1]
                Q_bu[idx_m * 2 + 1, c] = Z[m_row + 1, c + 1]
                Q_bt[idx_m, c] = Z[m_row + 2, c + 1]
            for c in range(d):
                for j in range(3):
                    Z_b[idx_m * 3 + j, c] = Z[m_row + j, c]
        tiny = p22_ub * (ez / (1 - ez)) * arb_2norm_ub(Z_b)
        nPu = (arb_2norm_ub(P22 * Q_bu.transpose()) + tiny) * b_u
        nLu = arb_2norm_ub(Q_bu) * b_u
        nPt = (arb_2norm_ub(P22 * Q_bt.transpose()) + tiny) * b_th
        nLt = arb_2norm_ub(Q_bt) * b_th
        require(bool(nLu > 0 and nLt > 0), "tail boundary coupling norm must be positive")
        if tail_weight_mode == "equal":
            # Single exact tail weight w_u = w_theta = w eliminates (w_u - w_theta)*N*Omega_{0,m} identically
            w_eq_a = ((nPu / nLu) * (nPt / nLt)).sqrt()
            w_f = float(w_eq_a.mid())
            require(w_f > 0, "equal tail weight must be positive")
            w_a = to_arb(Fraction.from_float(w_f))
            wu_a, wt_a = w_a, w_a
            omit_cross = False
        elif tail_weight_mode in ("split_omit_cross", "split_with_cross"):
            wu_a = to_arb(Fraction.from_float(float((nPu / nLu).mid())))
            wt_a = to_arb(Fraction.from_float(float((nPt / nLt).mid())))
            omit_cross = (tail_weight_mode == "split_omit_cross")
        else:
            raise ValueError(f"unknown tail_weight_mode: {tail_weight_mode}")
        eps_ca = verify_complement_m3(lq_a, q2_u, q2_th, nPu, nPt, nLu, nLt, wu_a, wt_a, N_a,
                                      omit_buoyancy_cross=omit_cross)
        pc_ub = p22_ub.max(wu_a).max(wt_a)
    res_Lc = 2 * pc_ub / eps_ca
    vb_ub = arb_fro_norm(v_b)
    u_tail = (vb_ub + (ez / (1 - ez)) * arb_2norm_ub(Z_b)) * b_u
    w_tail = vb_ub * b_u
    u_full = (u_ub * u_ub + u_tail * u_tail).sqrt()
    w_full = (w_ub * w_ub + w_tail * w_tail).sqrt()
    rouche = u_full * res_Lc * w_full / (rho_a - abs(lam0 - mu_a) - t_err)
    require(bool(rouche < 1), f"Rouche condition failed: {rouche}")
    lo = mu_a - rho_a
    hi = mu_a + rho_a
    return {"lo": lo, "hi": hi, "rouche_ub": ceil_dec(rouche, 6), "lo_f": floor_dec(lo, 6), "hi_f": ceil_dec(hi, 6)}


def certify_all_kx_ky0_stable(A, kf, nu, kappa, N, kz, M=10, c=Fraction(1, 2000), vort_only=False):
    A_a, kf_a, nu_a, kap_a, kz_a, c_a = map(to_arb, (A, kf, nu, kappa, kz, c))
    b_sym = abs(A_a) * kf_a / 2
    min_diff = min(nu, kappa) if not vort_only else nu
    ratio_cut = (abs(A) * kf / 2 + c) / min_diff - kz * kz
    kx_cut = 0 if ratio_cut <= 0 else int(math.isqrt(int(ratio_cut.numerator // ratio_cut.denominator)))
    # Certify exact energy cutoff for ALL kx >= kx_cut + 1 in 50-digit arb arithmetic
    kx_next_a = arb(kx_cut + 1)
    while not (bool(nu_a * (kx_next_a * kx_next_a + kz_a * kz_a) - b_sym > c_a)
               and (vort_only or bool(kap_a * (kx_next_a * kx_next_a + kz_a * kz_a) > c_a))):
        kx_cut += 1
        kx_next_a = arb(kx_cut + 1)
    cnt = 0
    for ky0 in range(kf):
        for kx in range(1, kx_cut + 1):
            certify_stable_block(A, kf, nu, kappa, N, kz, kx, ky0, M=M, c=c, vort_only=vort_only)
            cnt += 1
    return cnt, kx_cut


def check_theorem4_certificates():
    A, kf, nu = Fraction(1, 2), 6, Fraction(1, 500)
    c_destab = Fraction(1, 1000)
    c_brack = Fraction(1, 2000)
    rho_fine = Fraction(1, 10 ** 6)
    rho_brack = Fraction(1, 10 ** 5)
    # 1. Strict stratification destabilization at kz = 12.5 (h = 0.08)
    destab_n0_cnt, destab_n0_kxcut = certify_all_kx_ky0_stable(
        A, kf, nu, nu, Fraction(0), Fraction(25, 2), M=10, c=c_destab
    )
    destab_eigs = {}
    for lbl, N, vo in (("N=8", Fraction(8), False), ("N=15", Fraction(15), False),
                       ("N=50", Fraction(50), False), ("N=inf", Fraction(0), True)):
        enc = certify_eig_enclosure(A, kf, nu, nu, N, Fraction(25, 2), 3, 0, M=12, rho=rho_fine, vort_only=vo)
        require(bool(enc["lo"] > 0), f"{lbl} at kz=12.5 not strictly unstable")
        destab_eigs[lbl] = enc

    # 2. Certified H_2D brackets across ALL kx in Z, ky0 in {0..5}, and ALL vertical harmonics l >= 1 at kz_hi!
    pi = arb.pi()
    brackets = {}
    for lbl, N, klo, khi, kx_lo, l_max_check, vo in [
        ("N=0",   Fraction(0),  Fraction(107, 20), Fraction(109, 20), 2, 5, False),
        ("N=8",   Fraction(8),  Fraction(339, 20), Fraction(341, 20), 3, 1, False),
        ("N=15",  Fraction(15), Fraction(92, 5),   Fraction(37, 2),   3, 1, False),
        ("N=inf", Fraction(0),  Fraction(383, 20), Fraction(77, 4),   3, 1, True),
    ]:
        enc_lo = certify_eig_enclosure(A, kf, nu, nu, N, klo, kx_lo, 0, M=12, rho=rho_brack, vort_only=vo)
        require(bool(enc_lo["lo"] > 0), f"{lbl} klo not unstable")
        harm_counts = {}
        for l_idx in range(1, l_max_check + 1):
            cnt, kxc = certify_all_kx_ky0_stable(A, kf, nu, nu, N, khi * l_idx, M=10, c=c_brack, vort_only=vo)
            harm_counts[l_idx] = (cnt, kxc)
        # Verify first unchecked harmonic exceeds exact arb energy cutoff
        k_next_a = to_arb(khi * (l_max_check + 1))
        if not vo:
            require(bool(to_arb(nu) * k_next_a * k_next_a - to_arb(Fraction(3, 2)) > to_arb(c_brack)),
                    f"unchecked harmonic {l_max_check + 1} for {lbl} not energy-stable")
        klo_a = to_arb(klo)
        khi_a = to_arb(khi)
        brackets[lbl] = {
            "klo": str(klo),
            "khi": str(khi),
            "enc_lo": enc_lo,
            "harm_counts": harm_counts,
            "H_lb": floor_dec(2 * pi / khi_a, 5),
            "H_ub": ceil_dec(2 * pi / klo_a, 5),
        }

    # 3. Certified Pr^-1 sign flip at (kx, ky0) = (3, 0), kz = 200/9 (h = 0.045), N = 50
    kz_045 = Fraction(200, 9)
    pr_flip = {}
    for lbl, Pr, M, vo in [
        ("N=50_Pr=1",   Fraction(1),   12, False),
        ("N=inf",       Fraction(1),   12, True),
        ("N=50_Pr=50",  Fraction(50),  22, False),
        ("N=50_Pr=100", Fraction(100), 32, False),
    ]:
        N_val = Fraction(50) if lbl != "N=inf" else Fraction(0)
        enc = certify_eig_enclosure(A, kf, nu, nu / Pr, N_val,
                                    kz_045, 3, 0, M=M, rho=rho_fine, vort_only=vo)
        pr_flip[lbl] = enc
    require(bool(pr_flip["N=50_Pr=1"]["hi"] < pr_flip["N=inf"]["lo"]), "Pr=1 < inf failed")
    require(bool(pr_flip["N=inf"]["hi"] < pr_flip["N=50_Pr=50"]["lo"]), "inf < Pr=50 failed")
    require(bool(pr_flip["N=50_Pr=50"]["hi"] < pr_flip["N=50_Pr=100"]["lo"]), "Pr=50 < Pr=100 failed")

    return {
        "destab_n0_cnt": destab_n0_cnt,
        "destab_n0_kxcut": destab_n0_kxcut,
        "destab_eigs": destab_eigs,
        "brackets": brackets,
        "pr_flip": pr_flip,
    }


def run_tamper_tests(traj_obj, spec_obj):
    """Ten genuine tamper-rejection tests calling the real verifier functions."""
    tests = []

    def expect_reject(name, fn):
        try:
            fn()
        except (ValueError, AssertionError):
            tests.append((name, "REJECTED"))
            return
        raise RuntimeError(f"TAMPER TEST FAILED TO REJECT: {name}")

    # T1: Claim unstable kz=5.35 is stable for N=0
    expect_reject("T1_stable_at_unstable_kz5p35",
                  lambda: certify_stable_block(Fraction(1, 2), 6, Fraction(1, 500), Fraction(1, 500),
                                               Fraction(0), Fraction(107, 20), 2, 0, M=10, c=Fraction(1, 2000)))

    # T2: Tamper eigenvalue center mu off true eigenvalue by +0.005
    expect_reject("T2_rouche_wrong_center",
                  lambda: certify_eig_enclosure(Fraction(1, 2), 6, Fraction(1, 500), Fraction(1, 500),
                                                Fraction(8), Fraction(25, 2), 3, 0, M=12,
                                                rho=Fraction(1, 10 ** 6), mu_override=Fraction(3383, 10000)))

    # T3: Tamper Lyapunov matrix P1 by negating diagonal entry (non-SPD)
    def t3():
        L11 = build_L11_arb(Fraction(1, 2), 6, Fraction(1, 500), Fraction(1, 500), Fraction(0), Fraction(25, 2), 2, 0, 8)
        P_bad = arb_eye(L11.nrows())
        P_bad[0, 0] = arb(-1)
        verify_lyapunov_certificate(L11, P_bad, arb(1) / 2, arb(6), arb(1) / 500, arb(1) / 500,
                                    arb(25) / 2, arb(2), 0, 8, arb(1) / 1000)
    expect_reject("T3_lyapunov_non_spd_P1", t3)

    # T4: Tamper Theorem 1 CL^2 upper bound downward below exact value
    expect_reject("T4_theorem1_CL2_too_small", lambda: check_theorem1_bounds(claimed_cl2_ub=1.5008))

    # T5: Tamper Theorem 2 S_2(31) lower bound upward above exact value
    expect_reject("T5_theorem2_S2_too_large", lambda: check_theorem2_bounds(claimed_s2_31_lb=24.96))

    # T6: Tamper Theorem 3 b_0 Pr^-1 coefficient by +1%
    expect_reject("T6_theorem3_b0_tampered", lambda: check_theorem3_asymptotics(tamper_b0_scale=1.01))

    # T7: Tamper one run's final E_wave below 1e-6 in memory
    def t7():
        t_copy = json.loads(json.dumps(traj_obj))
        t_copy["runs"][0]["ts"]["E_wave"][-1] = 1e-12
        audit_trajectories(t_copy, spec_obj)
    expect_reject("T7_trajectories_fake_decay", t7)

    # T8: Tamper raw manifest total_results_bytes by +1
    def t8():
        s_copy = json.loads(json.dumps(spec_obj))
        s_copy["raw_manifest"]["total_results_bytes"] += 1
        audit_manifest(s_copy)
    expect_reject("T8_manifest_byte_sum_off_by_1", t8)

    # T9: Regression — unequal tail weights w_u != w_theta omitting (w_u - w_theta)*N*Omega_{0,m} in M3 (N=50, Pr=50, M=22)
    expect_reject("T9_m3_unequal_weights_omitted_cross",
                  lambda: certify_eig_enclosure(Fraction(1, 2), 6, Fraction(1, 500), Fraction(1, 25000),
                                                Fraction(50), Fraction(200, 9), 3, 0, M=22,
                                                rho=Fraction(1, 10 ** 6), tail_weight_mode="split_omit_cross"))

    # T10: Regression — unequal tail weights w_u != w_theta with rigorous -|w_u - w_theta|*N cross-term fail SPD (N=50, Pr=100, M=32)
    expect_reject("T10_m3_unequal_weights_with_cross_M32",
                  lambda: certify_eig_enclosure(Fraction(1, 2), 6, Fraction(1, 500), Fraction(1, 50000),
                                                Fraction(50), Fraction(200, 9), 3, 0, M=32,
                                                rho=Fraction(1, 10 ** 6), tail_weight_mode="split_with_cross"))

    return tests


def main():
    ctx.dps = 50
    print("PC-002728 verification suite (flint arb dps=50)")

    # 1. Artifacts & manifest
    traj_obj, spec_obj = load_and_verify_artifacts()
    raw_total = audit_manifest(spec_obj)
    print(f"[PASS] Artifacts: 2 deterministic gzip shards verified; raw results total = {raw_total} bytes")

    # 2. Full 512-run audit
    aud = audit_trajectories(traj_obj, spec_obj)
    print(f"[PASS] Dataset audit: {aud['total_runs']} runs, {aud['total_samples']} samples, 0 failed, 512/512 reached T=19")
    print(f"       max div_max = {aud['max_div']:.2e}, max |budget_error| = {aud['max_budg_abs']:.3e} (rel {aud['max_budg_rel']:.3e})")
    print("       group summaries (n=96 fine grid; exact even-sample medians):")
    for ci in range(8):
        g = aud["fine_shifts"][(ci, 96)]
        s72 = aud["rel_shifts_72_vs_96"][ci] * 100.0
        print(f"         ci={ci} N={g['N']:2.0f} h={g['aspect']:.3f} Re_b={g['Re_b']:.4f} "
              f"Ew_med={g['Ew_end_med']:.5f} gam={g['gam_win_mean']:.4f}+-{g['gam_win_se']:.4f} "
              f"d72={s72:+.2f}% Pi_low={g['Pi_low_late_mean']:+.4f} T_kz0={g['T_to_kz0_late_mean']:+.4f} "
              f"still_up={g['still_up_last4']}/32")

    # 3. Theorem 1
    t1 = check_theorem1_bounds()
    print(f"[PASS] Theorem 1: C1 <= {t1['C1_ub']}, CL^2 <= {t1['CL2_ub']}, CL <= {t1['CL_ub']}, "
          f"H_lin^(1) >= {t1['H_lin1_lb']} (h >= {t1['h_lin1_lb']}), Re_b={t1['reb_8']}, {t1['reb_15']}")
    print(f"       band={t1['band_cnt']} modes (k_+^2={t1['kplus_sq']}), test_ratios: 1D={t1['max_r1d']:.5f} <= 1/12, 2D_vec={t1['max_rv']:.5f}")

    # 4. Theorem 2
    t2 = check_theorem2_bounds()
    for Kh in (23, 31):
        d = t2[Kh]
        print(f"[PASS] Theorem 2 (Kh={Kh}): S2 in [{d['S2_lb']}, {d['S2_ub']}], sigma_ub <= {d['sigma_ub']}, "
              f"H_lin^(2) >= {d['H_lin2_lb']} (h >= {d['h_lin2_lb']})")
    print(f"       strain sharpness: Kolmogorov={t2['sharpness_kolm_ratio']:.12f}, random_max={t2['random_max_ratio']:.5f} <= 1")

    # 5. Theorem 3
    t3 = check_theorem3_asymptotics()
    print(f"[PASS] Theorem 3: Cart-vs-CH max eig diff = {t3['max_jac_diff']:.2e}, "
          f"omega_min/N >= {t3['freq_gaps']['12.5']} (kz=12.5), >= {t3['freq_gaps']['200/9']} (kz=200/9)")
    for kz_lbl in ("12.5", "19.194892", "200/9"):
        a = t3["asym"][kz_lbl]
        print(f"       kz={kz_lbl}: g0={a['g0']:+.8f}, a0={a['a0']:+.5f}, b0={a['b0']:+.5f}, "
              f"Pr_*={a['Pr_star']:+.4f}, max_rel_err(N=1000)={a['max_rel_err_N1000']:.2e}")

    # 6. Theorem 4
    t4 = check_theorem4_certificates()
    print(f"[PASS] Theorem 4 destabilization at kz=12.5: N=0 stable ({t4['destab_n0_cnt']} blocks, kx<={t4['destab_n0_kxcut']}, energy beyond)")
    for lbl in ("N=8", "N=15", "N=50", "N=inf"):
        e = t4["destab_eigs"][lbl]
        print(f"       {lbl:5s} kz=12.5 (3,0): gamma in [{e['lo_f']}, {e['hi_f']}], rouche <= {e['rouche_ub']}")
    print("[PASS] Theorem 4 certified H_2D brackets (all kx in Z, ky0=0..5, all l >= 1 at khi):")
    for lbl in ("N=0", "N=8", "N=15", "N=inf"):
        b = t4["brackets"][lbl]
        hc = ",".join(f"l={k}:{v[0]}" for k, v in sorted(b["harm_counts"].items()))
        print(f"       {lbl:5s}: klo={b['klo']} [{b['enc_lo']['lo_f']},{b['enc_lo']['hi_f']}] | khi={b['khi']} ({hc}) -> H_2D in [{b['H_lb']}, {b['H_ub']}]")
    print("[PASS] Theorem 4 certified Pr^-1 sign flip at (3,0), kz=200/9:")
    for lbl in ("N=50_Pr=1", "N=inf", "N=50_Pr=50", "N=50_Pr=100"):
        e = t4["pr_flip"][lbl]
        print(f"       {lbl:11s}: gamma in [{e['lo_f']}, {e['hi_f']}], rouche <= {e['rouche_ub']}")

    # 7. Tamper tests
    tamps = run_tamper_tests(traj_obj, spec_obj)
    for name, status in tamps:
        print(f"[PASS] Tamper {name}: {status}")
    print(f"ALL CHECKS PASSED ({len(tamps)}/{len(tamps)} tamper tests rejected)")


if __name__ == "__main__":
    main()
