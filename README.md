# PC-002728 — Viscous Two-Dimensionalization Threshold in Strongly Stratified Thin-Layer Turbulence (Partial Result)

This self-contained package presents a **partial result** for **PC-002728** (`open_problem`, `fluid_dynamics` / `turbulence`). It does **not** determine the exact critical thickness $H_{2D}(\mathrm{Fr}, \mathrm{Re})$ of the stochastically forced turbulent Boussinesq flow, whether nonlinear onset coincides with the linear threshold, or the near-onset scaling exponent.

## Summary of Results

1. **Theorem 1 (Exact distance-to-planar identity and explicit thresholds):** Proves the exact deviation-energy identity for $\mathcal{E}_\perp = \frac{1}{2}(\|\tilde{\mathbf{u}}_h\|_2^2 + \|w\|_2^2 + \|\theta\|_2^2)$ (explicitly keeping $\overline{w}, \overline{\theta}$, and $\mathbf{k}_h = \mathbf{0}$ modes $\mathbf{m}(z)$) for both the smooth periodic Boussinesq PDE and componentwise $2/3$-dealiased Galerkin truncations, uniformly in $N \ge 0$ and $\mathrm{Pr} > 0$. Proves explicit periodic 1D Sobolev ($1/12$) and 2D vector Ladyzhenskaya ($C_1 \le 0.750410$, $C_L^2 \le 1.500819$, $C_L \le 1.225080$) constants, flags the slow $(\overline{w}, \overline{\theta})$ burst subtlety for nonlinear time-averaged bounds, gives the global nonlinear criterion under uniform enstrophy bound $M$, and proves the unconditional linearized threshold (almost surely for white-in-time forcing via martingale SLLN + Kronecker's lemma): $H_{\mathrm{lin}}^{(1)} \ge 0.0004130$ ($h \ge 0.00006573$) at `PC-002728` parameters.
2. **Theorem 2 (Sharp Wiener strain bound and finite-cutoff criterion):** Proves the sharp traceless-strain inequality $\|\sigma_U\|_\infty \le \frac{1}{2}\sum_{\mathbf{k}\ne\mathbf{0}} |\tilde{\mathbf{k}}||\hat{\mathbf{U}}_{\mathbf{k}}|$ (attained identically by Kolmogorov flow) and the exact finite-cutoff bound $H_{\mathrm{lin}}^{(2)}(K_h)$ across all $N \ge 0, \mathrm{Pr} > 0$. At `PC-002728` parameters ($k_+^2 = 41$, `40` forced modes): $S_2(23) \in [23.113085, 23.113086]$, $H_{\mathrm{lin}}^{(2)}(23) \ge 0.021420$ ($h \ge 0.0034091$); $S_2(31) \in [24.953634, 24.953635]$, $H_{\mathrm{lin}}^{(2)}(31) \ge 0.021013$ ($h \ge 0.0033444$) — over $50\times$ tighter than $H_{\mathrm{lin}}^{(1)}$.
3. **Theorem 3 (Strong-stratification $\mathrm{Fr} \to 0$ reduction and affine $\mathrm{Pr}^{-1}$ law):** Decomposes the linearized Boussinesq operator in the Craya–Herring basis, proves the uniform positive wave frequency gap $\omega_{\min}/N = 1/\sqrt{1+(k_z L/(2\pi))^2} > 0$ ($\ge 0.07974522$ at $k_z = 12.5$, $\ge 0.04495450$ at $k_z = 200/9$), gives a six-line infinite-dimensional slaved-buoyancy $O(N^{-1})$ convergence proof to the 2D tangent operator $\mathcal{L}_{2D} - \nu k_z^2 I$, and proves the exact finite-mode $O(N^{-2})$ eigenvalue expansion $\gamma_0 + (a_0 + b_0\mathrm{Pr}^{-1})N^{-2} + O(N^{-4})$ (verified to `<= 1.30e-04` relative error at $N = 1000$, including the sign flip at $\mathrm{Pr}_* \approx 20.3486$ for $k_z = 200/9$). Shows $H_{2D} \to 2\pi\sqrt{\nu/\lambda_{\max}^{2D}} > 0$ as $\mathrm{Fr} \to 0$ at fixed $\mathrm{Re}$.
4. **Theorem 4 (Certified infinite-dimensional Kolmogorov enclosures and complete 512-run audit):** Using 50-digit `flint.arb` weighted-Lyapunov certificates (with exact skew-adjoint advection cancellation) and orthogonal-Schur operator-Rouché enclosures across **all** $(k_x, k_{y0}, m, l)$ for $\mathbf{U} = (0.5\sin(6y), 0)$, $\nu = 0.002$:
   - Proves strict stratification destabilization at $k_z = 12.5$ ($N=0$ stable, `144/144` Lyapunov blocks + energy tail; $N=8, 15, 50, \infty$ strictly unstable in $[+0.333298, +0.424389]$).
   - Certifies $H_{2D}$ brackets at $\mathrm{Pr}=1$: $N=0$: $[1.15287, 1.17443]$; $N=8$: $[0.36851, 0.37069]$; $N=15$: $[0.33963, 0.34148]$; $N=\infty$: $[0.32639, 0.32811]$.
   - Certifies the $\mathrm{Pr}^{-1}$ sign flip at $(3,0)$, $k_z = 200/9$: $\gamma(50, 1) \in [-0.258636, -0.258633] < \gamma(\infty) \in [-0.250768, -0.250765] < \gamma(50, 50) \in [-0.250534, -0.250531] < \gamma(50, 100) \in [-0.250451, -0.250448]$.
   - Audits `solve.cpp` and all `512` runs (`4` shards, `21,721,968` raw bytes, `14,336` samples, `0` failed, `512/512` reached $T = 19$): documents that `512/512` runs are strictly supercritical, low $\mathrm{Re}_b$ (`125/64`, `5/9`), stale pre-switch `eta` JSON metadata (`solve.cpp` lines 29 vs. 36; effective $\mathrm{Pr} = 1$), first-order budget quadrature (`max |budget_error| = 1.873e-03`, rel `3.819e-04`, `div_max <= 5.34e-15`), drag on buoyancy/vertical velocity, non-stationarity (`24/32` still rising at $h=0.045$), and grid shifts up to `+11.44%`.

## Contents

- `proof.md` — full self-contained proofs, audit tables, and verified primary-source citations.
- `README.md` — this overview and reproduction guide.
- `log.md` — chronological research log (including dead ends and bugs caught).
- `candidate.json` — structured partial-result metadata.
- `verify.py` — standalone verification suite (`flint.arb` `dps=50`, `Fraction`, dataset audit, and 10 genuine tamper-rejection tests).
- `verify.sh` — deterministic POSIX shell runner.
- `check_output.txt` — exact stdout of `sh verify.sh`.
- `data/trajectories_all512.json.gz` (`1039644` bytes, SHA-256 `4ad9abf099eabffac5207ffd7d99b76e63fbb4579a2167be7f6a29a2407987cf`) — all 512 runs × 28 time samples × 14 nonzero scalar observables.
- `data/spectra_and_manifest.json.gz` (`481922` bytes, SHA-256 `bdac53fd8054a5c4c8f5532621ba7e79b36c74a8b097e3c812a5ed8c238f17e8`) — raw 7-file SHA-256 manifest (`21,721,968` raw bytes for `results_0..3.json`), 16 group summaries (exact even-sample medians), group-mean `Eu_k` at all 28 times, and per-rep final `Eu_k`.

All `.json.gz` archives are deterministic (`gzip` `mtime=0`, empty filename header, `compresslevel=9`).

## Reproduction

Requires Python 3 with `python-flint`, `numpy`, and `scipy`. From this directory:

```sh
sh verify.sh
```

`sh verify.sh` completes in roughly 52 seconds, verifies both deterministic gzip shards, re-audits all 512 runs and 14,336 samples, checks Theorems 1–3, recomputes and certifies all infinite-dimensional `flint.arb` Lyapunov and Rouché certificates in Theorem 4, rejects 10/10 tamper tests, and reproduces `check_output.txt` byte-for-byte.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
