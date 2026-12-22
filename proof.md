# Viscous Two-Dimensionalization Threshold in Strongly Stratified Thin-Layer Turbulence: Rigorous Stability Bounds, Strong-Stratification Reduction, Certified Spectral Enclosures, and Dataset Audit (Partial Result)

**Problem:** `PC-002728` (`open_problem`, `fluid_dynamics` / `turbulence`)
**Claim type:** Partial result (analytical theorems, certified infinite-dimensional spectral enclosures, and complete forensic audit of a 512-run dataset).

> **Scope and honesty notice.** This contribution does **not** determine the exact critical thickness $H_{2D}(\mathrm{Fr}, \mathrm{Re})$ of the forced turbulent Boussinesq system across all $(\mathrm{Fr}, \mathrm{Re}, \mathrm{Pr})$, does **not** resolve whether the onset of sustained vertically varying energy coincides with the linear threshold (absence vs. presence of subcriticality/bistability), and does **not** determine the critical scaling exponent of $\mathcal{E}_{3D}$ near onset. It establishes four self-contained rigorous results narrowing the problem (Theorems 1–4) and provides a complete forensic audit of all 512 harvested simulations (`21,721,968` raw bytes), explaining mathematically why those simulations are all strictly supercritical and never bracket $H_{2D}$.

---

## 0. Governing Equations and Problem Setup

Consider a nonrotating, stably stratified Boussinesq fluid on the triply periodic domain $\Omega = [0, L)^2 \times [0, H)$ with uniform buoyancy frequency $N \ge 0$, kinematic viscosity $\nu > 0$, scalar diffusivity $\kappa = \nu / \mathrm{Pr} > 0$, and rescaled buoyancy variable $\theta = -(g / (\rho_0 N))\rho'$ (units of velocity; for $N = 0$ set $\theta$ passive):
$$\begin{aligned}
\partial_t \mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u} &= -\nabla p + N\theta\,\mathbf{e}_z + \nu\Delta\mathbf{u} - \mathcal{A}_u \mathbf{u} + \mathbf{f}(x,y,t), \\
\partial_t \theta + (\mathbf{u}\cdot\nabla)\theta &= -N w + \kappa\Delta\theta - \mathcal{A}_\theta \theta, \\
\nabla\cdot\mathbf{u} &= 0,
\end{aligned} \tag{1}$$
with zero spatial mean ($\hat{\mathbf{u}}_{\mathbf{0}} = \mathbf{0}$, $\hat{\theta}_{\mathbf{0}} = 0$), Fourier-diagonal nonnegative linear drag operators $\mathcal{A}_u, \mathcal{A}_\theta \ge 0$ (covering both purely planar drag acting only on $\overline{\mathbf{u}}_h$ and the isotropic low-wavenumber drag $d\cdot\mathbf{1}_{|\mathbf{k}|<k_d}$ applied to both $\mathbf{u}$ and $\theta$ in `solve.cpp`), and height-independent, horizontal, solenoidal forcing ($\partial_z\mathbf{f} = \mathbf{0}$, $f_z = 0$, $\nabla_h\cdot\mathbf{f} = 0$, no buoyancy forcing) injecting mean kinetic power per unit mass $\epsilon > 0$.

Use volume-averaged inner products and norms:
$$\langle g, h\rangle = \frac{1}{L^2 H}\int_\Omega g \cdot h\,d^3x, \qquad \|g\|_2^2 = \langle g, g\rangle, \qquad \langle g, h\rangle_{xy} = \frac{1}{L^2}\int_{[0,L)^2} g \cdot h\,dx\,dy.$$
Define the vertical average $\overline{g}(x,y,t) = H^{-1}\int_0^H g(x,y,z,t)\,dz$ and zero-vertical-mean fluctuation $\tilde{g} = g - \overline{g}$. By $z$-periodicity,
$$\nabla_h\cdot\overline{\mathbf{u}}_h = \overline{\nabla\cdot\mathbf{u}} - \overline{\partial_z w} = 0, \qquad \nabla_h\cdot\tilde{\mathbf{u}}_h + \partial_z w = 0. \tag{2}$$
Thus $\mathbf{u}' := (\tilde{\mathbf{u}}_h, w)$ is divergence-free, and the planar manifold
$$\mathcal{M}_{2D} = \{(\mathbf{u}_h, w, \theta) : \partial_z\mathbf{u}_h = \mathbf{0},\; w \equiv 0,\; \theta \equiv 0\}$$
is strictly invariant under (1) and under every componentwise $2/3$-dealiased Fourier–Galerkin truncation thereof (since for wavenumbers satisfying $|k_i|, |p_i|, |q_i| < N_i/3$, $|k_i + p_i + q_i| < N_i$, eliminating aliasing wrap-around identically).

For a horizontal divergence-free flow $\overline{\mathbf{u}}_h(x,y,t)$, its symmetric strain tensor $\mathbf{S}_{\overline{\mathbf{u}}_h} = \frac{1}{2}(\nabla_h\overline{\mathbf{u}}_h + (\nabla_h\overline{\mathbf{u}}_h)^T)$ is traceless $2\times 2$, with pointwise eigenvalues $\pm\sigma_{\overline{\mathbf{u}}_h}(x,y,t)$, where
$$\sigma_{\overline{\mathbf{u}}_h} = \frac{1}{2}\sqrt{(\partial_x\overline{u}_x - \partial_y\overline{u}_y)^2 + (\partial_y\overline{u}_x + \partial_x\overline{u}_y)^2}, \qquad \|\mathbf{S}_{\overline{\mathbf{u}}_h}\|_{L^2_{xy}}^2 = \frac{1}{2}\|\nabla_h\overline{\mathbf{u}}_h\|_{L^2_{xy}}^2 = \frac{1}{2}\|\overline{\Omega}\|_{L^2_{xy}}^2, \tag{3}$$
where $\overline{\Omega} = \partial_x\overline{u}_y - \partial_y\overline{u}_x$ is the vertical vorticity.

Control parameters in `PC-002728` are $\mathrm{Fr} = \epsilon^{1/3}/(N\ell_f^{2/3})$, $\mathrm{Re} = \epsilon^{1/3}\ell_f^{4/3}/\nu$, $\mathrm{Pr} = \nu/\kappa$, and the derived buoyancy Reynolds number
$$\mathrm{Re}_b = \frac{\epsilon}{\nu N^2} = \mathrm{Fr}^2\,\mathrm{Re}. \tag{4}$$

### Relation to prior literature

Alexakis (2023, *Rev. Mod. Plasma Phys.* 7:31, arXiv:2411.08633) and van Kan (2024, *Chaos* 34:122103, arXiv:2408.02844) survey thin-layer and stratified dimensional transitions. Sozza, Boffetta, Muratore-Ginanneschi, and Musacchio (2015, *Phys. Fluids* 27:035112, arXiv:1405.7824, Eq. `eq:ratio_fr`) showed numerically that the inverse-cascade onset height $H_{3D}$ scales as $H_{3D} \propto \ell_f\,\mathrm{Fr}$ at small $\mathrm{Fr}$. Gallet and Doering (2015, *J. Fluid Mech.* 773:154–177, arXiv:1505.05662, §§3–5) proved global and linear two-dimensionalization bounds for low-$Rm$ MHD with vertical magnetic field $B_0$ (whose Alfvén restoring operator $B_0\partial_z$ is nonzero for every $k_z \ne 0$), and Gallet (2015, *J. Fluid Mech.* 783:412–447, arXiv:1510.06592) treated rapid rotation. Benavides and Alexakis (2017, *J. Fluid Mech.* 822:364–385, arXiv:1701.05162, §4) applied those unstratified thin-layer estimates (with unspecified constants $c_1,\dots,c_5$) to a free-slip two-mode thin-layer model without buoyancy. Alexakis, Pétrélis, Benavides, and Seshasayanan (2021, *Phys. Rev. Fluids* 6:024605, arXiv:2102.03618) analyzed multiplicative-noise critical scaling above $H_{2D}$ in unstratified thin layers. The present work extends rigorous two-dimensionalization estimates to triply periodic stratified Boussinesq flows with arbitrary $\mathrm{Pr} > 0$, fully explicit constants, and exact accounting of the $(\overline{w}, \overline{\theta})$ and $\mathbf{k}_h = \mathbf{0}$ subspaces (Theorems 1–2), proves the $\mathrm{Fr} \to 0$ reduction to the 2D tangent operator and its affine $\mathrm{Pr}^{-1}$ correction law (Theorem 3), and establishes infinite-dimensional `flint.arb`-certified spectral enclosures on a concrete Kolmogorov shear flow alongside a complete audit of `jobs/PC-2728/` (Theorem 4).

---

## 1. Theorem 1 — Exact Distance-to-Planar Energy Identity and Explicit Two-Dimensionalization Thresholds

**Theorem 1.** *Define the exact distance-to-$\mathcal{M}_{2D}$ energy $\mathcal{E}_\perp(t) := \frac{1}{2}\big(\|\tilde{\mathbf{u}}_h\|_2^2 + \|w\|_2^2 + \|\theta\|_2^2\big)$, and split $\tilde{\mathbf{u}}_h(x,y,z,t) = \mathbf{m}(z,t) + \mathbf{v}_h(x,y,z,t)$, where $\mathbf{m}(z,t) = \langle \tilde{\mathbf{u}}_h(\cdot,z,t)\rangle_{xy}$ carries the $\mathbf{k}_h = \mathbf{0}, k_z \ne 0$ modes and $\mathbf{v}_h$ has zero horizontal mean at every $z$ and zero vertical mean.*

*(a) **Exact identity (all $N \ge 0$, all $\mathrm{Pr} > 0$, PDE and $2/3$-dealiased Galerkin).** Every smooth periodic solution (and every componentwise $2/3$-dealiased Fourier–Galerkin solution) of (1) satisfies*
$$\frac{d\mathcal{E}_\perp}{dt} = -\langle \tilde{\mathbf{u}}_h, \mathbf{S}_{\overline{\mathbf{u}}_h}\tilde{\mathbf{u}}_h\rangle - \nu\big(\|\nabla\tilde{\mathbf{u}}_h\|_2^2 + \|\nabla w\|_2^2\big) - \kappa\|\nabla\theta\|_2^2 - \mathcal{D}_{\perp,\alpha}, \tag{5}$$
*where $\mathcal{D}_{\perp,\alpha} = \langle \tilde{\mathbf{u}}_h, \mathcal{A}_u\tilde{\mathbf{u}}_h\rangle + \langle w, \mathcal{A}_u w\rangle + \langle \theta, \mathcal{A}_\theta\theta\rangle \ge 0$, and moreover $\langle \mathbf{m}, \mathbf{S}_{\overline{\mathbf{u}}_h}\mathbf{m}\rangle = 0$.*

*(b) **Explicit periodic inequalities and differential bound.** With $C_1 := \frac{1}{2} + \frac{\sqrt{2}}{2\pi} + \frac{1}{4\pi^2} \le 0.750410$ and $C_L := \sqrt{2C_1} \le 1.225080$ ($C_L^2 \le 1.500819$), every smooth solution satisfies*
$$\begin{aligned}
\frac{d\mathcal{E}_\perp}{dt} \le{} &-\frac{2\pi^2\nu}{H^2}\|\mathbf{m}\|_2^2
-\left(\frac{4\pi^2\nu}{H^2} - \frac{3 C_L^2 L^2 + 2 H^2}{12\nu}\|\mathbf{S}_{\overline{\mathbf{u}}_h}(t)\|_{L^2_{xy}}^2\right)\|\mathbf{v}_h\|_2^2 \\
&-\frac{4\pi^2\nu}{H^2}\|\tilde{w}\|_2^2 - \frac{4\pi^2\kappa}{H^2}\|\tilde{\theta}\|_2^2
-\frac{4\pi^2\nu}{L^2}\|\overline{w}\|_2^2 - \frac{4\pi^2\kappa}{L^2}\|\overline{\theta}\|_2^2 - \mathcal{D}_{\perp,\alpha}.
\end{aligned} \tag{6}$$

*(c) **Certified exponential decay (nonlinear and linearized).***
1. *(Nonlinear, under uniform mean-flow enstrophy bound.)* If a solution satisfies $\sup_{t \ge t_0} \|\mathbf{S}_{\overline{\mathbf{u}}_h}(t)\|_{L^2_{xy}}^2 \le M$ (which holds unconditionally in any finite-mode $2/3$-dealiased Galerkin truncation with bounded deterministic forcing $\|\mathbf{f}\|_2 \le F$ and positive linear damping, and unconditionally in the pure 3D Navier–Stokes case $\overline{w} = \overline{\theta} = 0$ even under a time-averaged bound), and $H$ obeys
   $$3 C_L^2 L^2 H^2 + 2 H^4 < \frac{48\pi^2\nu^2}{M}, \tag{7}$$
   then $\mathcal{E}_\perp(t) \le \mathcal{E}_\perp(t_0)\,e^{-2\mu(t-t_0)} \to 0$ exponentially fast as $t \to \infty$ for all finite-amplitude initial data, uniformly in $N \ge 0$ and $\mathrm{Pr} > 0$, with $\mu = \min\big(\frac{2\pi^2\nu}{H^2}, \frac{4\pi^2\nu}{H^2} - \frac{3C_L^2 L^2 + 2H^2}{12\nu}M, \frac{4\pi^2\nu}{L^2}, \frac{4\pi^2\kappa}{L^2}, \frac{4\pi^2\kappa}{H^2}\big) > 0$.
2. *(Linearized, unconditional in time average, including white-in-time stochastic forcing.)* For any infinitesimal perturbation $(\tilde{\mathbf{u}}_h, w, \theta)$ around a planar solution $\mathbf{U}(x,y,t)$ driven by height-independent horizontal solenoidal forcing of mean power $\epsilon$, both $\mathbf{m}(z,t)$ and $(\overline{w}, \overline{\theta})$ decouple and decay exponentially in $L^2$ norm (amplitude) at rates $\ge 4\pi^2\nu/H^2$ and $\ge 4\pi^2\min(\nu,\kappa)/L^2$ respectively (with their energies decaying at twice those rates), while the $\mathbf{k}_h \ne \mathbf{0}, k_z \ne 0$ energy $\mathcal{E}_{3D}^{\ne 0} = \frac{1}{2}(\|\mathbf{v}_h\|_2^2 + \|\tilde{w}\|_2^2 + \|\tilde{\theta}\|_2^2)$ satisfies
   $$\limsup_{t\to\infty}\frac{1}{t}\ln \mathcal{E}_{3D}^{\ne 0}(t) \le -\frac{8\pi^2\min(\nu,\kappa)}{H^2} + \frac{C_L^2 L^2}{2\nu}\limsup_{T\to\infty}\frac{1}{T}\int_0^T \|\mathbf{S}_U(s)\|_{L^2_{xy}}^2\,ds. \tag{8}$$
   Whenever $\limsup_{T\to\infty}\frac{1}{T}\int_0^T \|\mathbf{S}_U(s)\|_{L^2_{xy}}^2\,ds \le \frac{\epsilon}{2\nu}$ (which holds deterministically for bounded-power forcing and **almost surely** for white-in-time Gaussian forcing on a finite shell with positive Poincaré/drag damping; Lemma 1.3 below), every vertically varying infinitesimal perturbation decays exponentially for all $N \ge 0$ and $\mathrm{Pr} > 0$ whenever
   $$H < H_{\mathrm{lin}}^{(1)}(\mathrm{Re}, \mathrm{Pr}, L/\ell_f) := \frac{4\sqrt{2}\pi\sqrt{\min(1,\mathrm{Pr}^{-1})}}{C_L}\,\frac{\nu^{3/2}}{L\,\epsilon^{1/2}} = \frac{4\sqrt{2}\pi\sqrt{\min(1,\mathrm{Pr}^{-1})}}{C_L}\,\frac{\ell_f^2}{L}\,\mathrm{Re}^{-3/2}. \tag{9}$$

### Proof

**Step 1 (Proof of (5)).** Take the inner product of the horizontal momentum equation with $\tilde{\mathbf{u}}_h$, the vertical momentum equation with $w$, and the buoyancy equation with $\theta$, and sum:
- *Time derivatives:* $\langle \tilde{\mathbf{u}}_h, \partial_t(\overline{\mathbf{u}}_h + \tilde{\mathbf{u}}_h)\rangle = \frac{1}{2}\frac{d}{dt}\|\tilde{\mathbf{u}}_h\|_2^2$ since $\overline{\tilde{\mathbf{u}}_h} = \mathbf{0}$.
- *Advection terms:* Using $\overline{\tilde{\mathbf{u}}_h} = \mathbf{0}$, $\partial_z\overline{\mathbf{u}}_h = \mathbf{0}$, $\nabla_h\cdot\overline{\mathbf{u}}_h = 0$, $\nabla\cdot\mathbf{u}' = 0$, and $\nabla\cdot\mathbf{u} = 0$:
  - $\langle \tilde{\mathbf{u}}_h, (\overline{\mathbf{u}}_h\cdot\nabla_h)\overline{\mathbf{u}}_h\rangle = 0$ (zero $z$-mean).
  - $\langle \tilde{\mathbf{u}}_h, (\overline{\mathbf{u}}_h\cdot\nabla_h)\tilde{\mathbf{u}}_h\rangle = \frac{1}{2}\langle \nabla_h\cdot(\overline{\mathbf{u}}_h|\tilde{\mathbf{u}}_h|^2)\rangle = 0$.
  - $\langle \tilde{\mathbf{u}}_h, \overline{w}\partial_z\tilde{\mathbf{u}}_h\rangle = \frac{1}{2}\langle \overline{w}\partial_z|\tilde{\mathbf{u}}_h|^2\rangle = 0$ ($z$-periodicity).
  - $\langle \tilde{\mathbf{u}}_h, \tilde{w}\partial_z\overline{\mathbf{u}}_h\rangle = 0$.
  - $\langle \tilde{\mathbf{u}}_h, (\mathbf{u}'\cdot\nabla)\tilde{\mathbf{u}}_h\rangle = \frac{1}{2}\langle \nabla\cdot(\mathbf{u}'|\tilde{\mathbf{u}}_h|^2)\rangle = 0$.
  - $\langle w, (\mathbf{u}\cdot\nabla)w\rangle = 0$ and $\langle \theta, (\mathbf{u}\cdot\nabla)\theta\rangle = 0$.
  - The sole surviving nonlinear term is $-\langle \tilde{\mathbf{u}}_h, (\tilde{\mathbf{u}}_h\cdot\nabla_h)\overline{\mathbf{u}}_h\rangle = -\langle \tilde{\mathbf{u}}_h, \mathbf{S}_{\overline{\mathbf{u}}_h}\tilde{\mathbf{u}}_h\rangle$, since $\tilde{\mathbf{u}}_h$ is orthogonal to the skew part of $\nabla_h\overline{\mathbf{u}}_h$.
  For a componentwise $2/3$-dealiased Fourier–Galerkin system, every active triad $(\mathbf{k}, \mathbf{p}, \mathbf{q})$ satisfies $|k_i|, |p_i|, |q_i| < N_i/3$, hence $\mathbf{k}+\mathbf{p}+\mathbf{q} = \mathbf{0}$ in $\mathbb{Z}^3$ (no aliasing), so every skew-symmetry cancellation above holds identically mode-by-mode.
- *Pressure, buoyancy, forcing, drag:* $\langle \tilde{\mathbf{u}}_h, \nabla_h p\rangle + \langle w, \partial_z p\rangle = -\langle \nabla_h\cdot\tilde{\mathbf{u}}_h + \partial_z w, p\rangle = 0$ by (2); $N\langle w, \theta\rangle - N\langle \theta, w\rangle = 0$; $\langle \tilde{\mathbf{u}}_h, \mathbf{f}\rangle = 0$ since $\partial_z\mathbf{f} = \mathbf{0}$ and $\overline{\tilde{\mathbf{u}}_h} = \mathbf{0}$; and $\langle \tilde{\mathbf{u}}_h, \mathcal{A}_u\overline{\mathbf{u}}_h\rangle = 0$ because $\mathcal{A}_u$ is Fourier-diagonal and preserves $k_z = 0$.
- *Cancellation on $\mathbf{m}(z,t)$:* $\langle \mathbf{m}, \mathbf{S}_{\overline{\mathbf{u}}_h}\mathbf{m}\rangle = H^{-1}\int_0^H \mathbf{m}(z)^T \langle \mathbf{S}_{\overline{\mathbf{u}}_h}\rangle_{xy}\mathbf{m}(z)\,dz = 0$ by horizontal periodicity of $\overline{\mathbf{u}}_h$. This proves (a).

**Step 2 (Elementary periodic Sobolev and Ladyzhenskaya inequalities).**
- *1D periodic mean-zero supremum inequality:* For $g(z) = \sum_{l \ne 0} \hat{g}_l e^{2\pi i l z/H}$ with zero mean on $[0,H)$, Cauchy–Schwarz and Parseval give
  $$|g(z)|^2 \le \left(\sum_{l \ne 0}\frac{1}{(2\pi l/H)^2}\right)\left(\sum_{l \ne 0}\left(\frac{2\pi l}{H}\right)^2 |\hat{g}_l|^2\right) = \frac{H^2}{2\pi^2}\cdot\frac{\pi^2}{6}\,\|\partial_z g\|_{L^2_z}^2 = \frac{H^2}{12}\|\partial_z g\|_{L^2_z}^2. \tag{10}$$
  (Note $1/12 = 0.08333\ldots$ strictly improves the FTC bound $1/(2\pi) = 0.15915\ldots$.) Applying (10) to each component of $\mathbf{m}(z)$ and summing yields $\|\mathbf{m}\|_{L^\infty_z} \le \frac{H}{2\sqrt{3}}\|\partial_z\mathbf{m}\|_2$.
- *2D periodic mean-zero vector Ladyzhenskaya inequality:* For scalar $f \in H^1(\mathbb{T}_L^2)$ with $\langle f\rangle_{xy} = 0$, fix $y$ and let $m(y) = \min_{x'} f(x',y)^2 \le L^{-1}\int_0^L f(x',y)^2\,dx'$. Integrating $2ff_x$ along both periodic arcs from the minimizer to $x$ and adding yields $2(f(x,y)^2 - m(y)) \le 2\int_0^L |f f_x|\,dx'$, so $\max_x f(x,y)^2 \le L^{-1}\int_0^L f^2\,dx' + \int_0^L |f f_x|\,dx'$. Arguing symmetrically in $y$, multiplying, integrating over $[0,L)^2$, dividing by $L^2$, and applying Cauchy–Schwarz gives
  $$\langle f^4\rangle_{xy} \le \big(\|f\|_{L^2_{xy}}^2 + L\|f\|_{L^2_{xy}}\|f_x\|_{L^2_{xy}}\big)\big(\|f\|_{L^2_{xy}}^2 + L\|f\|_{L^2_{xy}}\|f_y\|_{L^2_{xy}}\big).$$
  Using $\|f_x\|_2 + \|f_y\|_2 \le \sqrt{2}\|\nabla_h f\|_2$, $\|f_x\|_2\|f_y\|_2 \le \frac{1}{2}\|\nabla_h f\|_2^2$, and 2D Poincaré $\|f\|_{L^2_{xy}} \le \frac{L}{2\pi}\|\nabla_h f\|_{L^2_{xy}}$ gives
  $$\langle f^4\rangle_{xy} \le C_1 L^2 \|f\|_{L^2_{xy}}^2 \|\nabla_h f\|_{L^2_{xy}}^2, \qquad C_1 := \frac{1}{2} + \frac{\sqrt{2}}{2\pi} + \frac{1}{4\pi^2} \le 0.750410.$$
  For $\mathbf{v} = (v_1, v_2)$ with zero horizontal mean, $|\mathbf{v}|^4 = (v_1^2+v_2^2)^2 \le 2(v_1^4+v_2^4)$ yields
  $$\langle |\mathbf{v}|^4\rangle_{xy} \le 2 C_1 L^2 \big(\|v_1\|_2^2\|\nabla_h v_1\|_2^2 + \|v_2\|_2^2\|\nabla_h v_2\|_2^2\big) \le C_L^2 L^2 \|\mathbf{v}\|_{L^2_{xy}}^2 \|\nabla_h\mathbf{v}\|_{L^2_{xy}}^2, \tag{11}$$
  where $C_L^2 = 2 C_1 = 1 + \frac{\sqrt{2}}{\pi} + \frac{1}{2\pi^2} \le 1.500819$ ($C_L \le 1.225080$, verified to 50 digits in `flint.arb`).

**Step 3 (Proof of (6) and (c)).** Split $-\langle \tilde{\mathbf{u}}_h, \mathbf{S}_{\overline{\mathbf{u}}_h}\tilde{\mathbf{u}}_h\rangle = -\langle \mathbf{v}_h, \mathbf{S}_{\overline{\mathbf{u}}_h}\mathbf{v}_h\rangle - 2\langle \mathbf{m}, \mathbf{S}_{\overline{\mathbf{u}}_h}\mathbf{v}_h\rangle$ (since $\langle \mathbf{m}, \mathbf{S}_{\overline{\mathbf{u}}_h}\mathbf{m}\rangle = 0$).
1. Using (11), Cauchy–Schwarz in $z$, and Young's inequality (noting $|\mathbf{S} \mathbf{v}| \le |\mathbf{S}|_F |\mathbf{v}|$ where $\||\mathbf{S}|_F\|_{L^2_{xy}} = \|\mathbf{S}_{\overline{\mathbf{u}}_h}\|_{L^2_{xy}}$):
   $$|\langle \mathbf{v}_h, \mathbf{S}_{\overline{\mathbf{u}}_h}\mathbf{v}_h\rangle| \le \|\mathbf{S}_{\overline{\mathbf{u}}_h}\|_{L^2_{xy}}\frac{1}{H}\int_0^H \|\mathbf{v}_h(\cdot,z)\|_{L^4_{xy}}^2\,dz \le C_L L \|\mathbf{S}_{\overline{\mathbf{u}}_h}\|_{L^2_{xy}}\|\mathbf{v}_h\|_2\|\nabla_h\mathbf{v}_h\|_2 \le \nu\|\nabla_h\mathbf{v}_h\|_2^2 + \frac{C_L^2 L^2}{4\nu}\|\mathbf{S}_{\overline{\mathbf{u}}_h}\|_{L^2_{xy}}^2\|\mathbf{v}_h\|_2^2.$$
2. Using (10), Cauchy–Schwarz, and Young's inequality:
   $$|2\langle \mathbf{m}, \mathbf{S}_{\overline{\mathbf{u}}_h}\mathbf{v}_h\rangle| \le 2\|\mathbf{m}\|_{L^\infty_z}\|\mathbf{S}_{\overline{\mathbf{u}}_h}\|_{L^2_{xy}}\|\mathbf{v}_h\|_2 \le \frac{H}{\sqrt{3}}\|\partial_z\mathbf{m}\|_2\|\mathbf{S}_{\overline{\mathbf{u}}_h}\|_{L^2_{xy}}\|\mathbf{v}_h\|_2 \le \frac{\nu}{2}\|\partial_z\mathbf{m}\|_2^2 + \frac{H^2}{6\nu}\|\mathbf{S}_{\overline{\mathbf{u}}_h}\|_{L^2_{xy}}^2\|\mathbf{v}_h\|_2^2.$$
Substituting both bounds into (5), cancelling $\nu\|\nabla_h\mathbf{v}_h\|_2^2$, noting $\|\nabla\tilde{\mathbf{u}}_h\|_2^2 = \|\partial_z\mathbf{m}\|_2^2 + \|\nabla_h\mathbf{v}_h\|_2^2 + \|\partial_z\mathbf{v}_h\|_2^2$, and applying Poincaré's inequalities ($\|\partial_z g\|_2^2 \ge \frac{4\pi^2}{H^2}\|g\|_2^2$ for zero-$z$-mean $g$, and $\|\nabla_h g\|_2^2 \ge \frac{4\pi^2}{L^2}\|g\|_2^2$ for zero-mean $g$) gives (6).

Statement (c1) follows immediately by Gronwall's lemma under $\sup_{t\ge t_0}\|\mathbf{S}_{\overline{\mathbf{u}}_h}(t)\|_{L^2_{xy}}^2 \le M$, since (7) is equivalent to $\frac{4\pi^2\nu}{H^2} > \frac{3C_L^2 L^2 + 2H^2}{12\nu}M$.

> **Subtlety flagged (why (c1) states a uniform-in-time bound on $M$).** Unlike unstratified thin layers (where $\overline{w} = \overline{\theta} = 0$ identically) or low-$Rm$ MHD (Gallet & Doering 2015, where Alfvén damping acts on all $k_z \ne 0$ modes), the full 3D nonlinear Boussinesq equation contains the $k_z = 0$ slow modes $(\overline{w}, \overline{\theta})$, whose viscous/diffusive damping rates $4\pi^2\min(\nu,\kappa)/L^2$ do **not** grow as $H^{-2}$. Consequently, a mere *time-averaged* bound on $\|\mathbf{S}_{\overline{\mathbf{u}}_h}\|_{L^2_{xy}}^2$ does not by itself forbid rare large-strain bursts from injecting perturbation energy into $(\overline{w}, \overline{\theta})$, where it would decay slowly at $O(L^{-2})$ rather than $O(H^{-2})$. In contrast, Statement (c2) is **completely free** of this loophole because $(\overline{w}, \overline{\theta})$ and $\mathbf{m}(z)$ decouple linearly.

For (c2), in the linearized system around $\mathbf{U}(x,y,t)$: (i) taking the horizontal average of the $\tilde{\mathbf{u}}_h$ equation yields $\partial_t\mathbf{m} = \nu\partial_{zz}\mathbf{m}$ (since $\langle(\mathbf{U}\cdot\nabla_h)\mathbf{v}_h + (\mathbf{v}_h\cdot\nabla_h)\mathbf{U}\rangle_{xy} = \langle\nabla_h\cdot(\mathbf{U}\otimes\mathbf{v}_h + \mathbf{v}_h\otimes\mathbf{U})\rangle_{xy} = \mathbf{0}$); (ii) the vertical average of the $(w, \theta)$ equations gives $\partial_t\overline{w} + (\mathbf{U}\cdot\nabla_h)\overline{w} = N\overline{\theta} + \nu\Delta_h\overline{w} - \mathcal{A}_u\overline{w}$ and $\partial_t\overline{\theta} + (\mathbf{U}\cdot\nabla_h)\overline{\theta} = -N\overline{w} + \kappa\Delta_h\overline{\theta} - \mathcal{A}_\theta\overline{\theta}$, whose energy obeys $\frac{d}{dt}\frac{1}{2}(\|\overline{w}\|_2^2 + \|\overline{\theta}\|_2^2) \le -\frac{4\pi^2}{L^2}\min(\nu,\kappa)(\|\overline{w}\|_2^2 + \|\overline{\theta}\|_2^2)$; and (iii) the remaining component $\mathcal{E}_{3D}^{\ne 0}$ obeys (6) with $\mathbf{m} = \mathbf{0}$ and $\overline{w} = \overline{\theta} = 0$, namely
$$\frac{d\mathcal{E}_{3D}^{\ne 0}}{dt} \le \left(-\frac{8\pi^2\min(\nu,\kappa)}{H^2} + \frac{C_L^2 L^2}{2\nu}\|\mathbf{S}_U(t)\|_{L^2_{xy}}^2\right)\mathcal{E}_{3D}^{\ne 0}.$$
Integrating in time, dividing by $t$, and taking $\limsup_{t\to\infty}$ yields (8). Substituting $\overline{\|\mathbf{S}_U\|_2^2} \le \epsilon/(2\nu)$ gives (9). $\square$

### Lemma 1.3 (Almost-sure time-averaged dissipation bound for white-in-time forcing)

Suppose the planar flow $\mathbf{U}$ satisfies $d\mathbf{U} = \big(-P(\mathbf{U}\cdot\nabla_h)\mathbf{U} + \nu\Delta_h\mathbf{U} - \mathcal{A}_u\mathbf{U}\big)\,dt + d\mathbf{W}_t$, where $\mathbf{W}_t = \sum_j \sigma_j \mathbf{f}_j \beta_j(t)$ is a real cylindrical solenoidal Wiener process (in any orthonormal basis $\{\mathbf{f}_j\}$ of real solenoidal planar fields supported on $|\mathbf{k}_h| \in [k_-, k_+]$, with independent standard real Brownian motions $\beta_j$) having Itô quadratic-variation energy injection rate $\frac{1}{2}\sum_j \sigma_j^2 = \epsilon$ (so $\mathbf{U}$ has Poincaré/drag energy damping rate $\lambda_1 = \min_{\mathbf{k}\ne\mathbf{0}}(\nu|\mathbf{k}|^2 + \alpha_{\mathbf{k}}) > 0$). By Itô's formula,
$$E(t) + \int_0^t \big(2\nu\|\mathbf{S}_U(s)\|_{L^2_{xy}}^2 + \langle\mathbf{U},\mathcal{A}_u\mathbf{U}\rangle\big)\,ds = E(0) + \epsilon t + M_t, \qquad M_t := \int_0^t \langle\mathbf{U}(s), d\mathbf{W}_s\rangle.$$
Taking expectations gives $\mathbb{E}[E(t)] \le E(0) + \epsilon/(2\lambda_1)$ uniformly in $t \ge 0$ (since $2\nu\|\mathbf{S}_U\|_2^2 + \langle\mathbf{U},\mathcal{A}_u\mathbf{U}\rangle \ge 2\lambda_1 E$). The continuous martingale $M_t$ satisfies $d[M]_t = \sum_j \sigma_j^2 \langle\mathbf{U}, \mathbf{f}_j\rangle^2\,dt \le \big(\sum_j \sigma_j^2\big)\|\mathbf{U}\|_2^2\,dt = (2\epsilon)(2E(t))\,dt = 4\epsilon E(t)\,dt$ (sharpening to $2\epsilon E(t)\,dt$ in the special case of complex-isotropic Fourier modes with equal independent variances on real and imaginary parts). By Tonelli's theorem, $\mathbb{E}\int_1^\infty t^{-2}\,d[M]_t \le 4\epsilon(E(0) + \epsilon/(2\lambda_1)) < \infty$, so $\int_1^\infty t^{-2}\,d[M]_t < \infty$ almost surely. Hence the martingale $N_T := \int_1^T t^{-1}\,dM_t$ converges a.s. as $T \to \infty$, and Kronecker's lemma gives $M_T/T \to 0$ almost surely. Therefore $\limsup_{T\to\infty}\frac{1}{T}\int_0^T \|\mathbf{S}_U(s)\|_{L^2_{xy}}^2\,ds \le \frac{\epsilon}{2\nu}$ almost surely. By the identical Itô calculation applied to enstrophy $Z(t) = \frac{1}{2}\|\Omega_U(t)\|_{L^2_{xy}}^2$, where $\frac{1}{2}\sum_j \sigma_j^2\|\nabla_h^\perp\cdot\mathbf{f}_j\|_2^2 \le k_+^2\epsilon$ and $d[M^Z]_t \le 4 k_+^2\epsilon Z(t)\,dt$,
$$\limsup_{T\to\infty}\frac{1}{T}\int_0^T \|\nabla_h\Omega_U(s)\|_{L^2_{xy}}^2\,ds \le \frac{k_+^2\epsilon}{\nu} \qquad \text{almost surely.} \tag{12}$$
(For the discrete-time finite-step random-shell kicks in `solve.cpp`, $\mathbb{E}[\Delta\mathrm{forced}] = \epsilon\,\Delta t$ holds identically at each step, and the same argument gives the corresponding discrete martingale bound on the fixed-$\Delta t$ sequence.)

**Numerical evaluation at `PC-002728` parameters** ($L = 2\pi$, $\nu = \kappa = 1/500$, $\mathrm{Pr} = 1$, $\epsilon = 1/4$, forcing band $|k - 6| \le 0.55$ having 40 integer modes with $|\mathbf{k}|^2 \in \{32,34,36,37,40,41\}$ so $k_+^2 = 41$):
$$H_{\mathrm{lin}}^{(1)} \ge 0.0004130, \qquad h_{\mathrm{lin}}^{(1)} = \frac{H_{\mathrm{lin}}^{(1)}}{2\pi} \ge 0.00006573.$$

---

## 2. Theorem 2 — Sharp Traceless-Strain Bound and Explicit Finite-Cutoff Linear Stability Criterion

**Theorem 2.** *For any smooth planar solenoidal flow $\mathbf{U}(x,y,t) = \sum_{\mathbf{k}\ne\mathbf{0}} \hat{\mathbf{U}}_{\mathbf{k}}(t)\,e^{i(2\pi/L)\mathbf{k}\cdot\mathbf{x}}$ on $\mathbb{T}_L^2$ ($\mathbf{k}\cdot\hat{\mathbf{U}}_{\mathbf{k}} = 0$):*

*(a) **Sharp Wiener-algebra strain inequality.** Pointwise in $(x,y,t)$,*
$$\|\sigma_U(t)\|_\infty \le \frac{1}{2}\sum_{\mathbf{k}\ne\mathbf{0}} \frac{2\pi|\mathbf{k}|}{L}\,|\hat{\mathbf{U}}_{\mathbf{k}}(t)|, \tag{13}$$
*and the constant $\frac{1}{2}$ is sharp (attained identically by Kolmogorov flow $\mathbf{U} = (\sin y, 0)$).*

*(b) **General linearized decay threshold (all $N \ge 0$, all $\mathrm{Pr} > 0$).** Every vertically varying infinitesimal perturbation around $\mathbf{U}$ satisfies*
$$\limsup_{t\to\infty}\frac{1}{t}\ln\mathcal{E}_{3D}^{\ne 0}(t) \le -\frac{8\pi^2\min(\nu,\kappa)}{H^2} + 2\limsup_{T\to\infty}\frac{1}{T}\int_0^T \|\sigma_U(s)\|_\infty\,ds, \tag{14}$$
*and therefore decays exponentially whenever $H < 2\pi\sqrt{\min(\nu,\kappa)/\overline{\|\sigma_U\|_\infty}}$.*

*(c) **Explicit finite-cutoff bound.** If $\mathbf{U}$ is supported on horizontal integer modes $\max(|k_x|, |k_y|) \le K_h$ (as in any $2/3$-dealiased Galerkin truncation, e.g. $K_h = 23$ for $n = 72$ and $K_h = 31$ for $n = 96$ in `solve.cpp`), and obeys the palinstrophy balance (12), then with $S_2(K_h) := \sum_{0 < \max(|k_x|,|k_y|) \le K_h} |\mathbf{k}|^{-2}$,*
$$\limsup_{T\to\infty}\frac{1}{T}\int_0^T \|\sigma_U(s)\|_\infty\,ds \le \frac{1}{2}\sqrt{S_2(K_h)}\,k_+\sqrt{\frac{\epsilon}{\nu}} \tag{15}$$
*(almost surely for white-in-time forcing, deterministically for bounded-power forcing), certifying linear two-dimensionalization for all $N \ge 0$ and $\mathrm{Pr} > 0$ whenever*
$$H < H_{\mathrm{lin}}^{(2)}(K_h) := 2\pi\left(\frac{2\min(\nu,\kappa)\,\nu^{1/2}}{k_+\sqrt{S_2(K_h)\,\epsilon}}\right)^{1/2}. \tag{16}$$

### Proof

For (a), fix any unit vector $\mathbf{e} \in \mathbb{R}^2$. Since $\mathbf{S}_U$ is real symmetric and traceless, $\|\sigma_U\|_\infty = \sup_{\mathbf{x},|\mathbf{e}|=1} |\mathbf{e}^T \mathbf{S}_U(\mathbf{x})\mathbf{e}|$. Computing directly in Fourier space with $\tilde{\mathbf{k}} = \frac{2\pi}{L}\mathbf{k}$,
$$\mathbf{e}^T \mathbf{S}_U(\mathbf{x})\mathbf{e} = \sum_{\mathbf{k}\ne\mathbf{0}} i(\tilde{\mathbf{k}}\cdot\mathbf{e})(\hat{\mathbf{U}}_{\mathbf{k}}\cdot\mathbf{e})\,e^{i\tilde{\mathbf{k}}\cdot\mathbf{x}}.$$
Because $\tilde{\mathbf{k}}\cdot\hat{\mathbf{U}}_{\mathbf{k}} = 0$, letting $\phi$ be the angle between $\mathbf{e}$ and $\tilde{\mathbf{k}}$ gives $|(\tilde{\mathbf{k}}\cdot\mathbf{e})(\hat{\mathbf{U}}_{\mathbf{k}}\cdot\mathbf{e})| = |\tilde{\mathbf{k}}||\hat{\mathbf{U}}_{\mathbf{k}}||\cos\phi\sin\phi| = \frac{1}{2}|\tilde{\mathbf{k}}||\hat{\mathbf{U}}_{\mathbf{k}}||\sin 2\phi| \le \frac{1}{2}|\tilde{\mathbf{k}}||\hat{\mathbf{U}}_{\mathbf{k}}|$. Summing over $\mathbf{k}$ yields (13). For $\mathbf{U} = (\sin y, 0)$ on $\mathbb{T}_{2\pi}^2$, $\hat{U}_{(0,\pm 1)} = \mp i/2$, so the RHS of (13) is $\frac{1}{2}(\frac{1}{2}+\frac{1}{2}) = \frac{1}{2} = \max_y \frac{1}{2}|\cos y| = \|\sigma_U\|_\infty$.

For (b), use the exact linearized energy identity (5) on $\mathcal{E}_{3D}^{\ne 0}$ with $-\langle \mathbf{v}_h, \mathbf{S}_U\mathbf{v}_h\rangle \le \|\sigma_U\|_\infty \|\mathbf{v}_h\|_2^2 \le \|\sigma_U\|_\infty(\|\mathbf{v}_h\|_2^2 + \|\tilde{w}\|_2^2 + \|\tilde{\theta}\|_2^2) = 2\|\sigma_U\|_\infty\mathcal{E}_{3D}^{\ne 0}$ and Poincaré's inequality $-\nu(\|\nabla\mathbf{v}_h\|_2^2 + \|\nabla\tilde{w}\|_2^2) - \kappa\|\nabla\tilde{\theta}\|_2^2 \le -\frac{8\pi^2\min(\nu,\kappa)}{H^2}\mathcal{E}_{3D}^{\ne 0}$. Dividing by $\mathcal{E}_{3D}^{\ne 0}$, integrating over $[0,t]$, and taking $\limsup_{t\to\infty}$ yields (14).

For (c), apply Cauchy–Schwarz to (13) using $\sum_{\mathbf{k}} |\tilde{\mathbf{k}}|^4|\hat{\mathbf{U}}_{\mathbf{k}}|^2 = \|\nabla_h\Omega_U\|_{L^2_{xy}}^2$ (note $2\pi/L$ cancels between $|\tilde{\mathbf{k}}|^{-1}$ and $|\tilde{\mathbf{k}}|^2$):
$$\|\sigma_U(s)\|_\infty \le \frac{1}{2}\left(\sum_{0<\max(|k_x|,|k_y|)\le K_h} \frac{1}{|\mathbf{k}|^2}\right)^{1/2} \|\nabla_h\Omega_U(s)\|_{L^2_{xy}}.$$
Applying Jensen's inequality $\frac{1}{T}\int_0^T \|\nabla_h\Omega_U\|_2\,ds \le \big(\frac{1}{T}\int_0^T \|\nabla_h\Omega_U\|_2^2\,ds\big)^{1/2}$ and (12) gives (15) and (16). $\square$

**Certified evaluations at `PC-002728` parameters** (exact rational sums $S_2(K_h)$ converted to 50-digit `flint.arb`; upper bounds rounded up, lower bounds rounded down):

| Grid | $K_h$ | $S_2(K_h)$ enclosure | $\overline{\|\sigma_U\|_\infty}$ upper bound | $H_{\mathrm{lin}}^{(2)}$ lower bound | $h_{\mathrm{lin}}^{(2)} = H_{\mathrm{lin}}^{(2)}/(2\pi)$ |
|---|---:|---|---:|---:|---:|
| $n = 72$ | $23$ | $[23.113085,\; 23.113086]$ | $\le 172.0862$ | $\ge 0.021420$ | $\ge 0.0034091$ |
| $n = 96$ | $31$ | $[24.953634,\; 24.953635]$ | $\le 178.8068$ | $\ge 0.021013$ | $\ge 0.0033444$ |

Thus $H_{\mathrm{lin}}^{(2)}$ improves $H_{\mathrm{lin}}^{(1)} \ge 0.0004130$ by **more than $50\times$**. Note also a subtle distinction regarding forcing type: under fixed-power broadband/stochastic forcing ($\nu\overline{\|\nabla_h\Omega_U\|_2^2} \le k_+^2\epsilon$), (16) scales as $\ell_f\,\mathrm{Re}^{-3/4}(\ln K_h)^{-1/4}$; only for monochromatic (single-mode) forcing ($\Delta_h\mathbf{f} = -k_f^2\mathbf{f}$) does the sharper Alexakis–Doering vorticity-gradient bound eliminate the $\sqrt{\mathrm{Re}}$ factor: in Gallet & Doering (2015, §5.2), Eq. `condition1Kolm` bounds the interaction parameter $N$ with the squared factor $(1 + \ln\mathrm{Re} + \ln(L/\ell))^2$, whereas Eqs. `condition2Kolm`–`condition2KolmRe` (linear in $1 + \ln\mathrm{Re} + \ln(L/\ell)$) and Benavides & Alexakis (2017, §4, Eq. `lambdacase2`) yield the $H \sim \mathrm{Re}^{-1/2}(\ln\mathrm{Re})^{-1/2}$ scaling.

---

## 3. Theorem 3 — Exact Strong-Stratification ($\mathrm{Fr} \to 0$) Reduction, Uniform Frequency Gap, and Affine $\mathrm{Pr}^{-1}$ Law

Fix a vertical wavenumber $k_z = 2\pi l/H > 0$ ($l \in \mathbb{Z}_{\ge 1}$), viscosity $\nu > 0$, diffusivity $\kappa = \nu/\mathrm{Pr} > 0$, and a smooth planar solution $\mathbf{U}(x,y,t)$ on $\mathbb{T}_L^2$. On every horizontal Fourier mode $\mathbf{k}_h \in \frac{2\pi}{L}\mathbb{Z}^2 \setminus \{\mathbf{0}\}$ (set $k_h = |\mathbf{k}_h|$, $k = \sqrt{k_h^2 + k_z^2}$), introduce the orthonormal Craya–Herring basis:
$$\mathbf{e}_1(\mathbf{k}) = \frac{(k_y, -k_x, 0)}{k_h}, \qquad \mathbf{e}_2(\mathbf{k}) = \frac{(k_x k_z, k_y k_z, -k_h^2)}{k k_h}. \tag{17}$$
Write $\hat{\mathbf{u}}_{\mathbf{k}} = c_{1,\mathbf{k}}\mathbf{e}_1(\mathbf{k}) + c_{2,\mathbf{k}}\mathbf{e}_2(\mathbf{k})$. Because $\mathbf{e}_1\cdot\mathbf{e}_z = 0$ and $\mathbf{e}_2\cdot\mathbf{e}_z = -k_h/k$, the linearized 3D Boussinesq operator decomposes on $H_0 = \ell^2(\frac{2\pi}{L}\mathbb{Z}^2\setminus\{\mathbf{0}\}; \mathbb{C}^3)$ as
$$\partial_t \begin{pmatrix} c_1 \\ c_2 \\ \theta \end{pmatrix} = \begin{pmatrix} L_{11}(t) & L_{12}(t) & 0 \\ L_{21}(t) & L_{22}(t) & -N\Omega_0 \\ 0 & N\Omega_0 & L_{33}(t) \end{pmatrix} \begin{pmatrix} c_1 \\ c_2 \\ \theta \end{pmatrix}, \qquad \Omega_0 = \mathrm{diag}\!\left(\frac{k_h}{\sqrt{k_h^2 + k_z^2}}\right), \tag{18}$$
where we assume $\mathcal{A}_u = \mathcal{A}_\theta = 0$ on the considered $k_z > 0$ modes (which holds in `solve.cpp` for all $h \le 0.20$ since $k_z \ge 5 > 3$), so $L_{11}(t) = \mathcal{L}_{2D}(t) - \nu k_z^2 I$ is **identically** the linearized 2D Navier–Stokes (vortical/Orr–Sommerfeld) tangent operator around $\mathbf{U}(x,y,t)$ shifted by the scalar vertical viscous damping $-\nu k_z^2$, and $L_{33}(t) = -P_{\ne 0}(\mathbf{U}\cdot\nabla_h) + \frac{\nu}{\mathrm{Pr}}(\Delta_h - k_z^2)$. (The excluded $\mathbf{k}_h = \mathbf{0}$ subspace has $w = 0$ identically and evolves by pure diffusion $\partial_t\hat{\mathbf{u}}_{h,0} = -\nu k_z^2\hat{\mathbf{u}}_{h,0}$, $\partial_t\hat{\theta}_0 = -\kappa k_z^2\hat{\theta}_0$.)

**Theorem 3.** *(a) **Uniform positive frequency gap (no small divisors).** For every $\mathbf{k}_h \in \frac{2\pi}{L}\mathbb{Z}^2\setminus\{\mathbf{0}\}$,*
$$\omega_{\mathbf{k}} := N(\Omega_0)_{\mathbf{k}} = N\frac{k_h}{\sqrt{k_h^2 + k_z^2}} \ge \omega_{\min} := \frac{N}{\sqrt{1 + \big(k_z L/(2\pi)\big)^2}} > 0. \tag{19}$$

*(b) **Infinite-dimensional finite-time convergence to the 2D tangent evolution.** Let $c_1^{(0)}(t)$ be a smooth solution of the decoupled 2D tangent equation $\partial_t c_1^{(0)} = L_{11}(t) c_1^{(0)}$, and let $(c_1, c_2, \theta)$ solve (18) (with $\mathcal{A}_u = \mathcal{A}_\theta = 0$ on the considered $k_z > 0$ modes) with purely vortical initial data $c_1(0) = c_1^{(0)}(0)$, $c_2(0) = 0$, $\theta(0) = 0$. Define the slaved-buoyancy remainder $\tilde{\theta} := \theta - (N\Omega_0)^{-1} L_{21}(t) c_1^{(0)}(t)$, the error energy $\mathcal{Y}(t) := \frac{1}{2}\big(\|c_1 - c_1^{(0)}\|_2^2 + \|c_2\|_2^2 + \|\tilde{\theta}\|_2^2\big)$, and the smooth residual $R_0(t) := L_{33}(t)\Omega_0^{-1} L_{21}(t) c_1^{(0)}(t) - \Omega_0^{-1}\partial_t\big(L_{21}(t) c_1^{(0)}(t)\big)$ (note $L_{33}(t)$ contains $-P_{\ne 0}(\mathbf{U}\cdot\nabla_h)$, which couples distinct $|\mathbf{k}_h|$ modes and does not commute with $\Omega_0^{-1}$, whereas $\Omega_0^{-1}$ is time-independent). Then for every $t \ge 0$,*
$$\sqrt{2\mathcal{Y}(t)} \le \frac{1}{N}\exp\!\left(\int_0^t \|\sigma_U(s)\|_\infty\,ds\right)\left(\|\Omega_0^{-1} L_{21}(0) c_1^{(0)}(0)\|_2 + \int_0^t \|R_0(s)\|_2\,ds\right) = O(N^{-1}), \tag{20}$$
*uniformly on finite time intervals $[0, T]$ for fixed $(k_z, \nu, \mathrm{Pr}, L)$ and smooth $\mathbf{U}, c_1^{(0)}$ (with $\|\Omega_0^{-1}\| \le \sqrt{1 + (k_z L/(2\pi))^2}$ explicit and independent of truncation).*

*(c) **Exact $O(N^{-2})$ eigenvalue expansion and affine $\mathrm{Pr}^{-1}$ law (finite-mode Galerkin truncations).** Fix any time-independent planar flow $\mathbf{U}(x,y)$ and any finite-mode truncation of (18) (with $\mathcal{A}_u = \mathcal{A}_\theta = 0$ on the considered $k_z > 0$ modes, such as a fixed Floquet truncation $|m| \le M$ or the $2/3$-dealiased system). Let $\gamma_0$ be a simple isolated eigenvalue of $L_{11} = \mathcal{L}_{2D} - \nu k_z^2 I$ with right/left eigenvectors $r_0, l_0$ normalized by $l_0^H r_0 = 1$. Then for all sufficiently large $N$, the full operator (18) possesses a unique simple eigenvalue $\gamma(N, \mathrm{Pr})$ near $\gamma_0$, which is analytic in $N^{-2}$ and satisfies*
$$\gamma(N, \mathrm{Pr}) = \gamma_0 + \frac{a_0 + b_0\,\mathrm{Pr}^{-1}}{N^2} + O(N^{-4}), \tag{21}$$
*where $A_\theta := -P_{\ne 0}(\mathbf{U}\cdot\nabla_h)$ and*
$$a_0 = \langle l_0,\, L_{12}\Omega_0^{-1}(\gamma_0 I - A_\theta)\Omega_0^{-1} L_{21} r_0\rangle, \qquad b_0 = \nu\langle l_0,\, L_{12}\Omega_0^{-1}(-\Delta_h + k_z^2)\Omega_0^{-1} L_{21} r_0\rangle. \tag{22}$$
*In particular, if $\gamma_0$ is the unique dominant simple real eigenvalue of $\mathcal{L}_{2D}$ with $\lambda_{\max}^{2D} = \gamma_0 + \nu k_z^2 > 0$, then at fixed $\mathrm{Re}$ and $\mathrm{Pr} > 0$,*
$$H_{2D}(N, \mathrm{Pr}) = H_{2D}^{(\infty)}\!\left(1 - \frac{a_0^{(c)} + b_0^{(c)}\,\mathrm{Pr}^{-1}}{2\lambda_{\max}^{2D}\,N^2} + O(N^{-4})\right) \xrightarrow{N\to\infty} H_{2D}^{(\infty)} = 2\pi\sqrt{\frac{\nu}{\lambda_{\max}^{2D}}} > 0, \tag{23}$$
*strictly positive and independent of both $\mathrm{Fr}$ and $\mathrm{Pr}$ in the limit (in sharp contrast to $H_{3D} \propto \ell_f\,\mathrm{Fr} \to 0$ in Sozza et al. 2015).*

### Proof

**(a)** The function $s \mapsto s/\sqrt{s^2 + k_z^2}$ is strictly increasing on $(0,\infty)$, and every $\mathbf{k}_h \in \frac{2\pi}{L}\mathbb{Z}^2\setminus\{\mathbf{0}\}$ satisfies $k_h \ge 2\pi/L$, yielding (19). Note the contrast with $B_0 k_z$ in low-$Rm$ MHD (Gallet & Doering 2015): here $\omega_{\mathbf{k}}$ depends on the aspect ratio $k_h/k_z$, so when $k_z \gg k_f$ the relevant wave frequency at the forcing scale is $N k_f / k_z \approx (H/\ell_f)/\mathrm{Fr}$ rather than $N$.

**(b)** Set $\delta c_1 := c_1 - c_1^{(0)}$. Direct differentiation of $\tilde{\theta} = \theta - (N\Omega_0)^{-1} L_{21} c_1^{(0)}$ using (18) and $\partial_t c_1^{(0)} = L_{11} c_1^{(0)}$ gives the exact system
$$\begin{aligned}
\partial_t \delta c_1 &= L_{11}\delta c_1 + L_{12} c_2, \\
\partial_t c_2 &= -N\Omega_0\tilde{\theta} + L_{22} c_2 + L_{21}\delta c_1, \\
\partial_t \tilde{\theta} &= N\Omega_0 c_2 + L_{33}\tilde{\theta} + N^{-1} R_0(t).
\end{aligned}$$
Take the real part of the $H_0$ inner product with $(\delta c_1, c_2, \tilde{\theta})$:
1. The fast buoyancy terms $-N\langle c_2, \Omega_0\tilde{\theta}\rangle + N\langle\tilde{\theta}, \Omega_0 c_2\rangle = 0$ cancel identically because $\Omega_0$ is real diagonal.
2. Under $\mathcal{A}_u = 0$ on the considered $k_z > 0$ modes, the velocity block $L_{11}+L_{12}+L_{21}+L_{22}$ on $\delta\mathbf{u} = \delta c_1\mathbf{e}_1 + c_2\mathbf{e}_2$ is precisely the exact divergence-free linearized Navier–Stokes operator $-P(\mathbf{U}\cdot\nabla)\delta\mathbf{u} - P(\delta\mathbf{u}\cdot\nabla)\mathbf{U} + \nu(\Delta_h - k_z^2)\delta\mathbf{u}$, so its quadratic form equals $-\nu\|\nabla\delta\mathbf{u}\|_2^2 - \langle\delta\mathbf{u}_h, \mathbf{S}_U\delta\mathbf{u}_h\rangle \le \|\sigma_U\|_\infty\|\delta\mathbf{u}\|_2^2$. (If nonnegative Fourier-diagonal drag $\mathcal{A}_u, \mathcal{A}_\theta \ge 0$ acts on $k_z > 0$ modes, it adds nonpositive damping here and shifts $L_{33}$ by $-\mathcal{A}_\theta$.)
3. Because $-(\mathbf{U}\cdot\nabla_h)$ is skew-adjoint, $\mathrm{Re}\langle\tilde{\theta}, L_{33}\tilde{\theta}\rangle = -\kappa\|\nabla\tilde{\theta}\|_2^2 \le 0$.
Therefore $\frac{d\mathcal{Y}}{dt} \le 2\|\sigma_U(t)\|_\infty\mathcal{Y}(t) + N^{-1}\|R_0(t)\|_2\sqrt{2\mathcal{Y}(t)}$. Dividing by $\sqrt{2\mathcal{Y}}$ (with standard $\sqrt{2\mathcal{Y}+\delta^2}$ regularization and $\delta\downarrow 0$) and applying Gronwall's lemma gives (20), using $\delta c_1(0) = c_2(0) = 0$ and $\tilde{\theta}(0) = -(N\Omega_0)^{-1} L_{21}(0) c_1^{(0)}(0)$.

**(c)** On any finite-mode truncation, write the eigenvalue problem $(\gamma I - \mathcal{L}(N))(c_1, c_2, \theta)^T = 0$ as the exact Schur complement for $c_1$:
$$\big(\gamma I - L_{11} - S_N(\gamma)\big) c_1 = 0, \qquad S_N(\gamma) := L_{12}\big[\mathcal{W}_N(\gamma)^{-1}\big]_{11} L_{21},$$
where $\mathcal{W}_N(\gamma) = \begin{pmatrix} A & N\Omega_0 \\ -N\Omega_0 & B \end{pmatrix}$ with $A = \gamma I - L_{22}$, $B = \gamma I - L_{33}$. Direct block multiplication yields the exact identity
$$\begin{pmatrix} A & N\Omega_0 \\ -N\Omega_0 & B \end{pmatrix} \begin{pmatrix} N^{-2}\Omega_0^{-1} B\Omega_0^{-1} & -N^{-1}\Omega_0^{-1} \\ N^{-1}\Omega_0^{-1} & N^{-2}\Omega_0^{-1} A\Omega_0^{-1} \end{pmatrix} = I + \frac{1}{N^2}\begin{pmatrix} A\Omega_0^{-1} B\Omega_0^{-1} & 0 \\ 0 & B\Omega_0^{-1} A\Omega_0^{-1} \end{pmatrix}.$$
Since $A, B, \Omega_0^{-1}$ are bounded on the finite-mode truncation, inverting the RHS by Neumann series for sufficiently large $N$ shows that $[\mathcal{W}_N(\gamma)^{-1}]_{11} = N^{-2}\Omega_0^{-1}(\gamma I - L_{33})\Omega_0^{-1} + O(N^{-4})$, analytic in $N^{-2}$ uniformly near $\gamma_0$. Applying the analytic implicit function theorem (or standard simple-eigenvalue perturbation theory) to $F(\gamma, \varepsilon) = \gamma - \gamma_0 - l_0^H S_{\varepsilon^{-1/2}}(\gamma) r_0 + O(\varepsilon^2)$ with $\varepsilon = N^{-2}$ gives (21)–(22), since $\gamma_0 I - L_{33} = (\gamma_0 I - A_\theta) + \nu\mathrm{Pr}^{-1}(-\Delta_h + k_z^2)$. Finally, because $k_z$ enters $L_{11} = \mathcal{L}_{2D} - \nu k_z^2 I$ **purely** as the scalar shift $-\nu k_z^2 I$ ($\mathbf{e}_1$ is independent of $k_z$), $\partial_{k_z}\gamma_0 = -2\nu k_{z,c}^{(\infty)}$ identically; solving $\gamma(k_z, N, \mathrm{Pr}) = 0$ via the implicit function theorem gives $k_{z,c} = k_{z,c}^{(\infty)}\big(1 + c_2^{(c)}/(2\lambda_{\max}^{2D} N^2) + O(N^{-4})\big)$, hence (23) since $H_{2D} = 2\pi/k_{z,c}$. $\square$

### Numerical verification of (21)–(22) on Kolmogorov flow

For $\mathbf{U} = (0.5\sin(6y), 0)$, $\nu = 0.002$, $(k_x, k_{y0}) = (3, 0)$, truncation $M = 10$ (independently cross-checked against a complex Cartesian divergence-free projected Jacobian to max difference `5.77e-15`):
- Uniform frequency gaps: $\omega_{\min}/N \ge 0.07974522$ ($k_z = 12.5$) and $\ge 0.04495450$ ($k_z = 200/9$).
- At $k_z = 12.5$: $\gamma_0 = +0.42438777$, $a_0 = -3.75956$, $b_0 = -2.50768$, $\mathrm{Pr}_* = -b_0/a_0 = -0.6670$ (all $\mathrm{Pr} > 0$ have $c_2 < 0$), max relative error vs. full eigenvalues at $N = 1000$ across $\mathrm{Pr} \in \{0.1, 0.5, 1, 10, 50, 100\}$ is `2.33e-05`.
- At $k_z = 19.194892 \approx k_{z,c}^{(\infty)}$: $\gamma_0 = +0.00000001$, $a_0 = -2.81262$, $b_0 = -11.96579$, $\mathrm{Pr}_* = -4.2543$, max relative error `8.07e-05`.
- At $k_z = 200/9$ ($h = 0.045$): $\gamma_0 = -0.25076655 < 0$, $a_0 = +1.02372 > 0$, $b_0 = -20.83129 < 0$, predicting an exact sign reversal at $\mathrm{Pr}_* = +20.3486$ (max relative error `1.30e-04`).

---

## 4. Theorem 4 — Certified Infinite-Dimensional Spectral Enclosures for Kolmogorov Flow and Complete Audit of `jobs/PC-2728/`

### 4.1 Infinite-dimensional spectral theorem (no truncation assumptions)

Fix the steady monochromatic planar Kolmogorov flow $\mathbf{U}(x,y) = (A\sin(k_f y), 0)$ with $A = 0.5$, $k_f = 6$, $\nu = 0.002$ on $\mathbb{T}_{2\pi}^2 \times \mathbb{T}_H$. By periodicity in $x$ and $y$, every vertically varying Fourier perturbation with $k_z = 2\pi l/H > 0$ ($l \in \mathbb{Z}_{\ge 1}$) splits into decoupled Bloch sectors $(k_x, k_{y0}) \in \mathbb{Z} \times \{0, 1, \dots, k_f - 1\}$ with $k_y = k_{y0} + m k_f$, $m \in \mathbb{Z}$. For $k_x = 0$, $(\mathbf{U}\cdot\nabla) = 0$ so the system is triangular with all spectrum in $\mathrm{Re}\,\lambda \le -\min(\nu,\kappa)k_z^2 < 0$. By complex conjugation, sectors $(-k_x, -k_{y0})$ share identical real parts with $(k_x, k_{y0})$. For each $k_x \ge 1$, the Craya–Herring operator $\mathcal{L}$ on $\ell^2(\mathbb{Z}; \mathbb{C}^3)$ (with $k_h^2 \ge 1$ everywhere) is **purely real** after noting $-i k_x \cdot (\pm A/(2i)) = \mp A k_x / 2$, and block-tridiagonal ($\mathcal{L} = \mathcal{D} + \mathcal{B}$, coupling only $m \leftrightarrow m \pm 1$) with:
- symmetric part on velocity bounded above by $b_{\mathrm{sym}} - \nu k_m^2$, where $b_{\mathrm{sym}} = |A|k_f/2 = 1.5$ (exact, independent of $k_x$, because $-(\mathbf{U}\cdot\nabla)$ is skew-adjoint), and symmetric part on buoyancy bounded above by $-\kappa k_m^2$ (zero shear term);
- off-diagonal block norms $\|B_{m, m\pm 1}^u\|_2 \le b_u := |A|(|k_x|+k_f)/2$ on velocity rows and $\|B_{m, m\pm 1}^\theta\|_2 \le b_\theta := |A||k_x|/2$ on the buoyancy row.

**Certification lemmas (verified in 50-digit `flint.arb` ball arithmetic):**
1. *Stability lemma (infinite-dimensional weighted Lyapunov).* Split $\ell^2 = V_M \oplus V_M^\perp$, $V_M = \{|m| \le M\}$. Given $P_1 = P_1^T \succ 0$ on $V_M$ and $w > 0$, let $P = \mathrm{diag}(P_1, w I)$. If $Q_1 := -(L_{11}^T P_1 + P_1 L_{11} + 2c P_1) \succeq \lambda_q I$ ($\lambda_q > 0$, verified via certified Cholesky residual $\|I - L_{\mathrm{inv}} L_{\mathrm{ap}}\|_F < 1$ and $\|L_{\mathrm{inv}} H L_{\mathrm{inv}}^T - I\|_F < 1$), tail damping $q_2 := 2\min(\nu k_{\mathrm{tail}}^2 - b_{\mathrm{sym}} - c, \kappa k_{\mathrm{tail}}^2 - c) > 0$, and either $q_2\lambda_q > 4\|P_1 L_{12}\|_2 b_u$ (optimal $w$) or $q_2\lambda_q > (\|(P_1 - I)_{\mathrm{bdry}}\|_2 b_u + b_{\mathrm{sym}})^2$ ($w = 1$, using exact skew-adjoint cancellation $L_{12}^{\mathrm{adv}} + (L_{21}^{\mathrm{adv}})^T = 0$), then $\mathcal{L}^T P + P\mathcal{L} \preceq -2c P$ on all of $\ell^2$, proving $\sup\mathrm{Re}\,\sigma(\mathcal{L}) \le -c < 0$.
   In particular, for $\min(\nu,\kappa)(k_x^2 + k_z^2) > b_{\mathrm{sym}} + c$, the trivial choice $P = I$ certifies stability across all $k_x > \sqrt{(b_{\mathrm{sym}} + c)/\min(\nu,\kappa) - k_z^2}$ automatically.
2. *Eigenvalue-enclosure lemma (orthogonal Schur + operator Rouché).* On $V_M$, compute a nearly orthogonal real Schur matrix $Z$ isolating the rightmost simple real eigenvalue at index $0$, verify $\|Z^T Z - I\|_F = \varepsilon_z < 10^{-2}$, and write $T = Z^{-1} L_{11} Z = \begin{pmatrix} \lambda_0 & u^T \\ w & T_{22} \end{pmatrix}$ accounting rigorously for the similarity error $t_{\mathrm{err}} = \frac{\varepsilon_z}{1-\varepsilon_z}\|Z^T L_{11} Z\|_2$. Certify the full infinite-dimensional complement $\mathcal{L}_c$ on $\mathbb{R}^{d-1} \oplus V_M^\perp$ against the vertical line $\mathrm{Re}\,z = \mu - \rho$ via a weighted Lyapunov matrix $P_c = \mathrm{diag}(P_{22}, w I_u, w I_\theta)$ using a **single** exact positive scalar tail weight $w_u = w_\theta = w > 0$ (chosen as the exact binary-rational scalar $w = w_{\mathrm{eq}} := \sqrt{(n_{P,u}/n_{L,u})(n_{P,\theta}/n_{L,\theta})}$) while still separating the tail dissipation rates $(q_{2,u}, q_{2,\theta})$ and boundary coupling norms $(b_u, b_\theta)$ to handle high $\mathrm{Pr}$. Because the tail buoyancy operator couples $c_2$ and $\theta$ with skew-symmetric entries $\pm N\Omega_{0,m}$ ($0 < \Omega_{0,m} < 1$), $Q_c := -((\mathcal{L}_c - (\mu-\rho)I)^T P_c + P_c(\mathcal{L}_c - (\mu-\rho)I))$ carries the off-diagonal tail block $(w_u - w_\theta) N\Omega_{0,m}$; setting $w_u = w_\theta = w$ cancels this block **identically** (whereas unequal weights $w_u \ne w_\theta$ require including $-|w_u - w_\theta|\,|N|$ in $M_3$ and fail SPD at $M = 22$ and $M = 32$). Consequently, the lower-bound matrix
   $$M_3(w) = \begin{pmatrix} \lambda_q & -(n_{P,u} + w n_{L,u}) & -(n_{P,\theta} + w n_{L,\theta}) \\ -(n_{P,u} + w n_{L,u}) & w q_{2,u} & 0 \\ -(n_{P,\theta} + w n_{L,\theta}) & 0 & w q_{2,\theta} \end{pmatrix}$$
   satisfies the exact Schur condition
   $$\lambda_q > \frac{(n_{P,u} + w n_{L,u})^2}{w q_{2,u}} + \frac{(n_{P,\theta} + w n_{L,\theta})^2}{w q_{2,\theta}},$$
   and verifying $M_3(w) - \varepsilon_c I \succ 0$ ($\varepsilon_c > 0$) in 50-digit `flint.arb` yields $Q_c \succeq \varepsilon_c I$ and the certified uniform resolvent bound $\|(zI - \mathcal{L}_c)^{-1}\|_2 \le R_c = 2\max(\|P_{22}\|_2, w)/\varepsilon_c$ for all $\mathrm{Re}\,z \ge \mu - \rho$. (In the `vort_only` $N = \infty$ case there is no buoyancy subspace and $P_c = \mathrm{diag}(P_{22}, w_u I_u)$ reduces to the $2\times 2$ matrix $M_2$.) If $|\lambda_0 - \mu| + t_{\mathrm{err}} < \rho$ and the Schur-complement Rouché ratio
   $$\frac{\|u_{\mathrm{full}}\|_2\, R_c\, \|w_{\mathrm{full}}\|_2}{\rho - |\lambda_0 - \mu| - t_{\mathrm{err}}} < 1,$$
   then by analytic Rouché homotopy of the Riesz projection on $|z - \mu| = \rho$, the infinite-dimensional operator $\mathcal{L}$ possesses a unique eigenvalue in the disk $|z - \mu| < \rho$; by real symmetry, this eigenvalue is strictly real and lies in $[\mu - \rho, \mu + \rho]$.

**Theorem 4 (Certified results for $\mathbf{U} = (0.5\sin(6y), 0)$, $\nu = 0.002$).**

*(a) **Strict stratification destabilization at $k_z = 12.5$ ($h = 0.08$, $\mathrm{Pr} = 1$).***
- At $N = 0$: **all** triply periodic modes ($k_x \in \mathbb{Z}$, $k_{y0} \in \{0,\dots,5\}$, $m \in \mathbb{Z}$) are certified strictly stable with $\sup\mathrm{Re}\,\sigma(\mathcal{L}) \le -0.001 < 0$ (`144/144` Lyapunov blocks for $1 \le k_x \le 24$, and energy bound for $k_x \ge 25$).
- At $N = 8, 15, 50, \infty$: sector $(k_x, k_{y0}) = (3, 0)$ is certified strictly unstable:

| $N$ | Certified $\gamma \in [\gamma_-, \gamma_+]$ | Rouché ratio upper bound |
|---:|---|---:|
| $8$ | $[+0.333298,\; +0.333301]$ | $\le 0.001748$ |
| $15$ | $[+0.397164,\; +0.397167]$ | $\le 0.001223$ |
| $50$ | $[+0.421885,\; +0.421888]$ | $\le 0.001037$ |
| $\infty$ (2D tangent) | $[+0.424386,\; +0.424389]$ | $\le 0.000765$ |

*(b) **Certified $H_{2D}$ brackets at $\mathrm{Pr} = 1$ (all $k_x \in \mathbb{Z}$, $k_{y0} \in \{0,\dots,5\}$, and all vertical harmonics $l \ge 1$ at $k_{z,\mathrm{hi}}$).***

| $N$ | $k_{z,\mathrm{lo}}$ | Certified $\gamma(k_{z,\mathrm{lo}})$ | $k_{z,\mathrm{hi}}$ | Certified harmonics at $k_{z,\mathrm{hi}}$ | Certified $H_{2D}$ bracket |
|---:|---:|---|---:|---|---|
| $0$ | $107/20 = 5.35$ | $[+0.012556,\; +0.012577]$ ($k_x=2$) | $109/20 = 5.45$ | $l=1$: $156$, $l=2$: $150$, $l=3$: $126$, $l=4$: $96$, $l=5$: $12$; $l \ge 6$ energy | $[1.15287,\; 1.17443]$ |
| $8$ | $339/20 = 16.95$ | $[+0.002900,\; +0.002921]$ ($k_x=3$) | $341/20 = 17.05$ | $l=1$: $126$; $l \ge 2$ energy | $[0.36851,\; 0.37069]$ |
| $15$ | $92/5 = 18.40$ | $[+0.002280,\; +0.002301]$ ($k_x=3$) | $37/2 = 18.50$ | $l=1$: $120$; $l \ge 2$ energy | $[0.33963,\; 0.34148]$ |
| $\infty$ | $383/20 = 19.15$ | $[+0.003432,\; +0.003453]$ ($k_x=3$) | $77/4 = 19.25$ | $l=1$: $114$; all $l \ge 2$ exact scalar shift | $[0.32639,\; 0.32811]$ |

*(At $N = \infty$, $k_z$ enters purely as $-\nu k_z^2 I$, so the bracket holds strictly for every $H \le 0.32639$; for finite $N \in \{0, 8, 15\}$, it rigorously establishes an unstable mode at $H = 2\pi/k_{z,\mathrm{lo}}$ and strict stability of all harmonics $l \ge 1$ at $H = 2\pi/k_{z,\mathrm{hi}}$, a $>3.1\times$ reduction from $N = 0$ to $N = \infty$.)*

*(c) **Certified $\mathrm{Pr}^{-1}$ sign reversal at $(k_x, k_{y0}) = (3, 0)$, $k_z = 200/9$ ($h = 0.045$).***

| Case | $M$ | Certified $\gamma \in [\gamma_-, \gamma_+]$ | Rouché ratio upper bound |
|---|---:|---|---:|
| $N = 50$, $\mathrm{Pr} = 1$ | $12$ | $[-0.258636,\; -0.258633]$ | $\le 0.001139$ |
| $N = \infty$ (2D tangent) | $12$ | $[-0.250768,\; -0.250765]$ | $\le 0.000787$ |
| $N = 50$, $\mathrm{Pr} = 50$ | $22$ | $[-0.250534,\; -0.250531]$ | $\le 0.001752$ |
| $N = 50$, $\mathrm{Pr} = 100$ | $32$ | $[-0.250451,\; -0.250448]$ | $\le 0.005532$ |

The strictly separated intervals certify $\gamma(50, 1) < \gamma(\infty) < \gamma(50, 50) < \gamma(50, 100)$, directly confirming the Theorem 3 sign flip across $\mathrm{Pr}_* \approx 20.35$.

### 4.2 Complete forensic audit of `jobs/PC-2728/` (4 shards, 512 runs, 14,336 samples)

**Raw manifest** (total `results_*.json` = `21,721,968` raw bytes; `failed = 0`; `512/512` reached $T = 19$):

| File | Raw bytes | SHA-256 |
|---|---:|---|
| `results_0.json` | `6104252` | `b41bbf806fc89fb829616a5602338fe032222d591acf0d94bf5434505998560a` |
| `results_1.json` | `4749716` | `ceabbc7cf412c004129cb2d13b16c4ce2cd38332ff9c1fe7b62601261151f51b` |
| `results_2.json` | `6112377` | `aee41fb2b3eb25614a51e54047ba6e8f82ef76712b599271d59e3ff42ddd9891` |
| `results_3.json` | `4755623` | `6a41ecd54c796f43cfdebb5b6bf8751ba76e38c9ed414dbb964bcc7c71a56748` |
| `solve.cpp` | `14881` | `098afe8ab631060429218c6ac3f72334049adcb5c4e5c5eba13a129b857e1698` |
| `problem.json` | `2209` | `3e45ba2608a8fa2b0acc1275e1bea03d9c759fb9dc1c61e008201ecf10f6b00a` |
| `README.md` | `1632` | `a7909f592a5793f00dbf542d7de58e53a7a3ae63d578708e3cd36a483b200ae0` |

**Fine-grid ($n = 96$, $n_z = 24$, $l_{\max} = 7$, $k_{xy,\max} = 31$, 32 reps each) summary** (exact even-sample medians $(s_{(16)}+s_{(17)})/2$):

| `ci` | $N$ | $h$ | $H$ | $\nu k_{z,1}^2$ | $\mathrm{Re}_b$ | $E_{\mathrm{wave}}(19)$ med | $\gamma_{\mathrm{win}}$ mean$\pm$SE | $\Delta_{72\to 96}$ | $\Pi_{\mathrm{low}}$ | $T_{\to k_z=0}$ | `up_last4` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `8` | `0.045` | `0.2827` | `0.9877` | `125/64` | `0.02323` | `0.8192±0.0457` | `+7.02%` | `-0.1225` | `-0.0773` | `24/32` |
| `1` | `8` | `0.080` | `0.5027` | `0.3125` | `125/64` | `0.11896` | `1.1469±0.0349` | `+10.75%` | `+0.0082` | `-0.2145` | `14/32` |
| `2` | `8` | `0.120` | `0.7540` | `0.1389` | `125/64` | `0.17813` | `1.1204±0.0273` | `+7.37%` | `+0.0054` | `-0.2187` | `16/32` |
| `3` | `8` | `0.200` | `1.2566` | `0.0500` | `125/64` | `0.25193` | `0.9617±0.0142` | `+7.12%` | `+0.0097` | `-0.2295` | `8/32` |
| `4` | `15` | `0.045` | `0.2827` | `0.9877` | `5/9` | `0.01935` | `0.6489±0.0354` | `-0.26%` | `-0.1446` | `-0.0519` | `24/32` |
| `5` | `15` | `0.080` | `0.5027` | `0.3125` | `5/9` | `0.14449` | `1.0926±0.0359` | `+4.65%` | `+0.0030` | `-0.2183` | `13/32` |
| `6` | `15` | `0.120` | `0.7540` | `0.1389` | `5/9` | `0.21824` | `1.0393±0.0286` | `+8.56%` | `+0.0045` | `-0.2245` | `13/32` |
| `7` | `15` | `0.200` | `1.2566` | `0.0500` | `5/9` | `0.29607` | `0.9494±0.0173` | `+11.44%` | `+0.0141` | `-0.2425` | `3/32` |

*(Here $\Delta_{72\to 96} = (\gamma_{72}-\gamma_{96})/\gamma_{96}$; `up_last4` counts realizations with $E_{\mathrm{wave}}(t_{28}) > E_{\mathrm{wave}}(t_{25})$.)*

**Code and dataset findings (all verified directly in `solve.cpp` and all 512 runs):**
1. **All 512/512 runs are strictly supercritical (miss $H_{2D}$ entirely).** Seeded at $E_{\mathrm{wave}}(0) = 10^{-10}$, every run grows by $10^7$–$10^9$ into $[1.18\times 10^{-3},\; 3.67\times 10^{-1}]$ with zero decaying realizations (exact range $[1.184242\times 10^{-3},\; 3.661774\times 10^{-1}]$ across all 512 runs including both $n=72$ and $n=96$). Meanwhile $h_{\mathrm{lin}}^{(2)} \ge 0.0033444$ leaves more than a decade gap below the thinnest simulated depth $h = 0.045$.
2. **Low buoyancy Reynolds number.** Exactly $\mathrm{Re}_b = \epsilon/(\nu N^2) = 125/64 \approx 1.9531$ ($N = 8$) and $5/9 \approx 0.5556$ ($N = 15$), placing the runs in the viscously controlled stratified regime rather than $\mathrm{Re}_b \gg 1$. (Under $\ell_f = 1/k_f = 1/6$: $\mathrm{Re} \approx 28.89$, $\mathrm{Fr} \approx 0.2600, 0.1387$; under $\ell_f = 2\pi/k_f = \pi/3$: $\mathrm{Re} \approx 334.96$, $\mathrm{Fr} \approx 0.0764, 0.0407$.)
3. **Stale JSON metadata bug (`solve.cpp` lines 29 vs. 36).** `eta = nu` is assigned *before* `switch(pc)` resets `nu = 0.002`, so every JSON header records stale `eta = 0.012 * 0.65^(case%4)` (`0.012, 0.0078, 0.00507, 0.0032955`). Because `magnetic = false`, `eta` is unused and buoyancy (`j=6`) diffuses at `nu = 0.002`, so the effective Prandtl number is $\mathrm{Pr} = 1$.
4. **First-order dissipation quadrature vs. machine-precision incompressibility.** Across all 14,336 samples, `div_max <= 5.34e-15`, while `vis` and `drag` are integrated only at RK3 stage 0 (`solve.cpp` line 193), producing `max |budget_error| = 1.873e-03` (relative `3.819e-04`).
5. **Drag applied to buoyancy and vertical velocity (`solve.cpp` line 192).** `mag = false` for `j = 6`, so linear drag `0.2` acts on `(u, v, w, theta)` for $|\mathbf{k}| < 3$. For $h \le 0.20$ every $l \ge 1$ mode has $k_z \ge 5 > 3$, so drag acts strictly on $k_z = 0$ modes (including $\overline{w}, \overline{\theta}$ once nonlinearly pumped).
6. **Non-stationarity and diagnostic limitations.** Base planar kinetic energy spins up from `0.35` to `~1.1` during the linear growth window; at `h = 0.045, N = 15` (`n = 96`), `24/32` fine-grid realizations are still growing over the last 4 samples `t[24..27]` (mean half-log slope `+0.2050`), and the OLS half-log slope over the last 5 samples `t[23..27]` is `+0.2315`. Moreover, `E_wave` excludes potential energy $E_p$ and $k_z = 0$ vertical motion, and the run performs a single finite-amplitude evolution without repeated tangent renormalization.
7. **Grid sensitivity and resolution.** Coarse-to-fine ($n=72, n_z=18, l_{\max}=5$ vs. $n=96, n_z=24, l_{\max}=7$) growth-rate shifts reach `+10.75%` (`ci=1`) and `+11.44%` (`ci=7`). At $n = 96$, $k_{xy}\eta_{\mathrm{vis}} \approx 0.40$–$0.49$ and $k_z\eta_{\mathrm{vis}} \approx 0.45$–$2.45$, with final-sample top-20% dissipation fractions up to `0.024` (`n=96`) and `0.069` (`n=72`).
8. **Minor diagnostic boundary inconsistency (`solve.cpp` lines 184 vs. 206).** `islow` uses `<` for `trueLow` and `<=` for `low` at $(k_f - 0.6)^2 = 29.16$; harmless here because no mode hits $29.16$ exactly for $h \in \{0.045, 0.08, 0.12, 0.20\}$.
9. **Inverse-cascade collapse signature.** At $h = 0.045$ (`ci=0, 4`), $E_{\mathrm{wave}}(19) \approx 0.02$ leaves the flow $\sim 97\%$ planar with strong upscale transfer ($\Pi_{\mathrm{low}} = -0.1225, -0.1446$); by $h = 0.08$, $\Pi_{\mathrm{low}}$ flips positive (`+0.0082, +0.0030`) and $T_{\to k_z=0}$ drops to `~-0.22`, draining $\sim 88\%$ of input into 3D modes.
10. **Exploratory remark on base-flow topology (not a certified theorem).** An exploratory $n = 32$ 2D-base + $l=1$ tangent-renormalization diagnostic matching `PC-2728`'s stochastic forcing parameters (recorded in `log.md`, separate from Theorems 1–4) gave $\lambda_{\max}^{2D} \approx 1.38$ and $\gamma(h=0.045) \approx +1.37\,(N=0) > +1.15\,(N=8) > +0.88\,(N=15) > +0.49\,(N=50) \to \lambda_{\max}^{2D} - \nu/h^2 \approx +0.39\,(N\to\infty)$, with `Evort/Ek` rising from `0.44` to `0.91` and `h_2D` near `0.031` ($N=15$) / `0.038` ($N\to\infty$), both below `0.045`. Combined with Theorem 4 (where stratification *destabilizes* parallel Kolmogorov shear, dropping $H_{2D}$ from $[1.15287, 1.17443]$ at $N=0$ to $[0.32639, 0.32811]$ at $N=\infty$), this indicates that even the **sign** of $H_{2D}(\mathrm{Fr}) - H_{2D}(\infty)$ depends on base-flow topology (stabilizing hyperbolic/strain-dominated chaotic flow vs. destabilizing parallel shear flow).

---

## 5. What Remains Open

1. Determining the exact critical thickness $H_{2D}(\mathrm{Fr}, \mathrm{Re}, \mathrm{Pr})$ for the stochastically forced turbulent Boussinesq flow (requiring repeated tangent renormalization at $h < 0.045$, higher horizontal/vertical resolution, longer stationarity windows, and $\mathrm{Re}_b \gg 1$ sweeps).
2. Determining whether the nonlinear onset of sustained 3D energy coincides with the linear threshold (no subcriticality/bistability) or lies above it.
3. Measuring and proving the scaling exponent of $\mathcal{E}_{3D}$ near $H_{2D}$ (testing whether multiplicative-noise universality as in unstratified thin layers survives stratification and internal gravity waves).
4. Sharpening the $H_{\mathrm{lin}}^{(2)}$ exponent from $\mathrm{Re}^{-3/4}(\ln K_h)^{-1/4}$ to $\mathrm{Re}^{-1/2}(\ln\mathrm{Re})^{-1/2}$ for broadband stochastic forcing without a finite horizontal cutoff $K_h$.

---

## 6. Verified References

1. A. Alexakis, *Quasi-two-dimensional turbulence*, Rev. Mod. Plasma Phys. **7**, 31 (2023), doi:10.1007/s41614-023-00134-3, https://arxiv.org/abs/2411.08633. (Founding source for `PC-002728`; §3.1 and §4.2 consulted.)
2. A. van Kan, *Phase transitions in anisotropic turbulence*, Chaos **34**, 122103 (2024), doi:10.1063/5.0232179, https://arxiv.org/abs/2408.02844. (Founding restatement for `PC-002728`; §§III.A, III.C, and VI consulted.)
3. A. Sozza, G. Boffetta, P. Muratore-Ginanneschi, and S. Musacchio, *Dimensional transition of energy cascades in stably stratified forced thin fluid layers*, Phys. Fluids **27**, 035112 (2015), doi:10.1063/1.4915074, https://arxiv.org/abs/1405.7824. (§3 Eq. `eq:ratio_fr` consulted.)
4. B. Gallet and C. R. Doering, *Exact two-dimensionalization of low-magnetic-Reynolds-number flows subject to a strong magnetic field*, J. Fluid Mech. **773**, 154–177 (2015), doi:10.1017/jfm.2015.232, https://arxiv.org/abs/1505.05662. (§§3–5, Eqs. `criterionAbs`, `bndLinfty`, `condition1Kolm`, `condition2Kolm` consulted.)
5. B. Gallet, *Exact two-dimensionalization of rapidly rotating large-Reynolds-number flows*, J. Fluid Mech. **783**, 412–447 (2015), doi:10.1017/jfm.2015.569, https://arxiv.org/abs/1510.06592. (Bibliographic/scope context only.)
6. S. J. Benavides and A. Alexakis, *Critical transitions in thin layer turbulence*, J. Fluid Mech. **822**, 364–385 (2017), doi:10.1017/jfm.2017.293, https://arxiv.org/abs/1701.05162. (§4 Eqs. `hami`, `Qcri_nonlin`, `lambdacase2` consulted.)
7. A. Alexakis, F. Pétrélis, S. J. Benavides, and K. Seshasayanan, *Symmetry breaking in a turbulent environment*, Phys. Rev. Fluids **6**, 024605 (2021), doi:10.1103/physrevfluids.6.024605, https://arxiv.org/abs/2102.03618. (Model setup Eqs. (1)–(2) consulted.)
