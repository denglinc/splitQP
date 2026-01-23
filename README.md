# splitQP

![One QP written twice: same optimum, 7256 ADMM iterations against 23.](assets/preconditioning.png)

<p align="center"><sub><em>Four runs on the same rotated-box quadratic program — same objective, same feasible
set, same optimum. Raw coordinates with rows scaled 100× apart take 7256 ADMM steps
under the default scalar ρ and 174 under the best scalar on a 49-point grid.
Equilibrating the rows — or passing the exact diagonal penalty
<code>splitqp.row_metric(A, l, u, rho=1.0)</code> — solves the identical trajectory in 23.</em></sub></p>

`splitQP` is a compact float64 JAX operator-splitting solver built around one structural
bet: **factor once, solve an entire family**. `Solver(P, A)` computes the Cholesky
factor of $H = P + \sigma I + A^\top \mathrm{diag}(\rho) A$ at construction and reuses
that single factor across every ADMM step, every varying $(q, l, u)$ vector, and every
member of a batch or warm-started horizon sequence. Once the factorization is paid for,
the penalty metric is what governs convergence.

For the full four-act derivation — cached-Cholesky box-QP ADMM, Moreau box-normal
identity, explicit proportional–integral feedback (`PIPGeq`, conic `PIPG`, `xPIPG`),
infeasibility certificates, and projection-compatible preconditioning — see the companion
essay
[*ADMM and Proportional–Integral Projected Gradient Methods*](https://denglinc.github.io/blog/admm-and-pipg/).

## quick start

Two executable notebooks are committed with their ledgers, assertions, and the two
figures on this page:

- [`Preconditioning.ipynb`](Preconditioning.ipynb) solves a 24-member parametric QP
  family off one Cholesky factorization (`solve`, `solve_batch`, `solve_sequence`), then
  dissects the `7256 vs. 174 vs. 23` row-metric equivalence above.
- [`pipg/PIPG.ipynb`](pipg/PIPG.ipynb), *Factorization or Feedback? From ADMM to PIPG*,
  keeps `splitQP` unchanged and asks when the cached Cholesky solve should give way to
  factorization-free proportional–integral projected gradient (`PIPGeq`, second-order-cone
  `xPIPG`, minimal-displacement infeasibility detection, and QR / hypersphere
  preconditioning).

To run the notebooks or local benchmark with Python $\ge 3.12$ and
[uv](https://docs.astral.sh/uv/):

```bash
uv run --group demo jupyter lab Preconditioning.ipynb
uv run --group demo jupyter lab pipg/PIPG.ipynb
uv run --group bench python bench.py
```

CPU float64 is canonical; `uv sync --extra cuda` adds the optional CUDA backend.

## the solver

```math
\min_{x \in \mathbb{R}^n} \ \tfrac{1}{2}x^\top P x + q^\top x
\quad\text{s.t.}\quad l \le A x \le u,
```

with $P \succeq 0$ and dense. A *family* holds $(P, A)$ fixed while $(q, l, u)$ vary.
Equalities ($l_i = u_i$), one-sided bounds, $\pm\infty$, and empty constraint blocks all
pass through the same coordinate-wise clip onto $[l, u]$.

```python
import splitqp

solver = splitqp.Solver(P, A)                    # 1 Cholesky factorization at setup
rho_m  = splitqp.row_metric(A, l, u)             # 1/||a_i||_2^2 + high weight on l_i == u_i
metric = splitqp.Solver(P, A, rho=rho_m)         # diagonal metric R = diag(rho_m)

result = metric.solve(q, l, u)                   # single QP
batch  = metric.solve_batch(qs, ls, us)          # B independent QPs via jax.vmap
seq    = metric.solve_sequence(qs, ls, us)       # ordered warm-started family via lax.scan
warm   = metric.solve(q2, l2, u2, init=result.state)

result.status          # "solved" | "max_iter" | "numerical_error" | "invalid_problem"
metric.factorizations  # 1 after construction
```

All core routines live in [`src/splitqp/solver.py`](src/splitqp/solver.py).

## factorization or proportional–integral feedback?

![Conic xPIPG infeasibility certificates, projection-compatible preconditioning, and ADMM vs. xPIPG family amortization.](assets/pipg_feedback.png)

<p align="center"><sub><em>Left: on an 8-stage planar thruster SOC problem, feasible xPIPG (r = 1.2) drives
successive dual displacement d<sub>w</sub><sup>k</sup> to machine zero while an infeasible thrust cap
(r = 1.0) plateaus at d<sub>w</sub> → 3.56 × 10<sup>−2</sup>, certifying a separating hyperplane without
a Phase-I solve. Middle: across eight formulations of one trajectory QP, modified Ruiz
equilibration (184) and complete projection-compatible preconditioning (130) cut xPIPG
iterations by up to 10.7× from raw (1395) without rotating the box. Right: on a fixed-(P, A) family,
<code>splitQP</code> amortizes its single Cholesky across B members, whereas matrix-free
<code>xPIPG</code> avoids refactorizing when dynamics matrices change every call.</em></sub></p>

Customized `PIPG` has been deployed for onboard aerospace guidance:
[AIAA 2023-2003](https://doi.org/10.2514/6.2023-2003) embeds it inside sequential conic
optimization for 6-DoF powered descent, and the follow-up hardware-in-the-loop
[SPLICE study](https://arxiv.org/abs/2508.10439) reports generated C running on flight
processors at ~0.59 s per guidance update.

## scope and limitations

- compact reference implementation rather than full OSQP: no automatic Ruiz loop, no
  adaptive $\rho$ refactorization, no primal/dual polishing, and no sparse matrix
  storage in `src/splitqp`;
- $\rho$ is intentionally diagonal so the slack update stays an $\mathcal O(m)$
  elementwise clip (`Solver` never rescales your problem implicitly; use
  `splitqp.row_metric` or pass an explicit vector `rho`);
- non-finite iterates return `"numerical_error"` and malformed or indefinite inputs
  return `"invalid_problem"`.

## companion repositories

This repository is one leg of a three-part convex trajectory-optimization series:

| Repository | Companion Essay | Mathematical Focus |
| :--- | :--- | :--- |
| [`Convexification`](https://github.com/denglinc/Convexification) | [*Convexification in Trajectory Optimization*](https://denglinc.github.io/blog/convexification-in-trajectory-optimization/) | How nonconvex continuous-time maneuvers become QPs & SOCPs (`LCvx` $\to$ `SCvx` $\to$ `CT-SCvx`) |
| [`barrierQP`](https://github.com/denglinc/barrierQP) | [*Mehrotra’s Predictor–Corrector Interior-Point Method*](https://denglinc.github.io/blog/mehrotra-predictor-corrector-interior-point-method/) | Second-order Newton barrier solves ($5\text{–}15$ KKT factorizations to $10^{-8}$ accuracy) |
| **`splitQP`** | [*ADMM and Proportional–Integral Projected Gradient*](https://denglinc.github.io/blog/admm-and-pipg/) | Single-Cholesky operator splitting and factorization-free conic `xPIPG` |

## references

- S. Boyd, N. Parikh, E. Chu, B. Peleato, and J. Eckstein, [*Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers*](https://web.stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf), *Found. Trends Mach. Learn.*, 2011 (§3.4.2 matrix penalties).
- B. Stellato, G. Banjac, P. Goulart, A. Bemporad, and S. Boyd, [*OSQP: an Operator Splitting Solver for Quadratic Programs*](https://arxiv.org/abs/1711.08013), *Math. Program. Comput.*, 2020.
- Y. Yu, P. Elango, U. Topcu, and B. Açıkmeşe, [*Extrapolated Proportional-Integral Projected Gradient Method for Conic Optimization*](https://arxiv.org/abs/2203.04188), *IEEE Control Syst. Lett.*, 2022.
- A. G. Kamath, P. Elango, and B. Açıkmeşe, [*Optimal Preconditioning for Online Quadratic Cone Programming*](https://arxiv.org/abs/2501.14191), 2025.
