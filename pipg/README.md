# Factorization or Feedback? From ADMM to PIPG

[`PIPG.ipynb`](PIPG.ipynb) starts from the cached-Cholesky box-QP ADMM architecture of
[`splitQP`](../README.md) and asks when a reusable implicit linear solve should give way
to explicit proportional–integral primal–dual feedback.

Accompanying essay:
[*ADMM and Proportional–Integral Projected Gradient Methods*](https://denglinc.github.io/blog/admm-and-pipg/).

The notebook develops five stages in 64-bit JAX, verified post hoc against
CVXPY + Clarabel:

1. **Equality-constrained `PIPGeq`** vs. projected gradient and equality-ADMM on a 2-D
   geometric QP;
2. **Polar-cone `PIPG` / forward-PDHG** and extrapolated **`xPIPG`** over relaxation
   $\rho \in [0.8, 1.95]$;
3. **Minimal-displacement infeasibility certificates** on an 8-stage planar thruster
   second-order-cone problem ($r = 1.2$ feasible vs. $r = 1.0$ primal infeasible) and
   unbounded recession rays;
4. **Projection-preserving preconditioning** (row normalization, modified Ruiz, QR
   equality orthogonalization, and hypersphere scaling) across eight representations of
   one trajectory QP;
5. **Offline vs. online amortization** comparing `splitQP` ADMM against matrix-free
   `xPIPG` under changing dynamics matrices ($\Delta t$ sweep) and fixed-matrix horizon
   families ($B \in [1, 128]$).

For the trajectory-optimization formulations (`LCvx`, `SCvx`, `CT-SCvx`) that generate
these conic subproblems in aerospace and robotics guidance (cf.
[AIAA 2023-2003](https://doi.org/10.2514/6.2023-2003) and
[arXiv:2508.10439](https://arxiv.org/abs/2508.10439)), see the companion
[`Convexification`](https://github.com/denglinc/Convexification) repository.
