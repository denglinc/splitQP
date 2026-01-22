"""splitQP: single-Cholesky JAX proximal-ADMM solver for box-QP families."""

from .solver import Result, Solver, State, row_metric

__all__ = ["Solver", "Result", "State", "row_metric"]
