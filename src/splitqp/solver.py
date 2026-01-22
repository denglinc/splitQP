"""Proximal ADMM for fixed-(P, A) box-form quadratic program families in JAX."""

from typing import NamedTuple, TypeAlias

import jax

jax.config.update("jax_enable_x64", True)  # float64 for every array; set before any array exists

import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_factor, cho_solve

ArrayLike: TypeAlias = np.ndarray | jax.Array


class Cache(NamedTuple):
    """Factorized data H = P + sigma * I_n + A^T diag(rho) A shared across QP lanes."""

    P: jax.Array       # (n, n)
    A: jax.Array       # (m, n)
    factor: jax.Array  # (n, n) lower-triangular Cholesky factor L of H = L L^T
    rho: jax.Array     # (m,) positive penalty diagonal
    sigma: jax.Array   # () positive primal proximal weight
    alpha: jax.Array   # () relaxation weight in (0, 2)


class State(NamedTuple):
    """Warm-startable primal-splitting-dual state (x, z, y)."""

    x: jax.Array  # (n,) or (B, n)
    z: jax.Array  # (m,) or (B, m)
    y: jax.Array  # (m,) or (B, m)


class Report(NamedTuple):
    """Original-coordinate KKT residuals, stopping thresholds, and objective."""

    r_primal: jax.Array    # (m,) or (B, m)
    r_dual: jax.Array      # (n,) or (B, n)
    eps_primal: jax.Array  # () or (B,)
    eps_dual: jax.Array    # () or (B,)
    objective: jax.Array   # () or (B,)
    converged: jax.Array   # () or (B,)


class Result(NamedTuple):
    """Terminal iterate (x, z, y) and per-problem KKT diagnostics."""

    x: jax.Array           # (n,) or (B, n)
    z: jax.Array           # (m,) or (B, m)
    y: jax.Array           # (m,) or (B, m)
    iterations: jax.Array  # () or (B,)
    converged: jax.Array   # () or (B,)
    objective: jax.Array   # () or (B,)
    r_primal: jax.Array    # () or (B,), ||A x - z||_inf
    r_dual: jax.Array      # () or (B,), ||P x + q + A^T y||_inf
    status: str | np.ndarray

    @property
    def state(self) -> State:
        return State(self.x, self.z, self.y)


def _inf(w: jax.Array) -> jax.Array:
    # initial=0.0 gives an identity element when m == 0 (unconstrained block).
    return jnp.max(jnp.abs(w), axis=-1, initial=0.0)


def row_metric(
    A: ArrayLike,
    l: ArrayLike | None = None,
    u: ArrayLike | None = None,
    *,
    rho: float = 0.1,
    eq_scale: float = 1e3,
    eps: float = 1e-12,
) -> jax.Array:
    """
    Computes diagonal penalty rho_i = w_i / max(||A_{i,:}||_2^2, eps) matching row equilibration.
    Note: Equalities (l_i == u_i, finite) receive w_i = rho * eq_scale as in OSQP Sec. 5.2.
    Args:
        - A: constraint matrix, shape (m, n)
        - l: optional lower bounds, shape (m,) or (B, m)
        - u: optional upper bounds, shape (m,) or (B, m)
        - rho: base scalar penalty for inequality rows
        - eq_scale: penalty multiplier for equality rows where l_i == u_i
        - eps: squared row-norm floor preventing division by zero on empty rows
    Returns:
        - rho_diag: per-row penalty diagonal, shape (m,)
    """
    A_arr = jnp.asarray(A, jnp.float64)
    if A_arr.ndim != 2:
        raise ValueError("A must be a 2D matrix of shape (m, n)")
    m = A_arr.shape[0]
    row_sq = jnp.maximum(jnp.sum(A_arr * A_arr, axis=1), eps)  # (m,)
    weights = jnp.full(m, rho, dtype=jnp.float64)  # (m,)
    if l is not None and u is not None:
        l_arr = jnp.asarray(l, jnp.float64)
        u_arr = jnp.asarray(u, jnp.float64)
        if l_arr.shape != u_arr.shape or l_arr.ndim not in (1, 2) or l_arr.shape[-1] != m:
            raise ValueError("l and u must share shape (m,) or (B, m)")
        eq = jnp.isfinite(l_arr) & (l_arr == u_arr)
        is_eq = jnp.all(eq, axis=0) if eq.ndim == 2 else eq  # (m,)
        weights = jnp.where(is_eq, rho * eq_scale, weights)  # (m,)
    return weights / row_sq


def step(
    cache: Cache,
    q: jax.Array,
    l: jax.Array,
    u: jax.Array,
    state: State,
) -> State:
    """
    Advances one relaxed proximal-ADMM step using cached Cholesky factor L of H = P + sigma I + A^T R A.
    Note: Moreau projection z^{k+1} = clip(v, l, u), y^{k+1} = rho * (v - z^{k+1}) ensures y^{k+1} in N_{[l,u]}(z^{k+1}).
    Args:
        - cache: factorized problem cache with P shape (n, n), A shape (m, n), rho shape (m,)
        - q: linear cost vector, shape (n,)
        - l: lower box bounds, shape (m,)
        - u: upper box bounds, shape (m,)
        - state: incoming (x, z, y) with shapes (n,), (m,), (m,)
    Returns:
        - next_state: updated (x, z, y) with shapes (n,), (m,), (m,)
    """
    x, z, y = state
    rhs = cache.sigma * x - q + cache.A.T @ (cache.rho * z - y)  # (n,)
    x_tilde = cho_solve((cache.factor, True), rhs)  # (n,), static lower=True avoids tracer bool
    z_tilde = cache.A @ x_tilde  # (m,), algebraically equal to OSQP's z^k + R^{-1}(nu^{k+1} - y^k)
    x_new = cache.alpha * x_tilde + (1 - cache.alpha) * x  # (n,)
    z_bar = cache.alpha * z_tilde + (1 - cache.alpha) * z  # (m,)
    v = z_bar + y / cache.rho  # (m,)
    z_new = jnp.clip(v, l, u)  # (m,)
    y_new = y + cache.rho * (z_bar - z_new)  # (m,)
    return State(x_new, z_new, y_new)


def report(
    cache: Cache,
    q: jax.Array,
    l: jax.Array,
    u: jax.Array,
    state: State,
    eps_abs: float | jax.Array,
    eps_rel: float | jax.Array,
) -> Report:
    """
    Evaluates primal/dual KKT residuals r_p = A x - z and r_d = P x + q + A^T y in original coordinates.
    Note: After any step(), z in [l, u] and y in N_{[l,u]}(z) hold identically, leaving r_p and r_d as full KKT residuals.
    Args:
        - cache: factorized problem cache with P shape (n, n), A shape (m, n)
        - q: linear cost vector, shape (n,)
        - l: lower box bounds, shape (m,)
        - u: upper box bounds, shape (m,)
        - state: iterate (x, z, y) with shapes (n,), (m,), (m,)
        - eps_abs: absolute residual tolerance, shape ()
        - eps_rel: relative residual tolerance, shape ()
    Returns:
        - rep: Report with r_primal shape (m,), r_dual shape (n,), scalar thresholds, objective, and converged flag
    """
    x, z, y = state
    Ax, Px, Aty = cache.A @ x, cache.P @ x, cache.A.T @ y  # (m,), (n,), (n,)
    r_primal = Ax - z  # (m,)
    r_dual = Px + q + Aty  # (n,)
    eps_primal = eps_abs + eps_rel * jnp.maximum(_inf(Ax), _inf(z))  # ()
    eps_dual = eps_abs + eps_rel * jnp.maximum(_inf(Px), jnp.maximum(_inf(Aty), _inf(q)))  # ()
    converged = (_inf(r_primal) <= eps_primal) & (_inf(r_dual) <= eps_dual)  # ()
    objective = 0.5 * x @ Px + q @ x  # ()
    return Report(r_primal, r_dual, eps_primal, eps_dual, objective, converged)


# Share P, A, and the Cholesky factor across lanes (None); map (q, l, u, state) over axis 0.
_batch_step = jax.vmap(step, in_axes=(None, 0, 0, 0, 0))
_batch_report = jax.vmap(report, in_axes=(None, 0, 0, 0, 0, None, None))


def _solve_loop(
    cache: Cache,
    q: jax.Array,
    l: jax.Array,
    u: jax.Array,
    state: State,
    eps_abs: float | jax.Array,
    eps_rel: float | jax.Array,
    max_iter: int | jax.Array,
) -> tuple[State, jax.Array, jax.Array]:
    """Runs batched ADMM in one compiled while_loop, freezing lanes at their first accepted stop."""
    iters = jnp.zeros(q.shape[0], jnp.int64)  # (B,)
    done = jnp.zeros(q.shape[0], bool)  # (B,)

    def cond(carry):
        _, _, done, k = carry
        return (~jnp.all(done)) & (k < max_iter)

    def body(carry):
        state, iters, done, k = carry
        new_state = _batch_step(cache, q, l, u, state)
        keep = done[:, None]  # (B, 1)
        state = State(
            jnp.where(keep, state.x, new_state.x),
            jnp.where(keep, state.z, new_state.z),
            jnp.where(keep, state.y, new_state.y),
        )
        iters = iters + jnp.where(done, 0, 1)  # (B,)
        done = done | _batch_report(cache, q, l, u, state, eps_abs, eps_rel).converged  # (B,)
        return state, iters, done, k + 1

    state, iters, done, _ = jax.lax.while_loop(cond, body, (state, iters, done, jnp.int64(0)))
    return state, iters, done


_jit_solve_loop = jax.jit(_solve_loop)


def _scalar_solve_loop(
    cache: Cache,
    q: jax.Array,
    l: jax.Array,
    u: jax.Array,
    state: State,
    eps_abs: float | jax.Array,
    eps_rel: float | jax.Array,
    max_iter: int | jax.Array,
) -> tuple[State, jax.Array, jax.Array]:
    """Runs one QP's ADMM loop without vmap for ordered lax.scan sequences."""
    def cond(carry):
        _, iters, done = carry
        return (~done) & (iters < max_iter)

    def body(carry):
        state, iters, _ = carry
        new_state = step(cache, q, l, u, state)
        conv = report(cache, q, l, u, new_state, eps_abs, eps_rel).converged
        return new_state, iters + 1, conv

    state, iters, done = jax.lax.while_loop(
        cond, body, (state, jnp.int64(0), jnp.asarray(False)))
    return state, iters, done


def _sequence_loop(
    cache: Cache,
    qs: jax.Array,
    ls: jax.Array,
    us: jax.Array,
    init_state: State,
    eps_abs: float | jax.Array,
    eps_rel: float | jax.Array,
    max_iter: int | jax.Array,
):
    """Threads warm-start states sequentially across an ordered QP family via lax.scan."""
    def body(carry_state, member):
        q, l, u = member
        final, iters, done = _scalar_solve_loop(
            cache, q, l, u, carry_state, eps_abs, eps_rel, max_iter)
        rep = report(cache, q, l, u, final, eps_abs, eps_rel)
        finite = (jnp.all(jnp.isfinite(final.x)) & jnp.all(jnp.isfinite(final.z))
                  & jnp.all(jnp.isfinite(final.y)))
        # Reset carry to zeros if a member diverges so non-finite values never poison later members.
        safe = State(
            jnp.where(finite, final.x, jnp.zeros_like(final.x)),
            jnp.where(finite, final.z, jnp.zeros_like(final.z)),
            jnp.where(finite, final.y, jnp.zeros_like(final.y)),
        )
        out = (final.x, final.z, final.y, iters, done, rep.objective,
               _inf(rep.r_primal), _inf(rep.r_dual))
        return safe, out

    _, outs = jax.lax.scan(body, init_state, (qs, ls, us))
    return outs


_jit_sequence_loop = jax.jit(_sequence_loop)


def _validate_family(
    P: jax.Array,
    A: jax.Array,
    rho: jax.Array,
    sigma: float,
    alpha: float,
) -> str | None:
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        return "P must be a square matrix"
    n = P.shape[0]
    if A.ndim != 2 or A.shape[1] != n:
        return "A must be (m, n) sharing P's column count"
    if not (bool(jnp.all(jnp.isfinite(P))) and bool(jnp.all(jnp.isfinite(A)))):
        return "P and A must be finite"
    if not bool(jnp.allclose(P, P.T, rtol=1e-8, atol=1e-12)):
        return "P must be symmetric"
    scale = 1.0 + float(jnp.max(jnp.abs(P)))
    if float(jnp.min(jnp.linalg.eigvalsh(P))) < -1e-8 * scale:
        return "P must be positive semidefinite"
    if rho.ndim > 1 or (rho.ndim == 1 and rho.shape != (A.shape[0],)):
        return "rho must be a scalar or a vector of shape (m,)"
    if not (bool(jnp.all(jnp.isfinite(rho))) and np.isfinite(sigma) and np.isfinite(alpha)):
        return "rho, sigma, and alpha must be finite"
    if not (bool(jnp.all(rho > 0)) and sigma > 0 and 0 < alpha < 2):
        return "require rho>0, sigma>0, 0<alpha<2"
    return None


def _check_family_data(
    q: jax.Array,
    l: jax.Array,
    u: jax.Array,
    n: int,
    m: int,
    eps_abs: float,
    eps_rel: float,
    max_iter: int,
) -> str | None:
    if q.ndim != 2 or q.shape[1] != n:
        return "q must be (B, n)"
    B = q.shape[0]
    if l.shape != (B, m) or u.shape != (B, m):
        return "l and u must be (B, m)"
    if not bool(jnp.all(jnp.isfinite(q))):
        return "q must be finite"
    if bool(jnp.any(jnp.isnan(l))) or bool(jnp.any(jnp.isnan(u))):
        return "l and u must not be NaN (infinities are allowed)"
    if not bool(jnp.all(l <= u)):
        return "require l <= u elementwise"
    if not (np.isfinite(eps_abs) and np.isfinite(eps_rel) and eps_abs >= 0 and eps_rel >= 0):
        return "require finite eps_abs>=0 and eps_rel>=0"
    if max_iter < 1:
        return "max_iter must be >= 1"
    return None


def _coerce_init(
    init: State | tuple[ArrayLike, ArrayLike, ArrayLike],
    x_shape: tuple[int, ...],
    z_shape: tuple[int, ...],
) -> State | None:
    if not isinstance(init, tuple) or len(init) != 3:
        return None
    x0, z0, y0 = (jnp.asarray(w, jnp.float64) for w in init)
    if x0.shape != x_shape or z0.shape != z_shape or y0.shape != z_shape:
        return None
    return State(x0, z0, y0)


def _statuses(
    x: jax.Array,
    z: jax.Array,
    y: jax.Array,
    r_primal: jax.Array,
    r_dual: jax.Array,
    converged: jax.Array,
) -> np.ndarray:
    finite = (np.all(np.isfinite(np.asarray(x)), axis=-1)
              & np.all(np.isfinite(np.asarray(z)), axis=-1)
              & np.all(np.isfinite(np.asarray(y)), axis=-1)
              & np.isfinite(np.asarray(r_primal))
              & np.isfinite(np.asarray(r_dual)))
    conv = np.asarray(converged, dtype=bool)
    return np.where(~finite, "numerical_error",
                    np.where(conv, "solved", "max_iter"))


class Solver:
    """Single-Cholesky proximal-ADMM solver for min_x 0.5 x^T P x + q^T x s.t. l <= A x <= u."""

    def __init__(
        self,
        P: ArrayLike,
        A: ArrayLike,
        *,
        rho: float | ArrayLike = 0.1,
        sigma: float = 1e-6,
        alpha: float = 1.6,
    ) -> None:
        """
        Validates (P, A, rho, sigma, alpha) and factors H = P + sigma * I_n + A^T diag(rho) A once.
        Args:
            - P: symmetric positive semidefinite Hessian, shape (n, n)
            - A: constraint matrix, shape (m, n)
            - rho: positive scalar or per-row penalty diagonal, shape () or (m,)
            - sigma: positive primal proximal parameter
            - alpha: over-relaxation parameter in (0, 2)
        """
        P_arr = jnp.asarray(P, jnp.float64)
        A_arr = jnp.asarray(A, jnp.float64)
        rho_arr = jnp.asarray(rho, jnp.float64)
        self.n = int(P_arr.shape[0]) if P_arr.ndim == 2 else 0
        self.m = int(A_arr.shape[0]) if A_arr.ndim == 2 else 0
        self._invalid_reason = _validate_family(P_arr, A_arr, rho_arr, sigma, alpha)
        factor = None
        if self._invalid_reason is None:
            n = P_arr.shape[0]
            rho_vec = jnp.broadcast_to(rho_arr, (self.m,))  # (m,)
            H = P_arr + sigma * jnp.eye(n) + A_arr.T @ (rho_vec[:, None] * A_arr)  # (n, n)
            factor, _ = cho_factor(H, lower=True)  # (n, n), drop Python bool before jit/vmap
            if not bool(jnp.all(jnp.isfinite(factor))):
                self._invalid_reason = "H = P + sigma I + A^T diag(rho) A is not positive definite"
        if self._invalid_reason is not None:
            self._cache = None
            self._factorizations = 0
            return
        self._cache = Cache(P_arr, A_arr, factor, rho_vec, jnp.float64(sigma),
                            jnp.float64(alpha))
        self._factorizations = 1

    @property
    def cache(self) -> Cache | None:
        return self._cache

    @property
    def factorizations(self) -> int:
        return self._factorizations

    def _invalid_scalar(self) -> Result:
        n, m = self.n, self.m
        return Result(jnp.full(n, jnp.nan), jnp.full(m, jnp.nan),
                      jnp.full(m, jnp.nan), jnp.int64(0), jnp.asarray(False),
                      jnp.nan, jnp.nan, jnp.nan, "invalid_problem")

    def _invalid_batch(self, qs: ArrayLike) -> Result:
        q = np.asarray(qs)
        B = q.shape[0] if q.ndim >= 1 else 1
        n, m = self.n, self.m
        nan = jnp.nan
        return Result(jnp.full((B, n), nan), jnp.full((B, m), nan),
                      jnp.full((B, m), nan), jnp.zeros(B, jnp.int64),
                      jnp.zeros(B, bool), jnp.full(B, nan), jnp.full(B, nan),
                      jnp.full(B, nan), np.array(["invalid_problem"] * B))

    def solve(
        self,
        q: ArrayLike,
        l: ArrayLike,
        u: ArrayLike,
        *,
        init: State | None = None,
        eps_abs: float = 1e-6,
        eps_rel: float = 1e-6,
        max_iter: int = 4000,
    ) -> Result:
        """
        Solves one QP member reusing the cached Cholesky factor.
        Args:
            - q: linear cost vector, shape (n,)
            - l: lower box bounds, shape (m,)
            - u: upper box bounds, shape (m,)
            - init: optional warm-start State with shapes (n,), (m,), (m,)
            - eps_abs: absolute stopping tolerance
            - eps_rel: relative stopping tolerance
            - max_iter: iteration budget (>= 1)
        Returns:
            - result: Result with x shape (n,), z shape (m,), y shape (m,), scalar diagnostics
        """
        if self._invalid_reason is not None:
            return self._invalid_scalar()
        m, n = self._cache.A.shape
        q_arr, l_arr, u_arr = (jnp.asarray(w, jnp.float64) for w in (q, l, u))
        if init is None:
            init_state = State(jnp.zeros(n), jnp.zeros(m), jnp.zeros(m))
        else:
            init_state = _coerce_init(init, (n,), (m,))
            if init_state is None:
                return self._invalid_scalar()
        r = self.solve_batch(
            q_arr[None], l_arr[None], u_arr[None],
            init=State(init_state.x[None], init_state.z[None], init_state.y[None]),
            eps_abs=eps_abs, eps_rel=eps_rel, max_iter=max_iter,
        )
        return Result(r.x[0], r.z[0], r.y[0], r.iterations[0], r.converged[0],
                      r.objective[0], r.r_primal[0], r.r_dual[0], str(r.status[0]))

    def solve_batch(
        self,
        qs: ArrayLike,
        ls: ArrayLike,
        us: ArrayLike,
        *,
        init: State | None = None,
        eps_abs: float = 1e-6,
        eps_rel: float = 1e-6,
        max_iter: int = 4000,
    ) -> Result:
        """
        Solves B independent QP members in parallel via vmap over the shared Cholesky factor.
        Args:
            - qs: linear cost batch, shape (B, n)
            - ls: lower box bounds batch, shape (B, m)
            - us: upper box bounds batch, shape (B, m)
            - init: optional batched warm-start State with shapes (B, n), (B, m), (B, m)
            - eps_abs: absolute stopping tolerance
            - eps_rel: relative stopping tolerance
            - max_iter: iteration budget (>= 1)
        Returns:
            - result: Result with x shape (B, n), z shape (B, m), y shape (B, m), per-lane diagnostics shape (B,)
        """
        if self._invalid_reason is not None:
            return self._invalid_batch(qs)
        cache = self._cache
        m, n = cache.A.shape
        q, l, u = (jnp.asarray(w, jnp.float64) for w in (qs, ls, us))
        reason = _check_family_data(q, l, u, n, m, eps_abs, eps_rel, max_iter)
        if reason is not None:
            return self._invalid_batch(qs)
        B = q.shape[0]
        if init is None:
            init_state = State(jnp.zeros((B, n)), jnp.zeros((B, m)), jnp.zeros((B, m)))
        else:
            init_state = _coerce_init(init, (B, n), (B, m))
            if init_state is None:
                return self._invalid_batch(qs)
        state, iters, done = _jit_solve_loop(cache, q, l, u, init_state, eps_abs,
                                             eps_rel, max_iter)
        rep = _batch_report(cache, q, l, u, state, eps_abs, eps_rel)
        r_primal, r_dual = _inf(rep.r_primal), _inf(rep.r_dual)  # (B,), (B,)
        status = _statuses(state.x, state.z, state.y, r_primal, r_dual, done)
        return Result(state.x, state.z, state.y, iters, done, rep.objective,
                      r_primal, r_dual, status)

    def solve_sequence(
        self,
        qs: ArrayLike,
        ls: ArrayLike,
        us: ArrayLike,
        *,
        init: State | None = None,
        eps_abs: float = 1e-6,
        eps_rel: float = 1e-6,
        max_iter: int = 4000,
    ) -> Result:
        """
        Solves an ordered family of B QPs in one compiled lax.scan, warm-starting member i+1 from member i.
        Args:
            - qs: ordered linear costs, shape (B, n)
            - ls: ordered lower box bounds, shape (B, m)
            - us: ordered upper box bounds, shape (B, m)
            - init: optional initial State for member 0 with shapes (n,), (m,), (m,)
            - eps_abs: absolute stopping tolerance
            - eps_rel: relative stopping tolerance
            - max_iter: per-member iteration budget (>= 1)
        Returns:
            - result: Result with x shape (B, n), z shape (B, m), y shape (B, m), per-member diagnostics shape (B,)
        """
        if self._invalid_reason is not None:
            return self._invalid_batch(qs)
        cache = self._cache
        m, n = cache.A.shape
        q_seq, l_seq, u_seq = (jnp.asarray(w, jnp.float64) for w in (qs, ls, us))
        reason = _check_family_data(q_seq, l_seq, u_seq, n, m, eps_abs, eps_rel, max_iter)
        if reason is not None:
            return self._invalid_batch(qs)
        if init is None:
            init_state = State(jnp.zeros(n), jnp.zeros(m), jnp.zeros(m))
        else:
            init_state = _coerce_init(init, (n,), (m,))
            if init_state is None:
                return self._invalid_batch(qs)
        xs, zs, ys, iters, done, obj, r_primal, r_dual = _jit_sequence_loop(
            cache, q_seq, l_seq, u_seq, init_state, eps_abs, eps_rel, max_iter)
        status = _statuses(xs, zs, ys, r_primal, r_dual, done)
        return Result(xs, zs, ys, iters, done, obj, r_primal, r_dual, status)
