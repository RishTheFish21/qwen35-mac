"""Small-model LB-ADMM initialization, following Chong et al., §3 and App. B."""
import mlx.core as mx
import numpy as np


def rank_for(rows, cols, bits):
    # Account for FP16 outer scales and padding on both sets of rows.
    budget = int(bits * rows * cols) - 16 * (rows + cols)
    lo, hi = 0, budget // (rows + cols) + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        cost = 32 * (rows * ((mid + 31) // 32) + mid * ((cols + 31) // 32))
        if cost <= budget:
            lo = mid
        else:
            hi = mid
    if lo == 0:
        raise ValueError(f"{rows} by {cols} cannot fit a rank at {bits} bits")
    return lo


def sign(a):
    return mx.where(a < 0, -1.0, 1.0)


def norm(a, axis=None):
    return mx.maximum(mx.linalg.norm(a, axis=axis, keepdims=True), 1e-12)


def project(a):
    # Dominant singular vectors of |a|, with the original signs restored.
    mag = mx.abs(a)
    v = mx.ones((a.shape[1], 1))
    for _ in range(5):
        u = mag @ v
        v = mag.T @ (u / norm(u))
        v = v / norm(v)
    return sign(a) * ((mag @ v) @ v.T)


def inverse_spd(system):
    """Invert a regularized Gram matrix using only the lower triangle."""
    from scipy.linalg.lapack import spotrf, spotri

    factor, info = spotrf(np.asarray(system), lower=True, clean=False)
    if info:
        raise ArithmeticError(f"Cholesky factorization failed with LAPACK status {info}")
    inv, info = spotri(factor, lower=True, overwrite_c=True)
    if info:
        raise ArithmeticError(f"Cholesky inverse failed with LAPACK status {info}")
    # The upper half contains stale input. Mirror only the strict lower triangle.
    lower = mx.array(inv.T).T
    return mx.tril(lower) + mx.tril(lower, -1).T


def solve(basis, target, z, dual, rho, *, cholesky=False):
    x = basis / norm(basis, 0)
    penalty = rho + 0.03
    prior = rho * (z - dual)
    # Solve the smaller of the primal and dual ridge systems. In the wide
    # case, center the solution at the prior and use the push-through identity.
    wide = x.shape[0] < x.shape[1]
    gram = x @ x.T if wide else x.T @ x
    system = gram + penalty * mx.eye(gram.shape[0])
    inverse = inverse_spd(system) if cholesky else mx.array(np.linalg.inv(np.asarray(system)))
    if wide:
        center = prior / penalty
        return center + x.T @ (inverse @ (target - x @ center))
    return inverse @ (x.T @ target + prior)


def factorize(weight, rank, steps, pre=1.0, post=1.0, *, latent=False, cholesky=False):
    """Return U, V and outer scales. Keep pre-projection proxies for STE if requested."""
    if steps < 1 or rank < 1:
        raise ValueError("rank and steps must be positive")
    w = weight.astype(mx.float32)
    rows, cols = w.shape
    target = w * pre * post
    a, b = mx.random.normal((rows, rank)), mx.random.normal((rank, cols))
    u, v = project(a), project(b)
    du, dv = a - u, b - v
    for i in range(steps):
        rho = i / steps
        a = solve(v.T, target.T, u.T, du.T, rho, cholesky=cholesky).T
        b = solve(u, target, v, dv, rho, cholesky=cholesky)
        pu, pv = a + du, b + dv
        u, v = project(pu), project(pv)
        du, dv = du + (a - u), dv + (b - v)
        mx.eval(u, v, du, dv)

    left = u / norm(u, 0) / post
    right = v / pre
    balance = mx.sqrt(norm(right) / norm(left)).reshape(())
    s_out = mx.mean(mx.abs(left), axis=1) * balance
    s_in = mx.mean(mx.abs(right), axis=0) / balance
    if latent:
        left, right = pu / post, pv / pre
        eta = mx.sqrt(norm(right) / norm(left)).reshape(())
        return left * eta, right / eta, s_in, s_out
    return sign(u), sign(v), s_in.astype(mx.float16), s_out.astype(mx.float16)
