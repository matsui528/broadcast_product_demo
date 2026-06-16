import numpy as np
from functools import reduce


def r1bd(As):
    """Rank-1 broadcast product: element-wise product of all factors (with broadcasting)."""
    return reduce(lambda a, b: a * b, As)


def bd(As, R):
    """Reconstruct a tensor from its Broadcast Decomposition of rank R."""
    return sum(r1bd([A[..., r] for A in As]) for r in range(R))


def bploo(Y, As, k):
    """Numerator for the ALS update of As[k]."""
    X = Y
    for l, A in enumerate(As):
        if l != k:
            X = X * A
    dims = tuple(i for i, s in enumerate(As[k].shape) if s == 1)
    return X.sum(axis=dims, keepdims=True) if dims else X


def bploo_self(As, k):
    """Denominator for the ALS update of As[k]."""
    others = [As[l] ** 2 for l in range(len(As)) if l != k]
    if not others:
        return np.float64(1.0)
    X = reduce(lambda a, b: a * b, others)
    dims = tuple(i for i, s in enumerate(As[k].shape) if s == 1)
    return X.sum(axis=dims, keepdims=True) if dims else X


def bhals(X, R, T=1, maxiter=1000, tol=1e-5, verbose=True):
    """Hierarchical ALS for Broadcast Decomposition. Returns (As, costs)."""
    N = X.ndim
    shape = X.shape

    # One factor per pair (n, m) with n < m:
    # shape (..., R) with singletons in every mode except n and m
    As = []
    for n in range(N):
        for m in range(n + 1, N):
            sz = [1] * (N + 1)
            sz[n] = shape[n]
            sz[m] = shape[m]
            sz[-1] = R
            As.append(np.random.rand(*sz) + 0.1)
    L = len(As)

    E = X - bd(As, R)
    obj = np.linalg.norm(E) ** 2
    costs = []

    for it in range(maxiter):
        for r in range(R):
            Ar = [A[..., r] for A in As]
            Y = E + r1bd(Ar)
            for _ in range(T):
                for l in range(L):
                    num = bploo(Y, Ar, l)
                    den = bploo_self(Ar, l)
                    Ar[l] = np.sign(num) * np.maximum(np.abs(num / (den + 1e-16)), 1e-16)
            E = Y - r1bd(Ar)
            for l, A in enumerate(As):
                A[..., r] = Ar[l]

        obj2 = np.linalg.norm(E) ** 2
        costs.append(obj2)
        if verbose:
            print(f"[BD R={R}] iter {it + 1}: {obj2:.6f}")
        if abs(obj - obj2) < tol:
            break
        obj = obj2

    return As, costs
