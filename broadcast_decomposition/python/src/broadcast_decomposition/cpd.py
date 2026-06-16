import numpy as np
from functools import reduce
from .tensor_ops import unfold


def r1d(as_):
    """Rank-1 tensor (outer product) from a list of factor vectors."""
    N = len(as_)
    reshaped = [a.reshape([len(a) if i == n else 1 for i in range(N)])
                for n, a in enumerate(as_)]
    return reduce(lambda a, b: a * b, reshaped)


def khatri_rao(A, B):
    """Column-wise Kronecker product (Khatri-Rao): (m×R, n×R) → (m*n × R)."""
    m, R = A.shape
    n = B.shape[0]
    return (A[:, np.newaxis, :] * B[np.newaxis, :, :]).reshape(m * n, R)


def khatri_rao_loo(As, k):
    """Khatri-Rao product of all factor matrices in As, excluding index k."""
    R = As[0].shape[1]
    result = np.ones((1, R))
    for n, A in enumerate(As):
        if n != k:
            result = khatri_rao(result, A)
    return result


def cpd(As):
    """Reconstruct a tensor from CP decomposition factors. As[n] is (size_n × R)."""
    R = As[0].shape[1]
    return sum(r1d([A[:, r] for A in As]) for r in range(R))


def cpals(X, R, reg=1e-8, maxiter=1000, tol=1e-5, verbose=True):
    """ALS for CP decomposition with Tikhonov regularization. Returns (As, costs)."""
    N = X.ndim
    As = [np.random.randn(X.shape[n], R) for n in range(N)]
    obj = np.linalg.norm(X - cpd(As)) ** 2
    costs = []

    for it in range(maxiter):
        for k in range(N):
            H = reduce(lambda a, b: a * b,
                       [As[n].T @ As[n] for n in range(N) if n != k])
            KR = khatri_rao_loo(As, k)
            Xk = unfold(X, k) @ KR
            As[k] = np.linalg.solve(H + reg * np.eye(R), Xk.T).T
        obj2 = np.linalg.norm(X - cpd(As)) ** 2
        costs.append(obj2)
        if verbose:
            print(f"[CP R={R}] iter {it + 1}: {obj2:.6f}")
        if abs(obj - obj2) < tol:
            break
        obj = obj2

    return As, costs
