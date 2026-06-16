import numpy as np
from .tensor_ops import tmall, tvall, tvloo, unfold


def tkd(G, As):
    """Reconstruct a tensor from Tucker decomposition: G ×_0 A[0] ×_1 A[1] ···"""
    return tmall(G, As)


def hooi(X, R, maxiter=1000, tol=1e-5, verbose=True):
    """Higher Order Orthogonal Iteration for Tucker decomposition.
    R is a list of per-mode ranks. Returns (G, As, costs)."""
    N = X.ndim
    As = [np.linalg.qr(np.random.randn(X.shape[n], R[n]))[0] for n in range(N)]
    G = tvall(X, As)
    obj = np.linalg.norm(X - tkd(G, As)) ** 2
    costs = []

    for it in range(maxiter):
        for k in range(N):
            U, _, _ = np.linalg.svd(unfold(tvloo(X, As, k), k), full_matrices=False)
            As[k] = U[:, :R[k]]
        G = tvall(X, As)
        obj2 = np.linalg.norm(X - tkd(G, As)) ** 2
        costs.append(obj2)
        if verbose:
            print(f"[HOOI] iter {it + 1}: {obj2:.6f}")
        if abs(obj - obj2) < tol:
            break
        obj = obj2

    return G, As, costs
