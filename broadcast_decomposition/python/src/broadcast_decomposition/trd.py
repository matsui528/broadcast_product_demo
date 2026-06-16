import numpy as np
from functools import reduce
from .tensor_ops import unfold, ttprod


def trd(Gs):
    """Reconstruct a tensor from Tensor Ring decomposition cores Gs."""
    N = len(Gs)
    A = reduce(ttprod, Gs[:N - 1])          # (R1, I0, …, I_{N-2}, R_{N-1})
    sh = A.shape
    R1, inner, Rp = sh[0], int(np.prod(sh[1:-1])), sh[-1]
    Am = A.reshape(R1, inner, Rp)
    GN = Gs[-1]                              # (R_{N-1}, I_{N-1}, R1)
    result = np.zeros((inner, GN.shape[1]))
    for r in range(R1):
        result += Am[r] @ GN[:, :, r]
    return result.reshape(sh[1:-1] + (GN.shape[1],))


def trdloo(Gs, k):
    """Tensor Ring reconstruction using all cores except the k-th (cyclic order)."""
    N = len(Gs)
    idx = [(k + i) % N for i in range(1, N)]
    return reduce(ttprod, [Gs[i] for i in idx])


def trals(X, R, reg=1e-8, maxiter=1000, tol=1e-5, verbose=True):
    """ALS for Tensor Ring decomposition with Tikhonov regularization.
    R is a list of ring ranks (length N). Returns (Gs, costs)."""
    N = X.ndim
    shape = X.shape
    Rp = [R[-1]] + list(R)                  # Rp[n] = R[(n-1) mod N], length N+1

    Gs = [np.random.randn(Rp[n], shape[n], Rp[n + 1]) for n in range(N)]
    obj = np.linalg.norm(X - trd(Gs)) ** 2
    costs = []

    for it in range(maxiter):
        for k in range(N):
            Rk = Rp[k] * Rp[k + 1]
            perm = np.roll(np.arange(N), -k)
            Y = unfold(np.transpose(X, perm), 0)            # (shape[k], rest)
            Z_raw = trdloo(Gs, k)                            # (..., R_{end})
            Z = np.moveaxis(Z_raw, -1, 0).reshape(Rk, -1)   # (Rk, rest)
            ZZT = Z @ Z.T + reg * np.eye(Rk)
            Gk = np.linalg.solve(ZZT, Z @ Y.T).T
            Gs[k] = np.transpose(
                Gk.reshape(shape[k], Rp[k], Rp[k + 1]), (1, 0, 2)
            )

        obj2 = np.linalg.norm(X - trd(Gs)) ** 2
        costs.append(obj2)
        if verbose:
            print(f"[TR R={R[0]}] iter {it + 1}: {obj2:.6f}")
        if abs(obj - obj2) < tol:
            break
        obj = obj2

    return Gs, costs
