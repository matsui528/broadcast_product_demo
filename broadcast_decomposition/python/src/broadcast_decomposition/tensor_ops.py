import numpy as np


def unfold(X, n):
    """n-mode unfolding: returns matrix of shape (size_n, rest)."""
    perm = [n] + [i for i in range(X.ndim) if i != n]
    return np.transpose(X, perm).reshape(X.shape[n], -1)


def fold(Y, n, shape):
    """Inverse of unfold: matrix -> tensor of given shape."""
    perm = [n] + [i for i in range(len(shape)) if i != n]
    inv_perm = np.argsort(perm)
    return np.transpose(Y.reshape([shape[p] for p in perm]), inv_perm)


def tmprod(T, M, n):
    """n-mode tensor-matrix product: T ×_n M."""
    shape = list(T.shape)
    shape[n] = M.shape[0]
    return fold(M @ unfold(T, n), n, tuple(shape))


def tmall(G, As):
    """All-mode tensor-matrix product: G ×_0 A[0] ×_1 A[1] ···"""
    Y = G
    for n, A in enumerate(As):
        Y = tmprod(Y, A, n)
    return Y


def tvall(X, As):
    """All-mode product with transposed matrices."""
    Y = X
    for n, A in enumerate(As):
        Y = tmprod(Y, A.T, n)
    return Y


def tvloo(X, As, k):
    """Like tvall but skipping mode k."""
    Y = X
    for n, A in enumerate(As):
        if n != k:
            Y = tmprod(Y, A.T, n)
    return Y


def ttprod(G1, G2):
    """Contract last mode of G1 with first mode of G2."""
    sh1, sh2 = G1.shape, G2.shape
    return (G1.reshape(-1, sh1[-1]) @ G2.reshape(sh2[0], -1)).reshape(sh1[:-1] + sh2[1:])
