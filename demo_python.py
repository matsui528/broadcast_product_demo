"""
Demonstration of the broadcast product (boxdot) operator.

This script reproduces Eq. 4, 5, and 10 from the paper:
  "Broadcast Product: Redefining Shape-aligned Element-wise Multiplication and Beyond"

We use numpy's * operator throughout. When tensors have different orders,
we explicitly append singleton axes to the lower-order tensor (F-convention:
append 1s to the right) before multiplying. This differs from numpy's default
C-convention, which prepends 1s to the left.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Eq. 4 #   X in R^{3 x 2},  y in R^{1 x 2}
#   Both have the same order (2), so * works directly without shape adjustment.
# ---------------------------------------------------------------------------
print("=" * 60)
print("Eq. 4:  X (3,2) boxdot y (1,2)")
print("=" * 60)

X = np.array([[1, 2],
              [3, 4],
              [5, 6]])   # shape (3, 2)

y = np.array([[7, 8]])   # shape (1, 2)

# Same order: no shape adjustment needed.
# y is broadcast along axis 0 (duplicated 3 times).
result = X * y
print("X =\n", X)
print("y =\n", y)
print("y^square (broadcast form) =\n", np.broadcast_to(y, X.shape))
print("X boxdot y =\n", result)
# Expected: [[ 7, 16], [21, 32], [35, 48]]


# ---------------------------------------------------------------------------
# Eq. 5  (the numerical result is also illustrated in Fig. 1 of the paper)
#   X in R^{3 x 4 x 2},  Y in R^{3 x 4}
#   F-convention: Y (order 2) is treated as R^{3 x 4 x 1} by appending a
#   singleton axis, then broadcast to R^{3 x 4 x 2}.
#   Without the explicit reshape, numpy would prepend axes (C-convention),
#   misinterpreting Y as R^{1 x 3 x 4}, causing a shape error.
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("Eq. 5:  X (3,4,2) boxdot Y (3,4)")
print("=" * 60)

X1 = np.array([[ 1,  4,  7, 10],
               [ 2,  5,  8, 11],
               [ 3,  6,  9, 12]])   # X[:,:,0], shape (3,4)

X2 = np.array([[13, 16, 19, 22],
               [14, 17, 20, 23],
               [15, 18, 21, 24]])   # X[:,:,1], shape (3,4)

X = np.stack([X1, X2], axis=2)     # shape (3, 4, 2)

Y = np.array([[-1,  2,  3,  4],
              [-5,  6,  7,  8],
              [-9, 10, 11, 12]])    # shape (3, 4)

# F-convention: append a singleton axis to Y so it becomes (3, 4, 1).
# Y^square duplicates Y along axis 2, yielding shape (3, 4, 2).
result = X * Y.reshape(3, 4, 1)    # Y.reshape(3, 4, 1): (3,4) -> (3,4,1)
print("X[:,:,0] (X_1) =\n", X1)
print("X[:,:,1] (X_2) =\n", X2)
print("Y =\n", Y)
print("Y^square[:,:,0] = Y^square[:,:,1] = Y  (duplicated along axis 2)")
print("X boxdot Y =")
print("  slice [:,:,0] =\n", result[:, :, 0])
print("  slice [:,:,1] =\n", result[:, :, 1])


# ---------------------------------------------------------------------------
# Eq. 10 #   X in R^{1 x 2 x 3},  Y in R^{4 x 2 x 1}
#   Both have the same order (3), so * works directly.
#   X is broadcast along axis 0 (duplicated 4 times);
#   Y is broadcast along axis 2 (duplicated 3 times).
#   Result shape: (4, 2, 3).
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("Eq. 10:  X (1,2,3) boxdot Y (4,2,1)")
print("=" * 60)

# X[0, :, k] gives X_{k+1} in the paper
X = np.array([[[1, 3, 5],
               [2, 4, 6]]])     # shape (1, 2, 3)

# Y[:, :, 0] gives Y_1 in the paper
Y = np.array([[[ 7], [ 8]],
              [[ 9], [10]],
              [[11], [12]],
              [[13], [14]]])    # shape (4, 2, 1)

# Same order: no shape adjustment needed.
# X is duplicated along axis 0 (x4); Y is duplicated along axis 2 (x3).
result = X * Y
print("X[0,:,:] =\n", X[0])
print("  (columns are X_1=[1,2], X_2=[3,4], X_3=[5,6])")
print("Y[:,:,0] =\n", Y[:, :, 0])
print("  (this is Y_1 in the paper)")
print("Result shape:", result.shape, "  (expected: (4, 2, 3))")
print("X boxdot Y =")
for k in range(3):
    print(f"  slice [:,:,{k}] (result for X_{k+1}) =\n", result[:, :, k])
