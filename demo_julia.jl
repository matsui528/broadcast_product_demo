"""
Demonstration of the broadcast product (boxdot) operator.

This script reproduces Eq. 4, 5, and 10 from the paper:
  "Broadcast Product: Redefining Shape-aligned Element-wise Multiplication and Beyond"

We use Julia's .* operator throughout. Julia uses F-convention (append 1s to the
right for lower-order tensors), which matches our definition exactly. Unlike numpy
(C-convention, prepend), no explicit reshape is needed even when tensor orders differ.
"""

# ---------------------------------------------------------------------------
# Eq. 4   X in R^{3 x 2},  y in R^{1 x 2}
#   Both have the same order (2), so .* works directly without shape adjustment.
# ---------------------------------------------------------------------------
println("=" ^ 60)
println("Eq. 4:  X (3,2) boxdot y (1,2)")
println("=" ^ 60)

X = [1 2;
     3 4;
     5 6]       # shape (3, 2)

y = [7 8]       # shape (1, 2)

# Same order: no shape adjustment needed.
# y is broadcast along dim 1 (duplicated 3 times).
result = X .* y
println("X =\n", X)
println("y =\n", y)
println("y^square (broadcast form) =\n", repeat(y, outer=(3, 1)))
println("X boxdot y =\n", result)
# Expected: [7 16; 21 32; 35 48]


# ---------------------------------------------------------------------------
# Eq. 5  (the numerical result is also illustrated in Fig. 1 of the paper)
#   X in R^{3 x 4 x 2},  Y in R^{3 x 4}
#   Julia's F-convention: Y (order 2) is automatically treated as R^{3 x 4 x 1}
#   by appending a singleton along dim 3, then broadcast to R^{3 x 4 x 2}.
#   No explicit reshape needed — unlike numpy (C-convention) which would
#   prepend axes and misinterpret Y as R^{1 x 3 x 4}.
# ---------------------------------------------------------------------------
println()
println("=" ^ 60)
println("Eq. 5:  X (3,4,2) boxdot Y (3,4)")
println("=" ^ 60)

X1 = [ 1  4  7 10;
        2  5  8 11;
        3  6  9 12]    # X[:,:,1], shape (3,4)

X2 = [13 16 19 22;
      14 17 20 23;
      15 18 21 24]     # X[:,:,2], shape (3,4)

X = cat(X1, X2, dims=3)    # shape (3, 4, 2)

Y = [-1  2  3  4;
     -5  6  7  8;
     -9 10 11 12]           # shape (3, 4)

# F-convention: Julia natively appends a singleton (Y becomes (3,4,1)), then
# broadcasts to (3,4,2). No reshape required — contrast with numpy's reshape(3,4,1).
result = X .* Y
println("X[:,:,1] (X_1) =\n", X1)
println("X[:,:,2] (X_2) =\n", X2)
println("Y =\n", Y)
println("Y^square[:,:,1] = Y^square[:,:,2] = Y  (duplicated along dim 3)")
println("X boxdot Y =")
println("  slice [:,:,1] =\n", result[:, :, 1])
println("  slice [:,:,2] =\n", result[:, :, 2])


# ---------------------------------------------------------------------------
# Eq. 10   X in R^{1 x 2 x 3},  Y in R^{4 x 2 x 1}
#   Both have the same order (3), so .* works directly.
#   X is broadcast along dim 1 (duplicated 4 times);
#   Y is broadcast along dim 3 (duplicated 3 times).
#   Result shape: (4, 2, 3).
# ---------------------------------------------------------------------------
println()
println("=" ^ 60)
println("Eq. 10:  X (1,2,3) boxdot Y (4,2,1)")
println("=" ^ 60)

# X[1, :, k] gives X_k in the paper
X = reshape([1, 2, 3, 4, 5, 6], 1, 2, 3)    # shape (1, 2, 3)

# Y[:, :, 1] gives Y_1 in the paper
Y = reshape([7, 8, 9, 10, 11, 12, 13, 14], 4, 2, 1)    # shape (4, 2, 1)

# Same order: no shape adjustment needed.
# X is duplicated along dim 1 (x4); Y is duplicated along dim 3 (x3).
result = X .* Y
println("X[1,:,:] =\n", X[1, :, :])
println("  (columns are X_1=[1,2], X_2=[3,4], X_3=[5,6])")
println("Y[:,:,1] =\n", Y[:, :, 1])
println("  (this is Y_1 in the paper)")
println("Result size: ", size(result), "  (expected: (4, 2, 3))")
println("X boxdot Y =")
for k in 1:3
    println("  slice [:,:,$(k)] (result for X_$(k)) =\n", result[:, :, k])
end
