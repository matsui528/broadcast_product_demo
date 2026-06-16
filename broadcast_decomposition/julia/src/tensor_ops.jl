# ── Tensor utilities ──────────────────────────────────────────────────────────

"""
    unfold(X, n)

n-mode unfolding: tensor → matrix of shape `(size(X,n), rest)`.
"""
function unfold(X::AbstractArray, n::Int)
    perm = (n, filter(!=(n), 1:ndims(X))...)
    return reshape(permutedims(X, perm), size(X, n), :)
end

"""
    fold(Y, n, shape)

Inverse of `unfold`: matrix → tensor of the given shape.
"""
function fold(Y::AbstractArray, n::Int, shape::Tuple)
    perm = (n, filter(!=(n), 1:length(shape))...)
    return permutedims(reshape(Y, shape[collect(perm)]...), invperm(perm))
end

"""
    tmprod(T, M, n)

n-mode tensor-matrix product: `T ×ₙ M`.
"""
function tmprod(T::AbstractArray, M::AbstractMatrix, n::Int)
    shape = collect(size(T))
    shape[n] = size(M, 1)
    return fold(M * unfold(T, n), n, Tuple(shape))
end

"""
    tmall(G, As)

All-mode tensor-matrix product: `G ×₁ A[1] ×₂ A[2] ··· ×ₙ A[N]`.
"""
function tmall(G::AbstractArray, As)
    return foldl(enumerate(As); init=G) do Y, (n, A)
        tmprod(Y, A, n)
    end
end

"""
    tvall(X, As)

All-mode product with transposed matrices: `X ×₁ A[1]' ×₂ A[2]' ··· ×ₙ A[N]'`.
"""
function tvall(X::AbstractArray, As)
    return foldl(enumerate(As); init=X) do Y, (n, A)
        tmprod(Y, A', n)
    end
end

"""
    tvloo(X, As, k)

Like `tvall`, but skipping mode `k` (leave-one-out).
"""
function tvloo(X::AbstractArray, As, k::Int)
    Y = X
    for (n, A) in enumerate(As)
        n == k && continue
        Y = tmprod(Y, A', n)
    end
    return Y
end

"""
    ttprod(G1, G2)

Contract the last mode of `G1` with the first mode of `G2`.
"""
function ttprod(G1::AbstractArray, G2::AbstractArray)
    sh1, sh2 = size(G1), size(G2)
    G1m = reshape(G1, prod(sh1[1:end-1]), sh1[end])
    G2m = reshape(G2, sh2[1], :)
    return reshape(G1m * G2m, sh1[1:end-1]..., sh2[2:end]...)
end
