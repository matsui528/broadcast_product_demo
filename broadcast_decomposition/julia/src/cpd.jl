# ── CP Decomposition ──────────────────────────────────────────────────────────

"""
    r1d(as)

Rank-1 tensor (outer product) from a list of factor vectors.
"""
function r1d(as)
    N = length(as)
    return reduce((a, b) -> a .* b,
                  (reshape(as[n], ntuple(i -> i == n ? length(as[n]) : 1, N)) for n in 1:N))
end

"""
    khatri_rao(A, B)

Column-wise Kronecker product (Khatri-Rao product) of matrices `A` (m×R) and `B` (n×R).
Returns an (m*n × R) matrix where column r = `kron(A[:,r], B[:,r])`.
"""
function khatri_rao(A::AbstractMatrix, B::AbstractMatrix)
    m, R = size(A)
    n    = size(B, 1)
    return reshape(reshape(A, m, 1, R) .* reshape(B, 1, n, R), m * n, R)
end

"""
    khatri_rao_loo(As, k)

Khatri-Rao product of all factor matrices in `As`, excluding index `k`.
"""
function khatri_rao_loo(As::Vector{<:AbstractMatrix}, k::Int)
    R = size(As[1], 2)
    return reduce(Iterators.filter(!=(k), eachindex(As)); init=ones(1, R)) do KR, n
        khatri_rao(KR, As[n])
    end
end

"""
    cpd(As)

Reconstruct a tensor from CP decomposition factors.
`As[n]` is a `(size_n × R)` matrix.
"""
function cpd(As::Vector{<:AbstractMatrix})
    R = size(As[1], 2)
    return mapreduce(r -> r1d([A[:, r] for A in As]), +, 1:R)
end

"""
    cpals(X, R; reg=1e-8, maxiter=1000, tol=1e-5, verbose=true)

ALS for CP decomposition with Tikhonov regularization. Returns `(As, costs)`.
"""
function cpals(X::AbstractArray, R::Int;
               reg::Float64=1e-8, maxiter::Int=1000,
               tol::Float64=1e-5, verbose::Bool=true)
    N  = ndims(X)
    As = [randn(size(X, n), R) for n in 1:N]

    obj   = norm(X .- cpd(As))^2
    costs = Float64[]

    for iter in 1:maxiter
        for k in 1:N
            H   = reduce((a, b) -> a .* b,
                          (As[n]' * As[n] for n in Iterators.filter(!=(k), 1:N)))
            KR  = khatri_rao_loo(As, k)
            As[k] = unfold(X, k) * KR / (H + reg * I)
        end
        obj2 = norm(X .- cpd(As))^2
        push!(costs, obj2)
        verbose && @printf("[CP R=%d] iter %d: %.6f\n", R, iter, obj2)
        abs(obj - obj2) < tol && break
        obj = obj2
    end
    return As, costs
end
