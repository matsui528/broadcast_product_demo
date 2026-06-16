# ── Tucker Decomposition ──────────────────────────────────────────────────────

"""
    tkd(G, As)

Reconstruct a tensor from Tucker decomposition: `G ×₁ A[1] ×₂ A[2] ··· ×ₙ A[N]`.
"""
tkd(G::AbstractArray, As) = tmall(G, As)

"""
    hooi(X, R; maxiter=1000, tol=1e-5, verbose=true)

Higher Order Orthogonal Iteration for Tucker decomposition.
`R` is a vector of per-mode ranks. Returns `(G, As, costs)`.
"""
function hooi(X::AbstractArray, R::Vector{Int};
              maxiter::Int=1000, tol::Float64=1e-5, verbose::Bool=true)
    N  = ndims(X)
    As = [Matrix(qr(randn(size(X, n), R[n])).Q) for n in 1:N]
    G  = tvall(X, As)

    obj   = norm(X .- tkd(G, As))^2
    costs = Float64[]

    for iter in 1:maxiter
        for k in 1:N
            U, = svd(unfold(tvloo(X, As, k), k))
            As[k] = U[:, 1:R[k]]
        end
        G    = tvall(X, As)
        obj2 = norm(X .- tkd(G, As))^2
        push!(costs, obj2)
        verbose && @printf("[HOOI] iter %d: %.6f\n", iter, obj2)
        abs(obj - obj2) < tol && break
        obj = obj2
    end
    return G, As, costs
end
