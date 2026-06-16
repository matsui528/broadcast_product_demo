# ── Tensor Ring Decomposition ─────────────────────────────────────────────────
#
# Core tensors: Gs[n] has shape (R[n-1], size_n, R[n]) where R[0] = R[N] (ring).

"""
    trd(Gs)

Reconstruct a tensor from Tensor Ring decomposition cores `Gs`.
"""
function trd(Gs::Vector{<:AbstractArray})
    N = length(Gs)
    # Chain contract cores 1 … N-1, then close the ring with core N
    A  = foldl(ttprod, Gs[1:N-1])          # (R1, I1, …, I_{N-1}, R_{N-1})
    sh = size(A)
    R1, inner, Rp = sh[1], prod(sh[2:end-1]), sh[end]
    Am = reshape(A, R1, inner, Rp)          # (R1, inner, R_{N-1})
    GN = Gs[N]                              # (R_{N-1}, I_N, R1)

    result = zeros(inner, size(GN, 2))
    @views for r in 1:R1
        mul!(result, Am[r, :, :], GN[:, :, r], 1.0, 1.0)
    end
    return reshape(result, sh[2:end-1]..., size(GN, 2))
end

"""
    trdloo(Gs, k)

Tensor Ring reconstruction using all cores except the `k`-th (cyclic order).
"""
function trdloo(Gs::Vector{<:AbstractArray}, k::Int)
    N   = length(Gs)
    idx = [mod(k + i - 1, N) + 1 for i in 1:N-1]
    return foldl(ttprod, Gs[idx])
end

"""
    trals(X, R; reg=1e-8, maxiter=1000, tol=1e-5, verbose=true)

ALS for Tensor Ring decomposition with Tikhonov regularization. Returns `(Gs, costs)`.
`R` is a vector of ring ranks (length N).
"""
function trals(X::AbstractArray, R::Vector{Int};
               reg::Float64=1e-8, maxiter::Int=1000,
               tol::Float64=1e-5, verbose::Bool=true)
    N     = ndims(X)
    shape = size(X)
    Rp    = [R[N]; R...]                    # extended ring ranks: Rp[n] = R[n-1 mod N]

    Gs  = [randn(Rp[n], shape[n], Rp[n+1]) for n in 1:N]
    obj = norm(X .- trd(Gs))^2
    costs = Float64[]

    for iter in 1:maxiter
        for k in 1:N
            Rk   = Rp[k] * Rp[k+1]
            perm = Tuple(circshift(1:N, 1 - k))
            Y    = unfold(permutedims(X, perm), 1)                          # (shape[k], rest)
            Z    = reshape(permutedims(trdloo(Gs, k), Tuple(circshift(1:N+1, 1))), Rk, :)
            Gs[k] = permutedims(reshape(Y * Z' / (Z * Z' + reg * I),
                                        shape[k], Rp[k], Rp[k+1]), (2, 1, 3))
        end
        obj2 = norm(X .- trd(Gs))^2
        push!(costs, obj2)
        verbose && @printf("[TR R=%d] iter %d: %.6f\n", R[1], iter, obj2)
        abs(obj - obj2) < tol && break
        obj = obj2
    end
    return Gs, costs
end
