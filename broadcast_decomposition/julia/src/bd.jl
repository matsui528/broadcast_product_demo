# ── Broadcast Decomposition ───────────────────────────────────────────────────
#
# Factor layout for an N-mode tensor of size (I₁,…,Iₙ):
#   L = N(N−1)/2 factors, one per pair (n,m) with n < m.
#   As[l] has shape (I₁,…,Iₙ, R) with size 1 in every mode except n and m.
#
# Reconstruction (rank R):
#   X ≈ Σᵣ As[1][:,…,r] .* As[2][:,…,r] .* … .* As[L][:,…,r]

"""
    r1bd(As)

Rank-1 broadcast product: element-wise product of all factors (with broadcasting).
"""
r1bd(As) = reduce((a, b) -> a .* b, As)

"""
    bd(As, R)

Reconstruct a tensor from its Broadcast Decomposition of rank `R`.
"""
function bd(As, R::Int)
    slices(r) = selectdim.(As, ndims.(As), r)
    return mapreduce(r -> r1bd(slices(r)), +, 1:R)
end

"""
    bploo(Y, As, k)

Numerator for the ALS update of `As[k]`:
multiply `Y` by every factor except `As[k]`, then sum over the singleton dims of `As[k]`.
"""
function bploo(Y::AbstractArray, As, k::Int)
    X = reduce(Iterators.filter(!=(k), eachindex(As)); init=Y) do acc, l
        acc .* As[l]
    end
    dims = Tuple(findall(==(1), size(As[k])))
    return isempty(dims) ? X : sum(X; dims)
end

"""
    bploo_self(As, k)

Denominator for the ALS update of `As[k]`:
product of squared factors (excluding `As[k]`), summed over the singleton dims of `As[k]`.
"""
function bploo_self(As, k::Int)
    X = reduce(Iterators.filter(!=(k), eachindex(As)); init=1.0) do acc, l
        acc .* As[l] .^ 2
    end
    dims = Tuple(findall(==(1), size(As[k])))
    return isempty(dims) ? X : sum(X; dims)
end

"""
    bhals(X, R; T=1, maxiter=1000, tol=1e-5, verbose=true)

Hierarchical ALS for Broadcast Decomposition. Returns `(As, costs)`.
"""
function bhals(X::AbstractArray, R::Int;
               T::Int=1, maxiter::Int=1000, tol::Float64=1e-5, verbose::Bool=true)
    N     = ndims(X)
    shape = size(X)

    # One factor per pair (n, m): shape (I₁,…,Iₙ, R) with singletons except modes n,m
    As = [let sz = ones(Int, N + 1)
              sz[n] = shape[n]; sz[m] = shape[m]; sz[end] = R
              rand(sz...) .+ 0.1
          end
          for n in 1:N for m in n+1:N]
    L = length(As)

    E   = X .- bd(As, R)
    obj = norm(E)^2
    costs = Float64[]

    for iter in 1:maxiter
        for r in 1:R
            Ar = [Array(selectdim(A, ndims(A), r)) for A in As]
            Y  = E .+ r1bd(Ar)
            for _ in 1:T
                for l in 1:L
                    num   = bploo(Y, Ar, l)
                    den   = bploo_self(Ar, l)
                    Ar[l] = sign.(num) .* max.(abs.(num ./ (den .+ 1e-16)), 1e-16)
                end
            end
            E = Y .- r1bd(Ar)
            for (l, A) in enumerate(As)
                selectdim(A, ndims(A), r) .= Ar[l]
            end
        end
        obj2 = norm(E)^2
        push!(costs, obj2)
        verbose && @printf("[BD R=%d] iter %d: %.6f\n", R, iter, obj2)
        abs(obj - obj2) < tol && break
        obj = obj2
    end
    return As, costs
end
