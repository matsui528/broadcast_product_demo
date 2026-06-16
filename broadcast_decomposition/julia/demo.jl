using LinearAlgebra, Statistics, Random, Printf, Plots

include("src/BroadcastDecomposition.jl")
using .BroadcastDecomposition

psnr(Y, Xest) = 10 * log10(mean(Y .^ 2) / mean((Y .- Xest) .^ 2))

# ── Synthetic data: rank-1 BD structure + small noise ────────────────────────
Random.seed!(1)
sz = (32, 32, 32)
R0 = 1
A0 = [rand(sz[1], sz[2],    1, R0),
      rand(sz[1],    1, sz[3], R0),
      rand(   1, sz[2], sz[3], R0)]
Y  = bd(A0, R0) .+ 0.001 .* randn(sz)

# ── BD (proposed) ────────────────────────────────────────────────────────────
println("=== BD (proposed) ===")
As_bd, _ = bhals(Y, 1; T=5, maxiter=1000, tol=1e-5)
bd_params = sum(length, As_bd)
bd_psnr   = psnr(Y, bd(As_bd, 1))
@printf("params=%d  PSNR=%.2f dB\n\n", bd_params, bd_psnr)

# ── CPD ──────────────────────────────────────────────────────────────────────
println("=== CPD ===")
As_cp, _ = cpals(Y, 64; reg=1e-8, maxiter=1000, tol=1e-5)
cp_params = sum(length, As_cp)
cp_psnr   = psnr(Y, cpd(As_cp))
@printf("params=%d  PSNR=%.2f dB\n\n", cp_params, cp_psnr)

# ── Tucker ───────────────────────────────────────────────────────────────────
println("=== Tucker ===")
G_tk, As_tk, _ = hooi(Y, [17, 17, 17]; maxiter=1000, tol=1e-5)
tk_params = sum(length, As_tk) + length(G_tk)
tk_psnr   = psnr(Y, tkd(G_tk, As_tk))
@printf("params=%d  PSNR=%.2f dB\n\n", tk_params, tk_psnr)

# ── Tensor Ring ───────────────────────────────────────────────────────────────
println("=== Tensor Ring ===")
Gs_tr, _ = trals(Y, [8, 8, 8]; reg=1e-8, maxiter=1000, tol=1e-5)
tr_params = sum(length, Gs_tr)
tr_psnr   = psnr(Y, trd(Gs_tr))
@printf("params=%d  PSNR=%.2f dB\n\n", tr_params, tr_psnr)

# ── Summary ───────────────────────────────────────────────────────────────────
println("=== Summary ===")
labels = ["CPD", "TKD", "TRD", "BD (proposed)"]
params = [cp_params, tk_params, tr_params, bd_params]
psnrs  = [cp_psnr,  tk_psnr,  tr_psnr,  bd_psnr]
for (l, p, s) in zip(labels, params, psnrs)
    @printf("%-16s  params=%5d  PSNR=%6.2f dB\n", l, p, s)
end

# ── Plot ──────────────────────────────────────────────────────────────────────
colors = [:steelblue, :steelblue, :steelblue, :crimson]

p1 = bar(labels, params;
         ylabel="Number of Parameters", title="Parameter Count",
         legend=false, color=colors, bar_width=0.6, xtickfontsize=9)

p2 = bar(labels, psnrs;
         ylabel="Accuracy (PSNR) [dB]", title="Reconstruction Accuracy",
         legend=false, color=colors, bar_width=0.6, xtickfontsize=9)

savefig(plot(p1, p2; size=(800, 400), bottom_margin=8Plots.mm, dpi=150),
        joinpath(@__DIR__, "comparison_CPD_TKD_TRD_BD.png"))
println("Saved: comparison_CPD_TKD_TRD_BD.png")
