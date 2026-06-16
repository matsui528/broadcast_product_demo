import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from broadcast_decomposition import bd, bhals, cpd, cpals, tkd, hooi, trd, trals


def psnr(Y, Xest):
    return 10 * np.log10(np.mean(Y ** 2) / np.mean((Y - Xest) ** 2))


# ── Synthetic data: rank-1 BD structure + small noise ────────────────────────
np.random.seed(1)
sz = (32, 32, 32)
R0 = 1
A0 = [np.random.rand(sz[0], sz[1],     1, R0),
      np.random.rand(sz[0],    1,  sz[2], R0),
      np.random.rand(   1,  sz[1], sz[2], R0)]
Y = bd(A0, R0) + 0.001 * np.random.randn(*sz)

# ── BD (proposed) ────────────────────────────────────────────────────────────
print("=== BD (proposed) ===")
As_bd, _ = bhals(Y, 1, T=5, maxiter=1000, tol=1e-5)
bd_params = sum(a.size for a in As_bd)
bd_psnr   = psnr(Y, bd(As_bd, 1))
print(f"params={bd_params}  PSNR={bd_psnr:.2f} dB\n")

# ── CPD ──────────────────────────────────────────────────────────────────────
print("=== CPD ===")
As_cp, _ = cpals(Y, 64, reg=1e-8, maxiter=1000, tol=1e-5)
cp_params = sum(a.size for a in As_cp)
cp_psnr   = psnr(Y, cpd(As_cp))
print(f"params={cp_params}  PSNR={cp_psnr:.2f} dB\n")

# ── Tucker ───────────────────────────────────────────────────────────────────
print("=== Tucker ===")
G_tk, As_tk, _ = hooi(Y, [17, 17, 17], maxiter=1000, tol=1e-5)
tk_params = sum(a.size for a in As_tk) + G_tk.size
tk_psnr   = psnr(Y, tkd(G_tk, As_tk))
print(f"params={tk_params}  PSNR={tk_psnr:.2f} dB\n")

# ── Tensor Ring ───────────────────────────────────────────────────────────────
print("=== Tensor Ring ===")
Gs_tr, _ = trals(Y, [8, 8, 8], reg=1e-8, maxiter=1000, tol=1e-5)
tr_params = sum(g.size for g in Gs_tr)
tr_psnr   = psnr(Y, trd(Gs_tr))
print(f"params={tr_params}  PSNR={tr_psnr:.2f} dB\n")

# ── Summary ───────────────────────────────────────────────────────────────────
print("=== Summary ===")
labels = ["CPD", "TKD", "TRD", "BD (proposed)"]
params = [cp_params, tk_params, tr_params, bd_params]
psnrs  = [cp_psnr,  tk_psnr,  tr_psnr,  bd_psnr]
for l, p, s in zip(labels, params, psnrs):
    print(f"{l:<16}  params={p:5d}  PSNR={s:6.2f} dB")

# ── Plot ──────────────────────────────────────────────────────────────────────
colors = ["steelblue", "steelblue", "steelblue", "crimson"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

ax1.bar(labels, params, color=colors, width=0.6)
ax1.set_ylabel("Number of Parameters")
ax1.set_title("Parameter Count")
ax1.tick_params(axis="x", labelsize=9)

ax2.bar(labels, psnrs, color=colors, width=0.6)
ax2.set_ylabel("Accuracy (PSNR) [dB]")
ax2.set_title("Reconstruction Accuracy")
ax2.tick_params(axis="x", labelsize=9)

plt.tight_layout(pad=2.0)
out = os.path.join(os.path.dirname(__file__), "comparison_CPD_TKD_TRD_BD.png")
plt.savefig(out, dpi=150)
print(f"Saved: {out}")
