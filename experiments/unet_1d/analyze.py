"""1D U-Net next to the FFNO on the same small-PDE settings, scored as in training_budget/scores.py.

  python experiments/unet_1d/analyze.py"""
import json, sys
sys.path[:0] = ["src", "experiments"]
import training_budget.scores as A

B4 = ("4k", "", "[0-4]")
B32 = ("32k", "_b32k", "[0-2]")
for arch, res in (("FFNO", 64), ("U-Net", "64_unet")):
    for t in (12.25, 24.0):
        A.chunk_table(f"{arch}: KS L=22, t={t}", "ks22", (1, 2, 4, 8, 16), "at", 0.25, t, (B4, B32), stable_only=True, res=res)
    A.chunk_table(f"{arch}: KdV-Burgers nu=0.1", "kdvb_nu0.1", (1, 4, 16), "at", 0.1, 4.5, (B4,), res=res)
    A.chunk_table(f"{arch}: KdV (nu=0)", "kdvb_nu0", (1, 4, 8), "at", 0.1, 4.5, (B4,), res=res)
json.dump(A.OUT, open("experiments/unet_1d/results/unet.json", "w"), indent=1, default=str)
print("\nsaved experiments/unet_1d/results/unet.json")
