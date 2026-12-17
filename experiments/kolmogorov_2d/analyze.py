"""Kolmogorov flow (2D): FFNO and U-Net, chunk lengths 1 to 16 at 8k and 32k steps, plus the Fourier-mode and
band-noise controls. Scored as in training_budget/scores.py.

  python src/train/modal_fetch.py --sweep experiments/kolmogorov_2d/sweeps/chunk_length.txt --two_d
  python experiments/kolmogorov_2d/analyze.py"""
import json, sys
sys.path[:0] = ["src", "experiments"]
import training_budget.scores as A

B = (("8k", "_b8k", "[0-2]"), ("32k", "_b32k", "[0-2]"), ("32k, 16 modes", "_m16b32k", "[0-2]"), ("32k, noise 21-32", "_nhib32k", "[0-2]"), ("32k, noise 1-20", "_nlob32k", "[0-2]"))
for arch in ("ffno", "unet"):
    for t in (2.5, 5.0, 12.5, 23.0):
        A.chunk_table(f"{arch} 2D: Kolmogorov Re=40, t={t}", "kf40", (1, 2, 4, 8, 16), "at", 0.25, t, B, res=f"64_{arch}2d")
json.dump(A.OUT, open("experiments/kolmogorov_2d/results/scores.json", "w"), indent=1, default=str)
print("\nsaved experiments/kolmogorov_2d/results/scores.json")
