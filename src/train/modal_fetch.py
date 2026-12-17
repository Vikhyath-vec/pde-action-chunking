"""Copy finished Modal runs of a sweep file from the volume 'chunking-runs' into the local runs/ folder.

  python src/train/modal_fetch.py --sweep experiments/training_budget/sweeps/others_256k.txt [--two_d]"""
import argparse, os, sys
import modal
sys.path[:0] = ["src", "experiments"]
from train import modal_sweep, modal_2d

p = argparse.ArgumentParser()
p.add_argument("--sweep", required=True)
p.add_argument("--two_d", action="store_true", help="the sweep is for src/train/train2d.py (modal_2d.py naming)")
a = p.parse_args()
run_dir = modal_2d.run_dir if a.two_d else modal_sweep.run_dir
vol = modal.Volume.from_name("chunking-runs")
n = 0
for l in open(a.sweep):
    if not l.strip() or l.startswith("#"):
        continue
    rd = run_dir(l.split())
    if os.path.exists(f"runs/{rd}/metrics.json"):
        continue
    try:
        files = [e.path for e in vol.listdir(rd)]
    except Exception:
        continue
    if f"{rd}/metrics.json" not in files:
        continue
    os.makedirs(f"runs/{rd}", exist_ok=True)
    for f in files:
        if f.endswith("ckpt.pt") or f.endswith(".tmp"):
            continue
        with open(f"runs/{f}.part", "wb") as out:
            for chunk in vol.read_file(f):
                out.write(chunk)
        os.replace(f"runs/{f}.part", f"runs/{f}")
    n += 1
    print("fetched", rd, flush=True)
print(f"{n} runs fetched")
