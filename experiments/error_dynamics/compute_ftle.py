"""Run src/eval/dynamics.py (FTLE and Lipschitz) on every finished run of a dataset that lacks dynamics.json.
"data@text" only processes runs whose name contains text.

  python experiments/error_dynamics/compute_ftle.py ks22 ks22@noise"""
import glob, os, subprocess, sys
for spec in sys.argv[1:]:
    data, _, only = spec.partition("@")
    for d in sorted(glob.glob(f"runs/{data}/*/")):
        if only and only not in os.path.basename(d.rstrip("/")):
            continue
        if os.path.exists(f"{d}metrics.json") and not os.path.exists(f"{d}dynamics.json"):
            r = subprocess.run([sys.executable, "src/eval/dynamics.py", d], capture_output=True, text=True,
                               env=dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.3", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.2"))
            print(r.stdout.strip().splitlines()[-1] if r.returncode == 0 else f"FAILED {d}: {r.stderr.strip().splitlines()[-1]}", flush=True)
print("DYNAMICS DONE", flush=True)
