"""Run every line of a sweep file with train1d.py on the local GPU. Finished runs are skipped.

  python src/train/run_sweep.py experiments/chunk_length/sweeps/small_pdes.txt --workers 1"""
import argparse, os, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
sys.path[:0] = ["src", "experiments"]
from train.train1d import get_args

PY = sys.executable
# per-process memory cap on Apple GPUs (MPS)
MPS_CAP = dict(PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.3", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.2")


def out_dir(argstr):
    a = get_args(shlex.split(argstr))
    name = a.out or "_".join(x for x in [f"r{a.res}", a.obs if a.obs != "sub" else "", f"k{a.k}", f"c{a.c}",
                                         a.tag, f"s{a.seed}"] if x)
    return f"runs/{a.data}{'_st' + str(a.stride) if a.stride > 1 else ''}/{name}"


def take_lock(od):
    """Atomic per-run lock so parallel workers never train the same run."""
    os.makedirs(os.path.dirname(od), exist_ok=True)
    path = f"{od}.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            os.kill(int(open(path).read().strip() or 0), 0)
            return None  # held by a live process
        except (OSError, ValueError):
            os.remove(path)
            return take_lock(od)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    return path


def run(argstr):
    od = out_dir(argstr)
    if os.path.exists(f"{od}/metrics.json"):
        return f"skip {od}"
    lock = take_lock(od)
    if lock is None:
        return f"locked {od}"
    try:
        return _train(argstr, od)
    finally:
        os.remove(lock)


def _train(argstr, od):
    os.makedirs("logs", exist_ok=True)
    log = f"logs/{od.replace('/', '__')}.log"
    t = time.time()
    with open(log, "w") as f:
        r = subprocess.run([PY, "src/train/train1d.py"] + shlex.split(argstr), stdout=f, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONUNBUFFERED="1", **MPS_CAP))
    status = "ok" if r.returncode == 0 else f"FAILED({r.returncode})"
    msg = f"{status} {od} {time.time() - t:.0f}s"
    print(msg, flush=True)
    return msg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sweep_file")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    lines = [l.strip() for l in open(a.sweep_file) if l.strip() and not l.strip().startswith("#")]
    print(f"{len(lines)} runs, {a.workers} workers", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(run, lines))
    print("SWEEP DONE", sum(r.startswith("ok") for r in results), "ok,",
          sum(r.startswith("FAILED") for r in results), "failed", flush=True)
