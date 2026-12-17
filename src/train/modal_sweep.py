"""Run a 1D sweep file on Modal, one training run per GPU container.

  modal run src/train/modal_sweep.py --sweep experiments/training_budget/sweeps/others_256k.txt

Lines are arguments for train1d.py, or train_memory.py when they contain --memory. Runs are written to the
Modal volume 'chunking-runs' and resume from checkpoints if preempted. Datasets are read from the volume
'chunking-data'. Fetch finished runs with src/train/modal_fetch.py."""
import modal

app = modal.App("chunking-sweep")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.6.0", "numpy", "scipy")
         .add_local_dir("src", "/root/project/src"))
runs_vol = modal.Volume.from_name("chunking-runs", create_if_missing=True)
data_vol = modal.Volume.from_name("chunking-data", create_if_missing=True)


def run_dir(argv):
    a = dict(zip(argv[::2], argv[1::2]))
    flags = [x for x in argv if x.startswith("--")]
    get = lambda k, d=None: argv[argv.index(k) + 1] if k in flags else d
    data, res, k, c, tag, seed = get("--data"), get("--res", "64"), get("--k", "1"), get("--c", "1"), get("--tag", ""), get("--seed", "0")
    obs, stride, out, arch = get("--obs", "sub"), int(get("--stride", "1")), get("--out"), get("--arch", "ffno")
    if "--memory" in flags:                                    # must match the naming in train_memory.py
        ref, dif = int(get("--refine", "0")), int(get("--diffuse", "0"))
        mix, cau = get("--mix", "conv"), "--causal" in flags
        cpos = "cpos" if "--chunk_pos" in flags else ""
        return f"{data}/" + "_".join(x for x in [f"r{res}", f"mem{get('--memory')}",
                                                 "flow" if "--flow" in flags else "",
                                                 f"ref{ref}{mix}{'cau' if cau else ''}" if ref else "",
                                                 f"dif{dif}{mix}{'cau' if cau else 'bi'}{cpos}" if dif else "",
                                                 f"pos{get('--mem_pos')}" if "--mem_pos" in flags else "",
                                                 f"c{c}", tag, f"s{seed}"] if x)
    name = out or "_".join(x for x in [f"r{res}", obs if obs != "sub" else "", arch if arch != "ffno" else "",
                                        f"k{k}", f"c{c}", tag, f"s{seed}"] if x)
    return f"{data}{'_st' + str(stride) if stride > 1 else ''}/{name}"


@app.function(image=image, gpu=["T4", "L4", "A10G"], cpu=2, memory=8192, timeout=6 * 3600,
              retries=modal.Retries(max_retries=6, initial_delay=0.0, backoff_coefficient=1.0),
              volumes={"/root/project/runs": runs_vol, "/root/project/data": data_vol}, max_containers=40)
def train(argv: list[str]):
    import os, subprocess, threading, time
    rd = run_dir(argv)
    if os.path.exists(f"/root/project/runs/{rd}/metrics.json"):
        return dict(run=rd, status="skipped", tail="")
    stop = threading.Event()

    def committer():
        while not stop.wait(120):
            try:
                runs_vol.commit()
            except Exception as e:
                print("commit failed:", e, flush=True)
    threading.Thread(target=committer, daemon=True).start()
    t0 = time.time()
    p = subprocess.run(["python", "src/train/train_memory.py" if "--memory" in argv else "src/train/train1d.py", *argv, "--device", "cuda", "--ckpt_every", "4000"], cwd="/root/project",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    stop.set()
    runs_vol.commit()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if p.returncode != 0:
        raise RuntimeError(f"{rd} failed:\n{p.stdout[-1500:]}")
    return dict(run=rd, status="ok", seconds=time.time() - t0, gpu=gpu, resumed="resumed from" in p.stdout, tail=p.stdout[-300:])


@app.local_entrypoint()
def main(sweep: str, limit: int = 0):
    lines = [l.split() for l in open(sweep) if l.strip() and not l.startswith("#")]
    if limit:
        lines = lines[:limit]
    print(f"{len(lines)} runs from {sweep}", flush=True)
    calls = [(run_dir(a), train.spawn(a)) for a in lines]
    n_fail = 0
    for rd, h in calls:
        try:
            r = h.get()
            print(f"{r['status']} runs/{r['run']} {r.get('seconds', 0):.0f}s {r.get('gpu', '')}{' (resumed)' if r.get('resumed') else ''}", flush=True)
        except Exception as e:
            n_fail += 1
            print(f"FAILED runs/{rd}: {str(e)[-600:]}", flush=True)
    print(f"done, {n_fail} failed", flush=True)
