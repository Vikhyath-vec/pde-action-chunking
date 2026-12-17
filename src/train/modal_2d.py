"""2D data generation and training on Modal.

  modal run src/train/modal_2d.py::gen_memno                  Navier-Stokes datasets (viscosity 1e-3 and 1e-5)
  modal run src/train/modal_2d.py::gen_kf                     Kolmogorov flow dataset
  modal run src/train/modal_2d.py::sweep --sweep <file>.txt   one train2d.py run per container"""
import modal

app = modal.App("chunking-2d")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.6.0", "numpy", "scipy")
         .add_local_dir("src", "/root/project/src"))
runs_vol = modal.Volume.from_name("chunking-runs", create_if_missing=True)
data_vol = modal.Volume.from_name("chunking-data", create_if_missing=True)
N_TRAIN, N_TEST, N_FRAMES, SOLVER_N, SAVE_N = 512, 64, 100, 128, 64


@app.function(image=image, gpu=["T4", "L4", "A10G"], cpu=2, memory=16384, timeout=3 * 3600,
              volumes={"/root/project/data": data_vol})
def generate_kf(re: float = 40.0, n_force: int = 4, burn: float = 40.0, frame_dt: float = 0.25, name: str = "kf40"):
    """Kolmogorov flow on the 2 pi square: burn-in, then 100 frames `frame_dt` apart. Solver grid 128, saved on 64."""
    import math, sys, time
    import torch
    sys.path.insert(0, "/root/project/src")
    from data.ns2d import NS2D, grf
    dev, L, dt = "cuda", 2 * math.pi, 5e-3
    kw = dict(nu=1 / re, L=L, forcing="kolmogorov", n_force=n_force, device=dev)
    t0 = time.time()
    out = []
    for j in range(0, N_TRAIN + N_TEST, 96):
        s = NS2D(SOLVER_N, dt=dt, **kw)
        w0 = (10 * grf(min(96, N_TRAIN + N_TEST - j), SOLVER_N, seed=5000 + j)).to(dev)
        wb = s.run(w0, 1, round(burn / dt))[:, -1].double().to(dev)
        out.append(s.run(wb, N_FRAMES, round(frame_dt / dt), save_n=SAVE_N))
        print(f"{j + len(w0)} trajectories, {time.time() - t0:.0f}s", flush=True)
    u = torch.cat(out)
    assert torch.isfinite(u).all()
    # time-step check and perturbation growth on 8 attractor states
    wh = torch.fft.fft2(u[:8, 50].double())
    big = torch.zeros(8, 128, 128, dtype=torch.complex128)
    idx = torch.fft.fftfreq(64, d=1 / 64).long()
    big[:, idx[:, None], idx[None, :]] = wh * 4
    big[:, 32] = 0; big[:, :, 32] = 0; big[:, -32] = 0; big[:, :, -32] = 0
    a = torch.fft.ifft2(big).real.to(dev)
    ref = NS2D(128, dt=dt / 2, **kw).run(a, 8, round(frame_dt / dt) * 2, save_n=64)
    x = NS2D(128, dt=dt, **kw).run(a, 8, round(frame_dt / dt), save_n=64)
    rel = lambda p, q: ((p - q).flatten(2).norm(dim=-1) / q.flatten(2).norm(dim=-1)).mean(0)
    check = dict(dt_halving_t2=float(rel(x, ref)[-1]))
    b = a + 1e-6 * torch.randn(a.shape, device=dev, dtype=a.dtype, generator=torch.Generator(device=dev).manual_seed(0))
    s = NS2D(128, dt=dt, **kw)
    A, B = s.run(a, 100, round(frame_dt / dt), save_n=64), s.run(b, 100, round(frame_dt / dt), save_n=64)
    g = rel(B, A)
    check["perturbation_growth"] = {f"t={frame_dt * i:g}": float(g[i] / g[0]) for i in (20, 40, 60, 80, 100)}
    meta = dict(pde="kolmogorov", Re=re, n_force=n_force, nu=1 / re, L=L, dt=frame_dt, n_frames=N_FRAMES + 1, S=SAVE_N,
                solver_n=SOLVER_N, solver_dt=dt, burn=burn, checks=check)
    torch.save(dict(train=u[:N_TRAIN], test=u[N_TRAIN:], meta=meta), f"/root/project/data/{name}.pt")
    data_vol.commit()
    rms = u.flatten(2).pow(2).mean(-1).sqrt().mean(0)
    dif = ((u[:, 1:] - u[:, :-1]).flatten(2).norm(dim=-1) / u[:, 1:].flatten(2).norm(dim=-1)).mean()
    return dict(check=check, seconds=time.time() - t0, rms={i: float(rms[i]) for i in (0, 50, 100)}, frame_change=float(dif))


def run_dir(argv):
    get = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    name = "_".join(x for x in ["r" + (get("--res", "0") if get("--res", "0") != "0" else "64"), "fourier" if get("--obs", "sub") == "fourier" else "", get("--arch", "ffno") + "2d", f"k{get('--k', '1')}", f"c{get('--c', '1')}",
                                get("--tag", ""), f"s{get('--seed', '0')}"] if x)
    return f"{get('--data', 'ns2d')}/{name}"


@app.function(image=image, gpu=["A10G", "L4", "T4"], cpu=2, memory=16384, timeout=8 * 3600,
              retries=modal.Retries(max_retries=6, initial_delay=0.0, backoff_coefficient=1.0),
              volumes={"/root/project/runs": runs_vol, "/root/project/data": data_vol}, max_containers=30)
def train(argv: list[str]):
    import os, subprocess, threading, time
    rd = run_dir(argv)
    print("START", rd, flush=True)
    if os.path.exists(f"/root/project/runs/{rd}/metrics.json"):
        print("SKIP", rd, flush=True)
        return dict(run=rd, status="skipped")
    stop = threading.Event()

    def committer():
        while not stop.wait(120):
            try:
                runs_vol.commit()
            except Exception as e:
                print("commit failed:", e, flush=True)
    threading.Thread(target=committer, daemon=True).start()
    t0 = time.time()
    p = subprocess.run(["python", "src/train/train2d.py", *argv, "--device", "cuda", "--ckpt_every", "2000"], cwd="/root/project",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    stop.set()
    runs_vol.commit()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print("END", rd, "code", p.returncode, gpu, "\n" + p.stdout[-1200:], flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{rd} failed:\n{p.stdout[-1500:]}")
    return dict(run=rd, status="ok", seconds=time.time() - t0, gpu=gpu, tail=p.stdout[-500:])


@app.function(image=image, gpu=["A10G", "L4", "T4"], cpu=2, memory=32768, timeout=8 * 3600,
              volumes={"/root/project/data": data_vol})
def generate_memno_ns(nu: float, T: float, frame_dt: float, solver_n: int, solver_dt: float, name: str,
                      n_train: int = 1024, n_test: int = 128):
    """Navier-Stokes in vorticity form on the unit torus with the forcing and initial conditions of Li et al.,
    saved on 64 x 64 frames `frame_dt` apart up to T. Also checks the solver against a grid twice as fine."""
    import sys, time
    import torch
    sys.path.insert(0, "/root/project/src")
    from data.ns2d import NS2D, grf
    dev, t0 = "cuda", time.time()
    n_frames, sub = round(T / frame_dt), round(frame_dt / solver_dt)
    amp = 2 ** 0.5  # Li et al.'s normalization
    w = grf(4, 2 * solver_n, seed=123, amp=amp)
    h = torch.fft.fft2(w)
    k = torch.fft.fftfreq(2 * solver_n, d=1.0 / (2 * solver_n)).abs()
    wb = torch.fft.ifft2(h * ((k[:, None] < solver_n // 3) & (k[None, :] < solver_n // 3))).real
    a = NS2D(solver_n, nu=nu, dt=solver_dt, device=dev).run(wb[:, ::2, ::2].to(dev), n_frames, sub, save_n=64)
    b = NS2D(2 * solver_n, nu=nu, dt=solver_dt / 2, device=dev).run(wb.to(dev), n_frames, 2 * sub, save_n=64)
    rel = ((a - b).flatten(2).norm(dim=-1) / b.flatten(2).norm(dim=-1)).mean(0)
    check = {f"frame {i}": float(rel[i]) for i in (n_frames // 4, n_frames // 2, n_frames)}
    print(f"{name}: grid {solver_n} vs {2 * solver_n}, relative difference on the saved grid:", check,
          f"({time.time() - t0:.0f}s)", flush=True)
    out, bs = [], 64
    for j in range(0, n_train + n_test, bs):
        w0 = grf(min(bs, n_train + n_test - j), solver_n, seed=1000 + j, amp=amp).to(dev)
        out.append(NS2D(solver_n, nu=nu, dt=solver_dt, device=dev).run(w0, n_frames, sub, save_n=64))
        print(f"{name}: {j + len(w0)} trajectories, {time.time() - t0:.0f}s", flush=True)
    u = torch.cat(out)
    assert torch.isfinite(u).all()
    meta = dict(pde="ns2d", nu=nu, dt=frame_dt, n_frames=n_frames + 1, S=64, solver_n=solver_n, solver_dt=solver_dt,
                forcing="0.1 (sin(2 pi (x + y)) + cos(2 pi (x + y)))", ic="GRF tau=7 alpha=2.5, Li et al. normalization (amp sqrt 2)", resolution_check=check)
    torch.save(dict(train=u[:n_train], test=u[n_train:], meta=meta), f"/root/project/data/{name}.pt")
    data_vol.commit()
    rms = u.flatten(2).pow(2).mean(-1).sqrt().mean(0)
    dif = ((u[:, 1:] - u[:, :-1]).flatten(2).norm(dim=-1) / u[:, 1:].flatten(2).norm(dim=-1)).mean(0)
    return dict(name=name, check=check, seconds=time.time() - t0, rms=[float(rms[i]) for i in (0, n_frames // 2, n_frames)],
                frame_change=[float(dif[i]) for i in (0, n_frames // 2, n_frames - 1)])


@app.local_entrypoint()
def gen_memno():
    jobs = [generate_memno_ns.spawn(1e-5, 3.2, 0.1, 512, 5e-4, "ns_memno_nu1e-5"),
            generate_memno_ns.spawn(1e-3, 16.0, 0.5, 256, 1e-3, "ns_memno_nu1e-3")]
    for j in jobs:
        print(j.get(), flush=True)


@app.local_entrypoint()
def gen_kf():
    print(generate_kf.remote())


@app.local_entrypoint()
def sweep(sweep: str, limit: int = 0, show: bool = False):
    lines = [l.split() for l in open(sweep) if l.strip() and not l.startswith("#")]
    lines = lines[:limit] if limit else lines
    print(f"{len(lines)} runs from {sweep}", flush=True)
    calls = [(run_dir(a), train.spawn(a)) for a in lines]
    n_fail = 0
    for rd, h in calls:
        try:
            r = h.get()
            print(f"{r['status']} runs/{r['run']} {r.get('seconds', 0):.0f}s {r.get('gpu', '')}", flush=True)
            if show:
                print(r.get("tail", ""), flush=True)
        except Exception as e:
            n_fail += 1
            print(f"FAILED runs/{rd}: {str(e)[-800:]}", flush=True)
    print(f"done, {n_fail} failed", flush=True)
