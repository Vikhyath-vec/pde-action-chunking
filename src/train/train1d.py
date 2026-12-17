"""Train a 1D model that takes k history frames and predicts the next c frames, then evaluate rollouts.

  python src/train/train1d.py --data ks_nu0.1 --res 64 --k 1 --c 4

Writes runs/<data>/<run_name>/{config.json, metrics.json, model.pt, eval.npz}."""
import argparse, json, math, os, time
import numpy as np
import torch
import sys
sys.path[:0] = ["src", "experiments"]
from models.models1d import build_model, rollout
from data.pde1d import fourier_resample


# Disable TF32 so results match across GPUs.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="ks_nu0.1")
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--obs", default="sub", choices=["sub", "fourier"], help="point subsampling or Fourier truncation")
    p.add_argument("--k", type=int, default=1, help="history frames in")
    p.add_argument("--c", type=int, default=1, help="chunk frames out")
    p.add_argument("--stride", type=int, default=1, help="frame stride (coarsen dataset dt)")
    p.add_argument("--train_frames", type=int, default=None, help="only use frames [0, train_frames) for training")
    p.add_argument("--n_train", type=int, default=None, help="subsample training trajectories")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--h", type=int, default=128)
    p.add_argument("--modes", type=int, default=None)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--residual", action="store_true")
    p.add_argument("--spectral_norm", action="store_true")
    p.add_argument("--noise", type=float, default=0.0, help="input-noise std (units of data std)")
    p.add_argument("--noise_solver", type=float, default=0.0,
                   help="input-noise std whose targets are the true solver's evolution of the perturbed state")
    p.add_argument("--noise_pool", type=int, default=16384, help="number of precomputed perturbed samples")
    p.add_argument("--noise_frac", type=float, default=0.5, help="fraction of each batch drawn from the perturbed pool")
    p.add_argument("--traj_batch", type=int, default=0,
                   help="whole trajectories per step, using every window of each (overrides --bs)")
    p.add_argument("--warmup", type=int, default=-1, help="warmup steps; -1: min(500, steps // 10)")
    p.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping threshold; 0 turns it off")
    p.add_argument("--train_from", type=int, default=0, help="train only on windows whose last input frame is at or after this index")
    p.add_argument("--loss_last_only", action="store_true", help="supervise only the last chunk frame")
    p.add_argument("--pushforward", type=float, default=0.0,
                   help="fraction of each batch whose inputs come from the model's own rollout (pushforward trick)")
    p.add_argument("--pf_calls", type=int, default=None,
                   help="unrolled calls for pushforward inputs (default ceil(k/c))")
    p.add_argument("--pf_random", action="store_true",
                   help="draw the number of unrolled calls uniformly from 1..pf_calls at every step")
    p.add_argument("--dagger", type=int, default=0,
                   help="number of DAgger rounds during training")
    p.add_argument("--dagger_pool", type=int, default=8192, help="states added per DAgger round")
    p.add_argument("--dagger_horizon", type=int, default=40, help="rollout length (frames) for DAgger states")
    p.add_argument("--dagger_frac", type=float, default=0.5, help="fraction of each batch drawn from the DAgger pool")
    p.add_argument("--t0", type=int, default=3, help="rollout starts from frame t0 (history t0-k+1..t0)")
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--arch", default="ffno", choices=["ffno", "unet"], help="unet: periodic 1D U-Net (h=56 has 1.25M parameters)")
    p.add_argument("--ckpt_every", type=int, default=0,
                   help="save a resumable checkpoint every this many steps (0 = off)")
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def load_data(args):
    d = torch.load(f"data/{args.data}.pt")
    meta = d["meta"]
    out = []
    for split in ("train", "test"):
        u = d[split][:, :: args.stride]
        S = u.shape[-1]
        if args.res != S:
            u = u[..., :: S // args.res] if args.obs == "sub" else fourier_resample(u.double(), args.res).float()
        out.append(u.contiguous())
    return out[0], out[1], meta


def nrmse(pred, y):
    return (pred - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-8)


def noise_pool(train, meta, args, scale, c):
    """Perturbed training states with targets from the true solver over c frames."""
    from data.pde1d import ETDRK4
    assert args.k == 1 and args.stride == 1 and train.shape[-1] == meta["save_nx"], "solver noise: k=1, full stored grid"
    g = torch.Generator().manual_seed(10_000 + args.seed)
    Ntr, F, S = train.shape
    i = torch.randint(0, Ntr, (args.noise_pool,), generator=g)
    t = torch.randint(0, F - c, (args.noise_pool,), generator=g)
    x = train.cpu()[i, t].double()
    x = x + args.noise_solver * scale * torch.randn(x.shape, generator=g, dtype=torch.float64)
    solver = ETDRK4(meta["pde"], meta["nx"], meta["Lx"], meta["nu"], meta["h"], beta=meta.get("beta", 0.0))
    ys, t0 = [], time.time()
    for j in range(0, len(x), 4096):
        up = fourier_resample(x[j:j + 4096], meta["nx"])
        ys.append(solver.evolve(up, meta["dt"], c)[:, 1:, :: meta["nx"] // S].float())
    print(f"noise pool: {len(x)} perturbed samples evolved {c} frames in {time.time() - t0:.0f}s", flush=True)
    return x.float()[:, None], torch.cat(ys)


def solver_label(x, meta, c, S):
    """True solver's evolution of states x (n, S) over c frames, on the data grid."""
    from data.pde1d import ETDRK4
    solver = ETDRK4(meta["pde"], meta["nx"], meta["Lx"], meta["nu"], meta["h"], beta=meta.get("beta", 0.0))
    ys = []
    for j in range(0, len(x), 4096):
        up = fourier_resample(x[j:j + 4096].double(), meta["nx"])
        ys.append(solver.evolve(up, meta["dt"], c)[:, 1:, :: meta["nx"] // S].float())
    return torch.cat(ys)


@torch.no_grad()
def dagger_round(model, train, meta, args, gen):
    """Roll the model out from random training states and label the states it visits with the true solver."""
    assert args.k == 1 and args.stride == 1 and train.shape[-1] == meta["save_nx"], "dagger: k=1, full stored grid"
    Ntr, F, S = train.shape
    c, dev = args.c, train.device
    calls = max(2, args.dagger_horizon // c)
    model.eval()
    xs, es, n, tried = [], [], 0, 0
    while n < args.dagger_pool and tried < 64 * args.dagger_pool:
        i = torch.randint(0, Ntr, (256,), generator=gen).to(dev)
        t = torch.randint(0, F - calls * c, (256,), generator=gen).to(dev)
        pred = rollout(model, train[i, t][:, None], (calls - 1) * c, 1, c)
        vis = pred[:, c - 1::c]  # inputs of calls 2..calls
        true = train[i[:, None], t[:, None] + c * torch.arange(1, calls, device=dev)[None]]
        e = nrmse(vis, true)
        ok = torch.isfinite(vis).all(-1) & (e < 1)
        xs.append(vis[ok].cpu()); es.append(e[ok].cpu())
        n += int(ok.sum()); tried += ok.numel()
    model.train()
    perm = torch.randperm(n, generator=gen)[: args.dagger_pool]
    x, e = torch.cat(xs)[perm], torch.cat(es)[perm]
    y = solver_label(x, meta, c, S)
    stats = dict(n=len(x), kept=n / max(tried, 1), err_median=float(e.median()), err_p90=float(e.quantile(0.9)))
    return x[:, None], y, stats


@torch.no_grad()
def evaluate(model, test, args, n_save=32):
    model.eval()
    k, c, t0 = args.k, args.c, args.t0
    F = test.shape[1]
    preds = []
    for i in range(0, len(test), 128):
        u = test[i:i + 128]
        preds.append(rollout(model, u[:, t0 - k + 1:t0 + 1], F - 1 - t0, k, c))
    pred = torch.cat(preds)
    err = nrmse(pred, test[:, t0 + 1:])  # (N, F-1-t0)
    # teacher-forced error at each chunk position
    eps = torch.zeros(c, device=test.device)
    ts = list(range(k - 1, F - c))
    for t in ts:
        y = test[:, t + 1:t + 1 + c]
        eps += nrmse(model(test[:, t - k + 1:t + 1]), y).mean(0)
    eps /= len(ts)
    model.train()
    return err.cpu().numpy(), eps.cpu().numpy(), pred[:n_save].half().cpu().numpy()


def main(argv=None):
    args = get_args(argv)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    train, test, meta = load_data(args)
    if args.n_train:
        train = train[: args.n_train]
    if args.train_frames:
        train = train[:, : args.train_frames]
    train, test = train.to(dev), test.to(dev)
    Ntr, F, S = train.shape
    k, c = args.k, args.c
    assert args.t0 >= k - 1
    scale = train.std().item()

    name = args.out or "_".join(x for x in [f"r{args.res}", args.obs if args.obs != "sub" else "",
                                             args.arch if args.arch != "ffno" else "",
                                             f"k{k}", f"c{c}", args.tag, f"s{args.seed}"] if x)
    out_dir = f"runs/{args.data}{'_st' + str(args.stride) if args.stride > 1 else ''}/{name}"
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(vars(args), data_meta=meta, scale=scale, Ntr=Ntr, F=F, S=S,
               dt=meta["dt"] * args.stride, out_dir=out_dir)
    json.dump(cfg, open(f"{out_dir}/config.json", "w"), indent=1)

    model = build_model(args.arch, k=k, c=c, S=S, h=args.h, modes=args.modes, n_layers=args.n_layers, scale=scale,
                        residual=args.residual, spectral_norm=args.spectral_norm).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = min(500, args.steps // 10) if args.warmup < 0 else args.warmup
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (args.steps - warm))))
    g = torch.Generator(device=dev).manual_seed(args.seed)
    pool = None
    if args.noise_solver > 0:
        px, py = noise_pool(train, meta, args, scale, c)
        pool = (px.to(dev), py.to(dev))
        m_pool = int(round(args.noise_frac * args.bs))
    m_pf = int(round(args.pushforward * args.bs))
    pf_calls = args.pf_calls or -(-k // c)
    g_cpu = torch.Generator().manual_seed(20_000 + args.seed)
    dpool, m_dag = None, int(round(args.dagger_frac * args.bs))
    dagger_steps = {round(r * args.steps / (args.dagger + 1)) for r in range(1, args.dagger + 1)} if args.dagger else set()
    off_in = torch.arange(-k + 1, 1, device=dev)
    off_out = torch.arange(1, c + 1, device=dev)

    perm = None
    assert not (args.traj_batch and (pool is not None or m_pf or args.dagger)), "--traj_batch is plain teacher forcing"
    log = dict(step=[], loss=[], eval_step=[], eval_err_mean=[], eval_eps=[], dagger=[])
    t_start, run_loss, step0 = time.time(), 0.0, 0
    ckpt_path = f"{out_dir}/ckpt.pt"
    if args.ckpt_every:
        assert not args.dagger and args.noise_solver == 0, "checkpointing does not save the DAgger / noise pools"
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=dev)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            step0, log, run_loss = ck["step"], ck["log"], ck["run_loss"]
            t_start -= ck["elapsed"]
            g.manual_seed(args.seed + 7919 * step0)
            g_cpu.manual_seed(20_000 + args.seed + 7919 * step0)
            print(f"[{name}] resumed from step {step0}", flush=True)
    for step in range(step0 + 1, args.steps + 1):
        if step in dagger_steps:
            t_d = time.time()
            dx, dy, st = dagger_round(model, train, meta, args, g_cpu)
            dx, dy = dx.to(dev), dy.to(dev)
            dpool = (dx, dy) if dpool is None else (torch.cat([dpool[0], dx]), torch.cat([dpool[1], dy]))
            log["dagger"].append(dict(step=step, pool=len(dpool[0]), **st))
            print(f"[{name}] DAgger round at step {step}: {st['n']} visited states (kept {st['kept']:.0%}, median error "
                  f"{st['err_median']:.4f}, 90th pct {st['err_p90']:.4f}), pool {len(dpool[0])}, {time.time() - t_d:.0f}s", flush=True)
        if args.traj_batch:
            nb = Ntr // args.traj_batch
            if perm is None or (step - 1) % nb == 0:
                perm = torch.randperm(Ntr, device=dev, generator=g)
            ii = perm[((step - 1) % nb) * args.traj_batch:((step - 1) % nb + 1) * args.traj_batch]
            tt = torch.arange(max(k - 1, args.train_from), F - c, device=dev)
            i, t = ii.repeat_interleave(len(tt)), tt.repeat(len(ii))
        else:
            i = torch.randint(0, Ntr, (args.bs,), device=dev, generator=g)
            t = torch.randint(max(k - 1, args.train_from), F - c, (args.bs,), device=dev, generator=g)
        x = train[i[:, None], t[:, None] + off_in]
        y = train[i[:, None], t[:, None] + off_out]
        if args.noise > 0:
            x = x + args.noise * scale * torch.randn(x.shape, device=dev, generator=g)
        if pool is not None:
            j = torch.randint(0, len(pool[0]), (m_pool,), device=dev, generator=g)
            x = torch.cat([x[m_pool:], pool[0][j]], 0)
            y = torch.cat([y[m_pool:], pool[1][j]], 0)
        if m_pf > 0:
            # replace the first m_pf input windows with the model's own rollout
            n_pf = int(torch.randint(1, pf_calls + 1, (1,), generator=g_cpu)) if args.pf_random else pf_calls
            ip = torch.randint(0, Ntr, (m_pf,), device=dev, generator=g)
            tp = torch.randint(k - 1 + n_pf * c, F - c, (m_pf,), device=dev, generator=g)
            with torch.no_grad():
                w = train[ip[:, None], (tp - n_pf * c)[:, None] + off_in]
                for _ in range(n_pf):
                    w = torch.cat([w, model(w)], 1)[:, -k:]
                # fall back to the true window where the rollout diverged
                w_true = train[ip[:, None], tp[:, None] + off_in]
                bad = ~torch.isfinite(w).all(-1).all(-1) | (nrmse(w[:, -1], w_true[:, -1]) > 1)
                w = torch.where(bad[:, None, None], w_true, w)
            x = torch.cat([w, x[m_pf:]], 0)
            y = torch.cat([train[ip[:, None], tp[:, None] + off_out], y[m_pf:]], 0)
        if dpool is not None:
            j = torch.randint(0, len(dpool[0]), (m_dag,), device=dev, generator=g)
            x = torch.cat([x[m_dag:], dpool[0][j]], 0)
            y = torch.cat([y[m_dag:], dpool[1][j]], 0)
        pred = model(x)
        l = nrmse(pred[:, -1:], y[:, -1:]) if args.loss_last_only else nrmse(pred, y)
        loss = l.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        sched.step()
        run_loss += loss.item() if step % 50 == 0 else 0.0
        if step % 500 == 0:
            log["step"].append(step)
            log["loss"].append(run_loss / 10)
            run_loss = 0.0
            mem = torch.mps.driver_allocated_memory() / 2**30 if dev.type == "mps" else 0.0
            print(f"[{name}] step {step} loss {log['loss'][-1]:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{time.time() - t_start:.0f}s mps {mem:.2f}GB", flush=True)
        if args.ckpt_every and step % args.ckpt_every == 0 and step < args.steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, log=log,
                            run_loss=run_loss, elapsed=time.time() - t_start), ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
        if step % args.eval_every == 0 or step == args.steps:
            err, eps, pred_save = evaluate(model, test, args)
            if dev.type == "mps":
                torch.mps.empty_cache()
            em = err.mean(0)
            log["eval_step"].append(step)
            log["eval_err_mean"].append(em.tolist())
            log["eval_eps"].append(eps.tolist())
            marks = [m for m in (10, 25, 50, len(em)) if m <= len(em)]
            print(f"[{name}] EVAL step {step}: rollout nRMSE " +
                  " ".join(f"@{m}={em[m - 1]:.4f}" for m in marks) +
                  f" | mean first 25: {em[:25].mean():.4f} | eps_c: {eps[-1]:.4f}", flush=True)

    train_time = time.time() - t_start
    torch.save(model.state_dict(), f"{out_dir}/model.pt")
    np.savez_compressed(f"{out_dir}/eval.npz", err=err, eps=eps, pred=pred_save)
    metrics = dict(n_params=n_params, train_time=train_time, final_err_mean=em.tolist(), eps=eps.tolist(),
                   mean_first25=float(em[:25].mean()), log=log)
    json.dump(metrics, open(f"{out_dir}/metrics.json", "w"))
    if args.ckpt_every and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"[{name}] done in {train_time:.0f}s, params {n_params}")
    return metrics


if __name__ == "__main__":
    main()
