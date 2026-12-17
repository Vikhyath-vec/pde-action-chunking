"""Train a 2D model that takes k history frames and predicts the next c frames, then evaluate rollouts.

  python src/train/train2d.py --data ns_memno_nu1e-5 --arch ffno --h 64 --k 1 --c 4 --steps 16000

Writes runs/<data>/r<res>_<arch>2d_k<k>_c<c>[_tag]_s<seed>/."""
import argparse, json, math, os, time
import numpy as np
import torch
import sys
sys.path[:0] = ["src", "experiments"]
from models.models1d import rollout
from models.models2d import build_model2d


# Disable TF32 so results match across GPUs.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="ns2d")
    p.add_argument("--arch", default="ffno", choices=["ffno", "unet"])
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--c", type=int, default=1)
    p.add_argument("--h", type=int, default=48)
    p.add_argument("--modes", type=int, default=0, help="FFNO: Fourier modes kept per axis (0 = all, S // 2)")
    p.add_argument("--res", type=int, default=0, help="observe every (S // res)-th grid point per axis (0: full grid)")
    p.add_argument("--obs", default="sub", choices=["sub", "fourier"], help="with --res: point samples (sub) or spectral "
                   "truncation to res x res (fourier; for grids that do not divide the stored grid)")
    p.add_argument("--traj_batch", type=int, default=0,
                   help="whole trajectories per step, using every window of each (overrides --bs)")
    p.add_argument("--accum", type=int, default=256, help="with --traj_batch: windows per forward pass (the gradient "
                                                         "of the whole batch is accumulated, so this only bounds memory)")
    p.add_argument("--warmup", type=int, default=-1, help="warmup steps; -1: min(500, steps // 10)")
    p.add_argument("--halve_every", type=int, default=0, help="halve the learning rate every this many steps instead of cosine decay")
    p.add_argument("--noise_std", type=float, default=0.0, help="rms of input noise in training, in units of the data std")
    p.add_argument("--noise_band", type=int, nargs=2, default=[0, 0], help="noise only in wavenumbers lo..hi (radial)")
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--t0", type=int, default=3, help="rollout starts from frame t0")
    p.add_argument("--eval_every", type=int, default=8000)
    p.add_argument("--ckpt_every", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true", help="bfloat16 autocast for the convolutional parts (U-Net)")
    return p.parse_args(argv)


def run_name(a):
    return "_".join(x for x in [f"r{a.res or 64}", "fourier" if a.obs == "fourier" else "", f"{a.arch}2d", f"k{a.k}", f"c{a.c}", a.tag, f"s{a.seed}"] if x)


def nrmse(pred, y):
    return (pred - y).flatten(2).norm(dim=-1) / y.flatten(2).norm(dim=-1).clamp_min(1e-8)


@torch.no_grad()
def evaluate(model, test, a, n_save=8):
    model.eval()
    k, c, t0 = a.k, a.c, a.t0
    F = test.shape[1]
    pred = torch.cat([rollout(model, test[i:i + 32, t0 - k + 1:t0 + 1], F - 1 - t0, k, c) for i in range(0, len(test), 32)])
    err = nrmse(pred, test[:, t0 + 1:])
    eps = torch.zeros(c, device=test.device)
    ts = list(range(k - 1, F - c, 4))
    for t in ts:
        eps += nrmse(model(test[:, t - k + 1:t + 1]), test[:, t + 1:t + 1 + c]).mean(0)
    model.train()
    return err.cpu().numpy(), (eps / len(ts)).cpu().numpy(), pred[:n_save].half().cpu().numpy()


def main(argv=None):
    a = get_args(argv)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    d = torch.load(f"data/{a.data}.pt")
    train, test, meta = d["train"].to(dev), d["test"].to(dev), d["meta"]
    if a.res and a.obs == "fourier":
        from data.pde1d import fourier_resample
        down = lambda u: fourier_resample(fourier_resample(u.double(), a.res).transpose(-1, -2), a.res).transpose(-1, -2).float().contiguous()
        train, test = down(train), down(test)
    elif a.res:
        sgrid = train.shape[-1] // a.res
        train, test = train[..., ::sgrid, ::sgrid].contiguous(), test[..., ::sgrid, ::sgrid].contiguous()
    Ntr, F, S = train.shape[0], train.shape[1], train.shape[-1]
    k, c = a.k, a.c
    scale = train.std().item()
    name = run_name(a)
    out_dir = f"runs/{a.data}/{name}"
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(vars(a), data_meta=meta, scale=scale, Ntr=Ntr, F=F, S=S, dt=meta["dt"], out_dir=out_dir, dim=2),
              open(f"{out_dir}/config.json", "w"), indent=1)
    model = build_model2d(a.arch, k=k, c=c, S=S, h=a.h, scale=scale, modes=a.modes or None).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = min(500, a.steps // 10) if a.warmup < 0 else a.warmup
    decay = (lambda s: 0.5 ** (s // a.halve_every)) if a.halve_every else \
        (lambda s: 0.5 * (1 + math.cos(math.pi * (s - warm) / (a.steps - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else decay(s))
    g = torch.Generator(device=dev).manual_seed(a.seed)
    off_in, off_out = torch.arange(-k + 1, 1, device=dev), torch.arange(1, c + 1, device=dev)
    log = dict(step=[], loss=[], eval_step=[], eval_err_mean=[], eval_eps=[])
    perm = None
    t_start, run_loss, step0 = time.time(), 0.0, 0
    ckpt = f"{out_dir}/ckpt.pt"
    if a.ckpt_every and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step0, log, run_loss = ck["step"], ck["log"], ck["run_loss"]
        t_start -= ck["elapsed"]
        g.manual_seed(a.seed + 7919 * step0)
        print(f"[{name}] resumed from step {step0}", flush=True)
    if a.noise_std > 0:
        kf = torch.fft.fftfreq(S, 1 / S, device=dev)
        kr = (kf[:, None] ** 2 + kf[None] ** 2).sqrt().round()
        band_mask = ((kr >= a.noise_band[0]) & (kr <= a.noise_band[1])).float()
    for step in range(step0 + 1, a.steps + 1):
        if a.traj_batch:
            nb = Ntr // a.traj_batch
            if perm is None or (step - 1) % nb == 0:
                perm = torch.randperm(Ntr, device=dev, generator=g)
            ii = perm[((step - 1) % nb) * a.traj_batch:((step - 1) % nb + 1) * a.traj_batch]
            tt = torch.arange(k - 1, F - c, device=dev)
            i_all, t_all = ii.repeat_interleave(len(tt)), tt.repeat(len(ii))
        else:
            i_all = torch.randint(0, Ntr, (a.bs,), device=dev, generator=g)
            t_all = torch.randint(k - 1, F - c, (a.bs,), device=dev, generator=g)
        opt.zero_grad(set_to_none=True)
        loss_val, part = 0.0, a.accum if a.traj_batch else len(i_all)
        for j in range(0, len(i_all), part):
            i, t = i_all[j:j + part], t_all[j:j + part]
            x, y = train[i[:, None], t[:, None] + off_in], train[i[:, None], t[:, None] + off_out]
            if a.noise_std > 0:   # band-limited input noise, clean targets
                nf = torch.fft.fft2(torch.randn(x.shape, device=dev, generator=g)) * band_mask
                nz = torch.fft.ifft2(nf).real
                x = x + a.noise_std * scale * nz / nz.pow(2).mean((-2, -1), keepdim=True).sqrt()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp and dev.type == "cuda"):
                pred = model(x)
            loss = nrmse(pred.float(), y).mean(1).sum() / len(i_all)
            loss.backward()
            loss_val += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run_loss += loss_val if step % 50 == 0 else 0.0
        if step % 500 == 0:
            log["step"].append(step); log["loss"].append(run_loss / 10); run_loss = 0.0
            print(f"[{name}] step {step} loss {log['loss'][-1]:.4f} {time.time() - t_start:.0f}s", flush=True)
        if a.ckpt_every and step % a.ckpt_every == 0 and step < a.steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, log=log,
                            run_loss=run_loss, elapsed=time.time() - t_start), ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
        if step % a.eval_every == 0 or step == a.steps:
            err, eps, pred_save = evaluate(model, test, a)
            em = err.mean(0)
            log["eval_step"].append(step); log["eval_err_mean"].append(em.tolist()); log["eval_eps"].append(eps.tolist())
            marks = [m for m in (8, 16, 32, len(em)) if m <= len(em)]
            print(f"[{name}] EVAL step {step}: rollout nRMSE " + " ".join(f"@{m}={em[m - 1]:.4f}" for m in marks) +
                  f" | eps_c: {eps[-1]:.4f}", flush=True)
    train_time = time.time() - t_start
    torch.save(model.state_dict(), f"{out_dir}/model.pt")
    np.savez_compressed(f"{out_dir}/eval.npz", err=err, eps=eps, pred=pred_save)
    json.dump(dict(n_params=n_params, train_time=train_time, final_err_mean=em.tolist(), eps=eps.tolist(), log=log),
              open(f"{out_dir}/metrics.json", "w"))
    if a.ckpt_every and os.path.exists(ckpt):
        os.remove(ckpt)
    print(f"[{name}] done in {train_time:.0f}s, params {n_params}")


if __name__ == "__main__":
    main()
