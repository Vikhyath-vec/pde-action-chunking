"""Train a 1D FFNO with a memory layer (LSTM, GRU, S4D or none) that predicts c frames per call.

Each step uses whole trajectories with teacher forcing. Also trains the alternative chunk decoders:
flow map (--flow), joint refinement (--refine) and joint denoising (--diffuse).

  python src/train/train_memory.py --data ks_memno_nu0.1 --res 32 --c 4 --memory lstm"""
import argparse, json, math, os, time
import numpy as np
import torch
import sys
sys.path[:0] = ["src", "experiments"]
from models.models1d import MemFFNO1d, FlowMemFFNO1d, CoupledChunkFFNO1d, DiffusionChunkFFNO1d, rollout_mem
from train.train1d import load_data, nrmse

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="ks_memno_nu0.1")
    p.add_argument("--res", type=int, default=32)
    p.add_argument("--obs", default="sub")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--c", type=int, default=1)
    p.add_argument("--memory", default="lstm", choices=["lstm", "gru", "s4d", "none"])
    p.add_argument("--h", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--traj_batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=12800)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--train_frames", type=int, default=26, help="use the first this many frames of each trajectory (0 = all)")
    p.add_argument("--loss_last_only", action="store_true", help="big-jump model: supervise only the last frame of a call")
    p.add_argument("--flow", action="store_true", help="flow-map decoder: every frame of the chunk is predicted from its start")
    p.add_argument("--mem_pos", type=int, default=-1, help="memory after this many FFNO layers (-1: the middle)")
    p.add_argument("--film_lr_mult", type=float, default=10.0, help="--flow: learning-rate multiplier of the FiLM networks")
    p.add_argument("--refine", type=int, default=0, help="joint refinement rounds after the trunk (0 = off)")
    p.add_argument("--mix", default="conv", choices=["none", "conv", "attn"], help="--refine/--diffuse: mixing along the chunk axis")
    p.add_argument("--r_layers", type=int, default=1, help="--refine: spatial FFNO layers inside each round")
    p.add_argument("--diffuse", type=int, default=0, help="joint denoising steps per call (0 = off)")
    p.add_argument("--causal", action="store_true", help="frame j only sees frames <= j in the chunk-axis mixing")
    p.add_argument("--chunk_pos", action="store_true", help="--diffuse: learned position embedding along the chunk axis")
    p.add_argument("--clip", type=float, default=0.0, help="gradient-norm clip (0 = off)")
    p.add_argument("--t0", type=int, default=3, help="first input frame, in training and in rollouts")
    p.add_argument("--eval_every", type=int, default=3200)
    p.add_argument("--ckpt_every", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    return p.parse_args(argv)


@torch.no_grad()
def evaluate(model, test, args, F_train, n_save=32):
    model.eval()
    c, t0 = args.c, args.t0
    pred = torch.cat([rollout_mem(model, test[i:i + 128, t0], test.shape[1] - 1 - t0) for i in range(0, len(test), 128)])
    err = nrmse(pred, test[:, t0 + 1:])  # (N, F-1-t0)
    # teacher-forced error at each chunk position
    idx = torch.arange(t0, F_train - c, c, device=test.device)
    out = torch.cat([model(test[i:i + 128][:, idx]) for i in range(0, len(test), 128)])  # (N, T, c, S)
    tgt = torch.stack([test[:, idx + j] for j in range(1, c + 1)], dim=2)
    eps = nrmse(out, tgt).mean((0, 1))
    model.train()
    return err.cpu().numpy(), eps.cpu().numpy(), pred[:n_save].half().cpu().numpy()


def main(argv=None):
    a = get_args(argv)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    train, test, meta = load_data(a)
    if a.train_frames:
        train = train[:, :a.train_frames]
    train, test = train.to(dev), test.to(dev)
    Ntr, F, S = train.shape
    c = a.c
    scale = train.std().item()
    name = "_".join(x for x in [f"r{a.res}", f"mem{a.memory}", "flow" if a.flow else "",
                                f"ref{a.refine}{a.mix}{'cau' if a.causal else ''}" if a.refine else "",
                                f"dif{a.diffuse}{a.mix}{'cau' if a.causal else 'bi'}{'cpos' if a.chunk_pos else ''}" if a.diffuse else "",
                                f"pos{a.mem_pos}" if a.mem_pos >= 0 else "", f"c{c}", a.tag, f"s{a.seed}"] if x)
    out_dir = f"runs/{a.data}/{name}"
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(vars(a), data_meta=meta, scale=scale, Ntr=Ntr, F=F, S=S, dt=meta["dt"], out_dir=out_dir,
                   arch="flowmemffno" if a.flow else "diffusionchunkffno" if a.diffuse else
                   "coupledchunkffno" if a.refine else "memffno"),
              open(f"{out_dir}/config.json", "w"), indent=1)
    mem_kw = dict(S=S, h=a.h, n_layers=a.n_layers, scale=scale, memory=a.memory,
                  mem_pos=None if a.mem_pos < 0 else a.mem_pos)
    assert sum(map(bool, (a.flow, a.refine, a.diffuse))) <= 1, "pick at most one of --flow, --refine, --diffuse"
    model = (FlowMemFFNO1d(tau=c, **mem_kw) if a.flow else
             DiffusionChunkFFNO1d(c=c, steps=a.diffuse, mix=a.mix, causal=a.causal, chunk_pos=a.chunk_pos,
                                  r_layers=a.r_layers, **mem_kw) if a.diffuse else
             CoupledChunkFFNO1d(c=c, refine=a.refine, mix=a.mix, r_layers=a.r_layers,
                                causal=a.causal, **mem_kw) if a.refine else
             MemFFNO1d(c=c, **mem_kw)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    is_ssm = lambda n_: n_.startswith("s4_") and not n_.startswith("s4_out")     # no decay, as in S4
    named = list(model.named_parameters())
    opt = torch.optim.AdamW([dict(params=[p for n_, p in named if not is_ssm(n_) and not n_.startswith("film.")]),
                             dict(params=[p for n_, p in named if is_ssm(n_)], weight_decay=0.0),
                             dict(params=[p for n_, p in named if n_.startswith("film.")], lr=a.lr * a.film_lr_mult)],
                            lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    g = torch.Generator(device=dev).manual_seed(a.seed)
    log = dict(step=[], loss=[], eval_step=[], eval_err_mean=[], eval_eps=[])
    t_start, run_loss, step0, perm = time.time(), 0.0, 0, None
    ckpt = f"{out_dir}/ckpt.pt"
    if a.ckpt_every and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step0, log = ck["step"], ck["log"]
        print(f"[{name}] resumed from step {step0}", flush=True)
    nb = Ntr // a.traj_batch
    for step in range(step0 + 1, a.steps + 1):
        if perm is None or (step - 1) % nb == 0:
            perm = torch.randperm(Ntr, device=dev, generator=g)
        ii = perm[((step - 1) % nb) * a.traj_batch:((step - 1) % nb + 1) * a.traj_batch]
        # random offset so every frame is used as a target
        s = a.t0 + int(torch.randint(0, c, (1,), device=dev, generator=g)) if F - a.t0 - 1 >= 2 * c else a.t0
        idx = torch.arange(s, F - c, c, device=dev)
        u = train[ii]
        tgt = torch.stack([u[:, idx + j] for j in range(1, c + 1)], dim=2)
        out = model.train_pair(u[:, idx], tgt, gen=g) if a.diffuse else (model(u[:, idx]), tgt)
        out, tgt = out
        loss = nrmse(out[:, :, -1], tgt[:, :, -1]).mean() if a.loss_last_only else nrmse(out, tgt).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        sched.step()
        run_loss += loss.item() if step % 50 == 0 else 0.0
        if step % 500 == 0:
            log["step"].append(step); log["loss"].append(run_loss / 10); run_loss = 0.0
            print(f"[{name}] step {step} loss {log['loss'][-1]:.4f} {time.time() - t_start:.0f}s", flush=True)
        if a.ckpt_every and step % a.ckpt_every == 0 and step < a.steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, log=log), ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
        if step % a.eval_every == 0 or step == a.steps:
            err, eps, pred_save = evaluate(model, test, a, F)
            em = err.mean(0)
            log["eval_step"].append(step); log["eval_err_mean"].append(em.tolist()); log["eval_eps"].append(eps.tolist())
            w = F - 1 - a.t0
            print(f"[{name}] EVAL step {step}: rollout nRMSE time-avg to frame {F - 1}: {em[:w].mean():.4f}, "
                  f"at frame {F - 1}: {em[w - 1]:.4f} | eps: {eps[0]:.4f}..{eps[-1]:.4f}", flush=True)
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
