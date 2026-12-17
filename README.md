# Action chunking for neural PDE surrogates (10-749)

A neural PDE surrogate is usually trained to predict one time step and then rolled out by feeding its own output back in. This repository tests a simple alternative borrowed from robot learning: predict a chunk of `c` future frames per call. We train FFNO and U-Net surrogates on 1D and 2D PDEs (heat, Burgers, KdV-Burgers, Kuramoto-Sivashinsky, Nikolaevskiy, Navier-Stokes, Kolmogorov flow) and measure how rollout error and compute change with the chunk length.

![1D compute-error frontier](figures/frontier_1d.png)

*Rollout error against compute per simulated frame on 1D Kuramoto-Sivashinsky, for different grids and chunk lengths `c`. Hollow points are one-step models.*

![Chunk decoders](figures/decoders.png)

*Error of three alternative chunk decoders relative to a plain linear head.*

## Setup

Python 3.10 or newer.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Every command below runs from the repository root. `modal` is only needed to run sweeps or 2D data generation on cloud GPUs.

## Layout

```
src/
  data/         PDE solvers and dataset generation
  models/       1D and 2D models (FFNO, FFNO with memory, U-Net, chunk decoders)
  train/        training scripts and sweep launchers (local and Modal)
  eval/         shared evaluation code (rollouts, Lyapunov exponents, compute-error frontier)
experiments/
  <name>/
    sweeps/     one training run per line
    *.py        analysis and plotting scripts
    results/    scored results (JSON)
    figures/    plots
  main_figures.py
runs/           config.json and metrics.json for every trained model, by dataset
figures/        main figures
```

## Data

Datasets are not included. Generate them into `data/` with

```
bash src/data/make_datasets.sh
```

That script lists the exact command for every dataset. The 1D datasets take a few minutes each on a CPU. The 2D Navier-Stokes and Kolmogorov datasets need a GPU and run on Modal.

## Training

There are three training scripts:

- `src/train/train1d.py`: 1D models that take `k` history frames and predict `c` frames, trained on random windows. Also supports input noise, pushforward and DAgger training.
- `src/train/train_memory.py`: 1D FFNO trained on whole trajectories, with an optional memory layer (LSTM, GRU or S4D) and alternative chunk decoders (flow map, joint refinement, joint denoising).
- `src/train/train2d.py`: 2D FFNO and U-Net.

Train a single model:

```
python src/train/train1d.py --data ks22 --res 64 --k 1 --c 8 --h 64 --steps 4000 --seed 0 --device cpu
```

Each run writes `runs/<dataset>/<run name>/` with `config.json`, `metrics.json`, the weights `model.pt` and rollout predictions `eval.npz`. Run names follow `r<grid>_k<history>_c<chunk>_<tag>_s<seed>`. Only `config.json` and `metrics.json` are committed, so scripts that reload models or rollouts need the runs to be retrained first.

Each experiment's `sweeps/` folder holds its training runs, one argument list per line. Run a sweep locally, or on Modal GPUs and then fetch the results:

```
python src/train/run_sweep.py experiments/chunk_length/sweeps/small_pdes.txt
modal run src/train/modal_sweep.py --sweep experiments/ks_frontier/sweeps/frontier.txt
modal run src/train/modal_2d.py::sweep --sweep experiments/ns_scale/sweeps/width_grid.txt
python src/train/modal_fetch.py --sweep experiments/ks_frontier/sweeps/frontier.txt
```

`modal_sweep.py` uses `train_memory.py` for lines that contain `--memory` and `train1d.py` otherwise.

## Evaluation

Every analysis script says what it does and how to run it at the top of the file. The main pipeline is

```
python src/eval/frontier.py --dim 1d          # score the 1D models -> experiments/ks_frontier/results/
python src/eval/frontier.py --dim 2d
python experiments/chunk_decoders/score.py    # score the chunk decoders
python experiments/main_figures.py            # -> figures/
```

`main_figures.py` only needs the committed results, so it runs without data, weights or a GPU.

## Experiments

| Folder | What it tests |
|---|---|
| `chunk_length` | Rollout error vs chunk length on heat and KS (L = 22), with budget, loss and frame-rate controls |
| `capacity` | Whether network width or training-set size moves the best chunk length |
| `frame_spacing` | The same KS trajectories stored at different time steps |
| `partial_observation` | Memory vs chunking when the grid misses part of the solution (Burgers, KS L = 64) |
| `dissipation` | KdV-Burgers with viscosity from 0 to 0.1 |
| `one_step_stabilizers` | Input noise, residual form, spectral norm, pushforward and DAgger for one-step models, compared with chunking |
| `error_growth_onset` | Whether the best chunk length follows the time at which the PDE starts amplifying errors |
| `training_budget` | Every small-PDE setting from 4k to 256k training steps |
| `separation_example` | A small linear and nonlinear PDE where the best one-step model diverges but chunked models do not |
| `unet_1d` | A 1D U-Net in place of the FFNO on the small PDEs |
| `kolmogorov_2d` | 2D Kolmogorov flow with FFNO and U-Net |
| `memory_small` | History inputs vs chunking on KS at small scale |
| `ks_scale` | 1D KS at larger scale: width, grid resolution and chunk length |
| `ks_controls` | Controls for the 1D scale results: frame spacing, training length, jump models, memory, U-Net |
| `ns_scale` | 2D Navier-Stokes: width, grid resolution and chunk length |
| `ks_frontier` | Compute-error frontier across grids and chunk lengths |
| `chunk_decoders` | Flow-map, joint-refinement and linear-head chunk decoders |
| `joint_denoising` | Producing the chunk by joint denoising |
| `error_dynamics` | How errors grow and propagate: Lyapunov exponents, Lipschitz constants, contraction of the true PDE |
| `chunk_law` | A model of rollout error from per-call error and error growth, and how well it predicts the best chunk length |
| `execution_horizon` | Executing only the first `h` of `c` predicted frames, without retraining |
| `inference_cost` | Compute cost of the surrogates, batch effects, and break-even against classical solvers |
