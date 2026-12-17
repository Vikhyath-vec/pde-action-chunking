#!/usr/bin/env bash
# Generate every dataset used by the experiments into data/. Run from the repository root.
set -e
mkdir -p data

# 1D datasets
python src/data/generate.py --pde burgers --nu 0.0031830988618379067 --Lx 2.0 --nx 2048 --save_nx 512 --dt 0.02 --T 2.0 --h 0.0002 --ic random_fourier --n_train 1024 --name burgers
python src/data/generate.py --pde heat --nu 0.02 --Lx 6.283185307179586 --nx 64 --save_nx 64 --T 20.0 --h 0.1 --ic grf --grf_kmax 8 --n_train 512 --n_test 128 --name heat_nu0.02
python src/data/generate.py --pde kdvb --beta 0.02 --nu 0.0 --Lx 6.283185307179586 --nx 256 --save_nx 64 --T 20.0 --h 0.002 --ic random_fourier --n_train 512 --n_test 128 --name kdvb_nu0
python src/data/generate.py --pde kdvb --beta 0.02 --nu 0.001 --Lx 6.283185307179586 --nx 256 --save_nx 64 --T 20.0 --h 0.002 --ic random_fourier --n_train 512 --n_test 128 --name kdvb_nu0.001
python src/data/generate.py --pde kdvb --beta 0.02 --nu 0.003 --Lx 6.283185307179586 --nx 256 --save_nx 64 --T 20.0 --h 0.002 --ic random_fourier --n_train 512 --n_test 128 --name kdvb_nu0.003
python src/data/generate.py --pde kdvb --beta 0.02 --nu 0.01 --Lx 6.283185307179586 --nx 256 --save_nx 64 --T 20.0 --h 0.002 --ic random_fourier --n_train 512 --n_test 128 --name kdvb_nu0.01
python src/data/generate.py --pde kdvb --beta 0.02 --nu 0.03 --Lx 6.283185307179586 --nx 256 --save_nx 64 --T 20.0 --h 0.002 --ic random_fourier --n_train 512 --n_test 128 --name kdvb_nu0.03
python src/data/generate.py --pde kdvb --beta 0.02 --Lx 6.283185307179586 --nx 256 --save_nx 64 --T 5.0 --h 0.002 --ic random_fourier --n_train 512 --n_test 128 --name kdvb_nu0.1
python src/data/generate.py --nu 1.0 --Lx 22.0 --nx 128 --save_nx 64 --dt 0.25 --T 50.0 --h 0.0125 --ic grf --grf_kmax 4 --warmup 100.0 --n_train 512 --n_test 128 --name ks22
python src/data/generate.py --nu 1.0 --Lx 22.0 --nx 128 --save_nx 64 --dt 0.05 --T 50.0 --h 0.0125 --ic grf --grf_kmax 4 --warmup 100.0 --n_train 512 --n_test 128 --name ks22_fine
python src/data/generate.py --nu 0.25 --Lx 22.0 --nx 256 --save_nx 64 --dt 0.25 --T 50.0 --h 0.003125 --ic grf --grf_kmax 4 --warmup 100.0 --n_train 512 --n_test 128 --name ks22_nu0.25
python src/data/generate.py --nu 0.375 --Lx 22.0 --nx 256 --save_nx 64 --dt 0.25 --T 50.0 --h 0.003125 --ic grf --grf_kmax 4 --warmup 100.0 --n_train 512 --n_test 128 --name ks22_nu0.375
python src/data/generate.py --nu 0.5 --Lx 22.0 --nx 128 --save_nx 64 --dt 0.25 --T 50.0 --h 0.00625 --ic grf --grf_kmax 4 --warmup 100.0 --n_train 512 --n_test 128 --name ks22_nu0.5
python src/data/generate.py --nu 1.0 --nx 256 --save_nx 128 --dt 0.25 --T 50.0 --h 0.0125 --ic grf --grf_kmax 10 --warmup 100.0 --n_train 512 --n_test 128 --name ks64
python src/data/generate.py --T 5.0 --ic_waves 21 --name ks_memno_nu0.1
python src/data/generate.py --nx 768 --save_nx 384 --T 5.0 --ic_waves 21 --name ks_memno_nu0.1_s384
python src/data/generate.py --nx 768 --save_nx 384 --dt 0.05 --T 5.0 --ic_waves 21 --name ks_memno_nu0.1_s384_dt0.05
python src/data/generate.py --name ks_nu0.1
python src/data/generate.py --pde nik --nu 0.2 --Lx 50.0 --nx 128 --save_nx 64 --dt 0.25 --T 50.0 --h 0.01 --ic grf --grf_kmax 12 --warmup 200.0 --n_train 512 --n_test 128 --name nik50

# separation examples
python src/data/generate_cosheat.py
python src/data/generate_cosheat_nonlinear.py

# 2D datasets (GPU, on Modal)
modal run src/train/modal_2d.py::gen_memno   # ns_memno_nu1e-3, ns_memno_nu1e-5
modal run src/train/modal_2d.py::gen_kf      # kf40

# full-resolution test trajectories for experiments/chunk_law/carry_law_2d.py
python src/data/generate_ns2d_fine.py --nu 1e-3
python src/data/generate_ns2d_fine.py --nu 1e-5
