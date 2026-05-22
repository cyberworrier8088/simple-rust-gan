# simple-rust-gan

Small Rust GAN trainer for MNIST/NIST-style `28x28` IDX images.

## What it does

- Trains a lightweight GAN mostly from scratch in Rust
- Uses Candle as the minimal tensor backend, with optional CUDA GPU support
- Loads local `train-images-idx3-ubyte.gz` data without heavyweight dataset libraries
- Saves a preview image after every epoch into `outputs/epoch_XXX.png`
- Uses stronger quality and stability tricks for cleaner digits at lower cost:
  - deeper generator and discriminator
  - pixel normalization in the generator
  - minibatch standard deviation in the discriminator
  - one-sided label smoothing with small label flips
  - decaying instance noise
  - feature matching loss for less mode collapse
  - separate generator and discriminator learning rates
  - multiple discriminator updates per generator step

## Dataset

Put the MNIST image file here:

`data/mnist/train-images-idx3-ubyte.gz`

This project currently trains on images only, so labels are not required.

## Run

CPU:

```powershell
cargo run --release
```

Safe release build chooser:

```powershell
.\build-release.cmd
```

Force CUDA GPU build:

```powershell
cargo build --release --features cuda
```

If PowerShell blocks `.ps1` files on your machine, use the `.cmd` file above instead. The PowerShell helper is still included, but it is optional.

Direct CUDA commands work only if the NVIDIA CUDA Toolkit is installed and `nvcc` is available in `PATH`:

```powershell
cargo build --release --features cuda
cargo run --release --features cuda
```

If `nvcc --version` fails, the CUDA toolchain is not installed correctly for Rust CUDA builds yet.

## Dataset behavior

On first run, the app automatically downloads:

- `train-images-idx3-ubyte.gz`

into `data/mnist/` if it is missing.

## Config

Environment variables:

- `GAN_DATA_DIR` default: `data/mnist`
- `GAN_OUTPUT_DIR` default: `outputs`
- `GAN_EPOCHS` default: `40`
- `GAN_BATCH_SIZE` default: `160`
- `GAN_LR` sets both learning rates together
- `GAN_G_LR` default: `0.0002`
- `GAN_D_LR` default: `0.00015`
- `GAN_PREVIEW_INTERVAL` default: `1`
- `GAN_DISCRIMINATOR_STEPS` default: `2`
- `GAN_FEATURE_MATCH_WEIGHT` default: `0.08`
- `GAN_SEED` default: `42`
- `GAN_USE_GPU` default: `true`

Higher-quality example:

```powershell
$env:GAN_EPOCHS="60"
$env:GAN_BATCH_SIZE="192"
$env:GAN_G_LR="0.0002"
$env:GAN_D_LR="0.00015"
$env:GAN_DISCRIMINATOR_STEPS="2"
$env:GAN_FEATURE_MATCH_WEIGHT="0.1"
cargo run --release
```
