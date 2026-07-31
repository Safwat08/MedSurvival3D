# syntax=docker/dockerfile:1.7
#
# medsurvival3d — GPU training/inference image.
#
# Base is plain python:3.12-slim, NOT an nvidia/cuda image. The torch cu128 wheel
# bundles its own CUDA runtime, so the container needs nothing from the host but the
# driver, supplied by `--gpus all`. That removes the base-image-vs-driver pin as a
# thing that can drift. Verified against driver 570.211.01 / CUDA 12.8.
#
# The S3D backbone is NOT baked in. It is the public CC-BY-4.0 release
# MIC-DKFZ/ResEncL-OpenMind-S3D (verified byte-identical to the checkpoint the
# workstation results came from), so the entrypoint fetches it on first use into a
# mounted cache instead. The image therefore stays small, stays pushable, and
# redistributes nobody's weights.
#
# ---------------------------------------------------------------------------------
# Build:
#
#   docker build -t medsurvival3d:latest .
#
# Run:
#
#   docker run --rm --gpus all --shm-size=16g \
#     --user "$(id -u):$(id -g)" \
#     -v "$HOME/.cache/medsurvival3d-ckpt:/ckpt" \
#     -v /path/to/data:/data \
#     -v /path/to/experiments:/exp \
#     medsurvival3d:latest \
#     medsurvival3d-train env=local data=survival exp_dir=/exp \
#       model.chpt_path=/ckpt/checkpoint_final.pth model.save_preds=false
#
#   -v ...:/ckpt   persists the 852 MB backbone so it downloads exactly once.
#   --shm-size     not optional: Docker defaults /dev/shm to 64 MB and PyTorch
#                  DataLoader workers crash on it.
#   --user         keeps files written to /exp owned by you rather than root.
#
# Offline or air-gapped: mount your own copy and no download is attempted, e.g.
#   -v /local/checkpoint_final.pth:/ckpt/checkpoint_final.pth
# ---------------------------------------------------------------------------------

FROM python:3.12-slim

# CACHE WARNING: this ENV block sits above the apt/torch/requirements layers, so
# editing any value here invalidates all of them and forces a ~10 min full rebuild.
# Add volatile settings near the bottom of the file instead.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Runs otherwise die on an interactive `wandb login`.
    WANDB_MODE=offline \
    MEDSURVIVAL3D_CKPT=/ckpt/checkpoint_final.pth

# git: requirements.txt installs dynamic-network-architectures and acvl_utils
#      straight from GitHub.
# build-essential: slim ships no compiler, and some dependencies fall back to
#      building from sdist when no cp312 wheel is published.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

# Pinned to the combination verified on the workstation. Installed before
# requirements.txt so its bare `torch>=2.0.1` resolves against this CUDA build
# rather than pulling the default-index wheel.
RUN pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.11.0 torchvision

WORKDIR /workspace

# Dependencies first, so editing source does not invalidate the install layer.
COPY requirements.txt ./
RUN pip install -r requirements.txt

# pycox creates a data directory inside its own site-packages on first import.
# Trigger that here as root: under `--user` the first import otherwise dies with
# PermissionError on /usr/local/lib/python3.12/site-packages/pycox/datasets/data.
RUN python -c "import pycox"

COPY . .
RUN pip install -e .

# Writable by any --user, since the entrypoint may download into it when unmounted.
RUN mkdir -p /ckpt && chmod 777 /ckpt

COPY --chmod=0755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# Hydra writes train.log into the process CWD, and /workspace is root-owned so a
# `--user` run cannot write there. Config resolution does not depend on CWD (Hydra
# resolves config_path relative to the module), so any writable directory works.
RUN mkdir -p /work && chmod 777 /work
WORKDIR /work

# Fail the build rather than ship an image whose console commands are missing.
# `huggingface_hub` arrives via timm and is what the entrypoint uses to fetch.
# The import list is the full survival stack on purpose: a dependency that only
# fails at import time should break the build, not the user's first run.
RUN medsurvival3d-train --help > /dev/null \
    && python -c "import medsurvival3d, huggingface_hub, torch, pycox, torchsurv, \
blosc2, nnunetv2, HD_BET, SimpleITK, sksurv, lifelines; print('torch', torch.__version__)"

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["bash"]
