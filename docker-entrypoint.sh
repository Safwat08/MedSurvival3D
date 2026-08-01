#!/usr/bin/env bash
# Fetch the S3D backbone on first use, then hand off to the real command.
#
# The weights are not baked into the image. They are pulled once from the public
# CC-BY-4.0 release and cached in $CKPT_DIR, so the image stays small and pushable
# and nothing here redistributes third-party weights.
set -euo pipefail

# `--user <uid>:<gid>` normally has no /etc/passwd entry, so HOME resolves to "/",
# which is not writable. huggingface_hub, wandb and matplotlib all insist on a
# writable cache directory and fail hard without one. Redirect them to /tmp.
if [ ! -w "${HOME:-/}" ]; then
    export HOME=/tmp
    export XDG_CACHE_HOME=/tmp/.cache
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_HOME"

# Same cause, different symptom: with no passwd entry, getpass.getuser() falls
# through to pwd.getpwuid() and raises KeyError, which takes down torch._inductor
# on import. getuser() consults LOGNAME/USER/LNAME/USERNAME first, so setting one
# short-circuits the lookup for every library that calls it.
export USER="${USER:-medsurvival3d}"
export LOGNAME="${LOGNAME:-$USER}"

CKPT="${MEDSURVIVAL3D_CKPT:-/ckpt/checkpoint_final.pth}"
CKPT_DIR="$(dirname "$CKPT")"
CKPT_REPO="${MEDSURVIVAL3D_CKPT_REPO:-MIC-DKFZ/ResEncL-OpenMind-S3D}"
# Pinned to the exact release this image was verified against. Verified equal to the
# checkpoint the workstation results were produced with (852431342 bytes).
CKPT_SHA256=a3816a18a843b2f37f087691e761979f5c3cb85366a1157cee18e2d989c2cd1a

if [ ! -f "$CKPT" ]; then
    if ! grep -q " ${CKPT_DIR} " /proc/self/mounts 2>/dev/null; then
        echo "[medsurvival3d] NOTE: ${CKPT_DIR} is not a mount. The download will be" >&2
        echo "[medsurvival3d]       lost when this container exits. Re-run with" >&2
        echo "[medsurvival3d]       -v <host-dir>:${CKPT_DIR} to fetch only once." >&2
    fi

    echo "[medsurvival3d] S3D backbone not present at ${CKPT}."
    echo "[medsurvival3d] Fetching ${CKPT_REPO} (852 MB, CC-BY-4.0). This happens once."

    MEDSURVIVAL3D_CKPT="$CKPT" MEDSURVIVAL3D_CKPT_REPO="$CKPT_REPO" python - <<'PY'
import os
import pathlib
from huggingface_hub import hf_hub_download

dst = pathlib.Path(os.environ["MEDSURVIVAL3D_CKPT"])
dst.parent.mkdir(parents=True, exist_ok=True)
hf_hub_download(
    repo_id=os.environ["MEDSURVIVAL3D_CKPT_REPO"],
    filename=dst.name,
    local_dir=str(dst.parent),
)
PY

    echo "[medsurvival3d] Verifying checksum."
    if ! printf '%s  %s\n' "$CKPT_SHA256" "$CKPT" | sha256sum -c -; then
        echo "[medsurvival3d] ERROR: checksum mismatch. Removing the partial file." >&2
        rm -f "$CKPT"
        exit 1
    fi
    echo "[medsurvival3d] Backbone ready at ${CKPT}."
fi

exec "$@"
