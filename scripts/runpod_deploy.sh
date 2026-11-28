#!/usr/bin/env bash
# Deploy and tear down the RunPod training pod for o11y-alert-tuner.
#
# Keep your key in YOUR OWN shell (never paste it anywhere else):
#   export RUNPOD_API_KEY=rp_xxxx...
#
# Usage:
#   bash scripts/runpod_deploy.sh up            # create the pod (Community Cloud, RTX 4090)
#   bash scripts/runpod_deploy.sh status        # list your pods
#   bash scripts/runpod_deploy.sh down <POD_ID> # delete the pod (stops billing)
#
# After `up`, do the transfer + training in the RunPod WEB TERMINAL as documented
# in README.md ("On RunPod" section): upload the tarball, `bash scripts/runpod_train.sh`,
# download `training/output/`. Then run `down <POD_ID>`.
set -euo pipefail

IMAGE="${RUNPOD_IMAGE:-runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04}"
GPU_ID="${RUNPOD_GPU:-NVIDIA GeForce RTX 4090}"
CLOUD_TYPE="${RUNPOD_CLOUD:-COMMUNITY}"
DISK_GB="${RUNPOD_DISK:-50}"
NAME="${RUNPOD_POD_NAME:-o11y-alert-tuner-train}"

command -v runpodctl >/dev/null 2>&1 || {
    echo "runpodctl not found. Install it with:" >&2
    echo "  curl -fsSL https://cli.runpod.net | sudo bash" >&2
    echo "  (or: brew install runpod/runpodctl/runpodctl)" >&2
    exit 1
}

require_key() {
    if [ -z "${RUNPOD_API_KEY:-}" ]; then
        echo "RUNPOD_API_KEY is not set. Export it in your shell and re-run:" >&2
        echo "  export RUNPOD_API_KEY=rp_xxxx..." >&2
        exit 1
    fi
    # Fail fast on a bad key before trying to create anything.
    runpodctl pod list >/dev/null 2>&1 || {
        echo "Could not reach the RunPod API with RUNPOD_API_KEY. Check the key." >&2
        exit 1
    }
}

case "${1:-}" in
    up)
        require_key
        echo "Creating pod: GPU=${GPU_ID} cloud=${CLOUD_TYPE} disk=${DISK_GB}GB name=${NAME}"
        echo "(If the CLI rejects a flag on your version, run: runpodctl pod create --help)"
        runpodctl pod create \
            --image "$IMAGE" \
            --gpu-id "$GPU_ID" \
            --cloud-type "$CLOUD_TYPE" \
            --container-disk-size "$DISK_GB" \
            --name "$NAME"
        echo
        echo "Pod is provisioning. Once it shows RUNNING, open it in the RunPod console"
        echo "and use the WEB TERMINAL to upload and run the training (see README)."
        ;;
    down)
        POD_ID="${2:-}"
        if [ -z "$POD_ID" ]; then
            echo "usage: $0 down <POD_ID>" >&2
            exit 1
        fi
        require_key
        runpodctl pod delete "$POD_ID"
        ;;
    status)
        require_key
        runpodctl pod list
        ;;
    *)
        echo "usage: $0 {up|down <POD_ID>|status}" >&2
        exit 1
        ;;
esac
