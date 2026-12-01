#!/bin/bash
# Task G container runner (both boxes): run_cr.sh plus (a) the G configs bind-mounted into the container's config dir,
# (b) G/patches/openpi_init.py bind-mounted over rlinf/models/embodiment/openpi/__init__.py, (c) RLINF_KEEP_FP32_PARAMS=1.
# Nothing on $NFS/rlinf is modified. Usage: run_g.sh <name> <bash command...>   (set G_FP32=0 to run with the stock loader, e.g. evals)
NFS=/lambda/nfs/continual-learning; G=$NFS/camera_ready/G; NAME=$1; shift
CFGM=""; for f in $G/configs/*.yaml; do CFGM="$CFGM -v $f:/workspace/RLinf/examples/embodiment/config/$(basename $f):ro"; done
sudo -n docker run --rm --gpus all --shm-size 20g --network host --cap-add SYS_PTRACE --name "$NAME" \
  -v $NFS/rlinf:/workspace/RLinf -v /home/ubuntu/ckpts:/lckpts -v /home/ubuntu/data:/ldata -v $NFS/rollouts:/rollouts \
  -v $NFS/camera_ready:/results -v $NFS/camera_ready:/cr -v $NFS/rollouts/act3_rl:/act3_rl:ro \
  -v $G/patches/openpi_init.py:/workspace/RLinf/rlinf/models/embodiment/openpi/__init__.py:ro \
  -v $G/patches/preprocessing_pytorch.py:/opt/venv/openpi/lib/python3.11/site-packages/openpi/models_pytorch/preprocessing_pytorch.py:ro \
  -v $G/patches/gemma_pytorch.py:/opt/venv/openpi/lib/python3.11/site-packages/openpi/models_pytorch/gemma_pytorch.py:ro $CFGM \
  -w /workspace/RLinf -e PYTHONPATH=/workspace/RLinf -e RLINF_KEEP_FP32_PARAMS=${G_FP32:-1} -e OPENPI_KEEP_FP32=${OPENPI_KEEP_FP32:-0} -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa -e TOKENIZERS_PARALLELISM=false -e USE_TF=0 -e USE_TORCH=1 -e TF_CPP_MIN_LOG_LEVEL=3 \
  rlinf-osmesa bash -lc "source switch_env openpi >/dev/null 2>&1; $*"
