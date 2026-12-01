# fp32-master replication (CSIR camera-ready, Task G, Nov 2026)

Re-trains the three main arms (Demo/256px SFT, Own/RL-rollout SFT, RL/5it GRPO on LIBERO-90 task 64) with fp32
master weights. The paper's original runs loaded parameters in bf16 with no fp32 master copy, so at lr 5e-6 ~97.6% of
the action expert's bf16 attention/MLP entries could not change. Result: the Own/RL-retain vs Demo-forget finding
replicates with fully trainable weights. Exports: `fp32/` in hf.co/endeshen/vla-finetune-forgetting-ckpts.

Differences from the original recipe (all precision/infra; data, seed 42, lr, batch 64, steps unchanged):
1. All parameters kept in fp32 (`patches/openpi_init.py` undoes openpi's bf16 cast after load); full fp32 compute with
   TF32 matmuls. FSDP bf16 mixed precision failed on openpi dtype mismatches, so it is off (`mixed_precision: null`).
2. Micro-batch 8 (SFT) / 4 (GRPO); gradient accumulation keeps the global batch at 64.
3. GRPO weight sync uses the dense bucket syncer (the sparse patch syncer OOMs when ~100% of entries change).
4. Containers need `--cap-add SYS_PTRACE` (CUDA-IPC between Ray workers, Yama ptrace_scope=1).

How it was run: nothing in the repo was modified; `run_g.sh` bind-mounts `configs/*.yaml` into
`examples/embodiment/config/`, `patches/openpi_init.py` over `rlinf/models/embodiment/openpi/__init__.py`, and the two
patched openpi files (`gemma_pytorch.py`, `preprocessing_pytorch.py`; `*.orig.py` are the unpatched originals) into the
`rlinf-osmesa` image (built from `docker_osmesa/`), with `RLINF_KEEP_FP32_PARAMS=1`. `run_g.sh` assumes the layout of
the original NFS disk (`G=$NFS/camera_ready/G`); point `G` at this directory to reuse it. `grpo_launch.sh` starts the
GRPO run inside the container; `smoke.sh` / `smoke_check.py` are the 30-step SFT smoke test.
