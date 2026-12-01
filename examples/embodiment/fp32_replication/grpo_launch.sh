#!/bin/bash
# G: launch the fp32-master GRPO run (RL/5it on task 64) inside the container. Mirrors examples/embodiment/run_embodiment.sh
# (env vars + the python command) but keeps runner.logger.log_path on instance-local /lckpts/G/runs instead of /workspace/RLinf/logs,
# so no checkpoints are written to NFS. Usage (inside container): bash /cr/G/grpo_launch.sh [extra hydra overrides]
set -euo pipefail
export EMBODIED_PATH=/workspace/RLinf/examples/embodiment REPO_PATH=/workspace/RLinf
export MUJOCO_GL=${MUJOCO_GL:-osmesa} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa}
export PYTHONPATH=${REPO_PATH}:${PYTHONPATH:-} ROBOT_PLATFORM=LIBERO LIBERO_TYPE=standard
mkdir -p /lckpts/G/runs
CMD="python ${EMBODIED_PATH}/train_embodied_agent.py --config-path ${EMBODIED_PATH}/config/ --config-name g_grpo_fp32 runner.logger.log_path=/lckpts/G/runs $*"
echo "$CMD"; exec $CMD
