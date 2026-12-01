#!/bin/bash
# G step 3: 30-step fp32-master SFT smoke test on the Demo config (run on box B). Exports to /home/ubuntu/ckpts/G/smoke_C256_fp32/step{8,16,24,30}.
G=/lambda/nfs/continual-learning/camera_ready/G; mkdir -p /home/ubuntu/ckpts/G/runs $G/logs
SMOKE_STEPS=30 $G/run_g.sh g_smoke "SMOKE_STEPS=30 CONFIG_NAME=g_sft_C256_fp32 LOG_DIR=/lckpts/G/runs/smoke_C256_fp32 EXPORT_BASE=/lckpts/step20 bash examples/embodiment/run_task2_sft.sh /ldata/C256 /lckpts/G/smoke_C256_fp32" > $G/logs/smoke_C256_fp32.log 2>&1
echo "rc=$?" >> $G/logs/smoke_C256_fp32.log
/lambda/nfs/continual-learning/analysis-venv/bin/python $G/smoke_check.py /home/ubuntu/ckpts/G/smoke_C256_fp32/step8 /home/ubuntu/ckpts/G/smoke_C256_fp32/step30 2>&1 | tee -a $G/logs/smoke_C256_fp32.log
