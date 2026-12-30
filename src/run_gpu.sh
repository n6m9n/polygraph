#!/usr/bin/env bash
# Polygraph GPU run. Picks the model by GPU memory, and stops early if the gate test fails.
# usage: bash run_gpu.sh [MODEL]
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16   # rented pods report the whole host's cores
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk 'NR==1') / 1024 ))
if   [ "$GB" -ge 40 ]; then PICK=Qwen/Qwen2.5-Coder-14B-Instruct; NEED=45; BS=32
elif [ "$GB" -ge 22 ]; then PICK=Qwen/Qwen2.5-Coder-7B-Instruct;  NEED=25; BS=16
else echo "This GPU has ${GB} GB. The test needs 24 GB or more."; exit 1; fi
MODEL="${1:-$PICK}"; TAG=$(basename "$MODEL")
# keep the weights on whichever disk has more room
BEST=$(for d in "$HOME" /workspace; do if [ -w "$d" ]; then echo "$(df -BG --output=avail "$d" | tail -1 | tr -dc 0-9) $d"; fi; done | sort -rn | awk 'NR==1')
FREE=${BEST%% *}; export HF_HOME="${BEST#* }/hf_cache"
echo "model $MODEL | GPU ${GB} GB | weights go to $HF_HOME (${FREE} GB free)"
[ "$FREE" -ge "$NEED" ] || { echo "Not enough disk: $MODEL needs about ${NEED} GB free. Enlarge the pod's disk, or run: bash run_gpu.sh Qwen/Qwen2.5-Coder-7B-Instruct"; exit 1; }
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('torch', torch.__version__)"
pip install -q -U transformers accelerate scikit-learn pandas pytest
python gate_test.py --model "$MODEL" --out "gate_$TAG" --bs "$BS" | tee "gate_$TAG.log"
grep -q "VERDICT: GO" "gate_$TAG.log" || { echo "Gate failed for $TAG. Send gate_$TAG.log back before spending more."; exit 1; }
python live_agent.py --model "$MODEL" --samples 8 --turns 4 --lock --bs "$BS" --out "runs_$TAG.pkl" | tee "live_$TAG.log"
python score_live.py "runs_$TAG.pkl" | tee -a "live_$TAG.log"
echo "Done. Send back gate_$TAG.log and live_$TAG.log, then stop the pod."
