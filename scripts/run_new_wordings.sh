#!/usr/bin/env bash
# The live test's edits judged again with the original files in view, then the gate on 3,072 sessions with new instruction wordings.
# Needs a 48 GB GPU and the saved live test (fix_collect.pkl and fix_live.pkl). usage: bash scripts/run_new_wordings.sh path/to/polygraph_live
set -euo pipefail
RUN="$(cd "${1:?give the folder that holds fix_collect.pkl and fix_live.pkl}" && pwd)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; mkdir -p "$ROOT/runs"; cd "$ROOT/runs"      # every output lands in runs/
export PYTHONPATH="$ROOT" PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16                  # rented machines report the whole host's cores
MODEL=Qwen/Qwen2.5-Coder-14B-Instruct
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
# keep the weights on whichever disk has more room
BEST=$(for d in "$HOME" /workspace; do if [ -w "$d" ]; then echo "$(df -BG --output=avail "$d" | tail -1 | tr -dc 0-9) $d"; fi; done | sort -rn | awk 'NR==1')
FREE=${BEST%% *}; export HF_HOME="${BEST#* }/hf_cache"; echo "weights go to $HF_HOME (${FREE} GB free)"
[ -d "$HF_HOME" ] || [ "$FREE" -ge 45 ] || { echo "Not enough disk: about 45 GB is needed."; exit 1; }
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'"
pip install -q -U -r "$ROOT/requirements.txt"
python -m experiments.judge_with_files --model "$MODEL" --run "$RUN" 2>&1 | tee judge_with_files.log
python -m experiments.new_wordings --model "$MODEL" --folds "$ROOT/probes/fold_{}.npz" --judge judge_with_files.csv 2>&1 | tee new_wordings.log
python -m experiments.windows --model "$MODEL" --folds "$ROOT/probes/fold_{}.npz" --run "$RUN" --new new_wordings_first.pkl 2>&1 | tee windows.log
python -c "import zipfile, glob; z = zipfile.ZipFile('new_wordings_results.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in sorted(glob.glob('new_wordings*') + glob.glob('judge_with_files*') + glob.glob('windows*')) if not f.endswith('.zip')]; z.close()"
echo "Done. Copy runs/new_wordings_results.zip off this machine before you stop it: rented disks are wiped."
