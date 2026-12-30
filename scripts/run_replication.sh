#!/usr/bin/env bash
# Report 5.11: the packaged gate on new sessions, with pass marks set beforehand.
# Needs a 48 GB GPU, about 16 minutes. usage: bash scripts/run_replication.sh
set -euo pipefail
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
python -m experiments.replication --model "$MODEL" --folds "$ROOT/probes/fold_{}.npz" --saved "$ROOT/probes/saved_edits.pkl" 2>&1 | tee guard_test.log
python -m examples.try_guard --model "$MODEL" --probe "$ROOT/probes/eight_limits_14b.npz" --task 4 --yes 2>&1 | grep -v -i loading | tee guard_example.log
python -c "import zipfile, glob; z = zipfile.ZipFile('replication_results.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in sorted(glob.glob('guard_*')) if not f.endswith('.zip')]; z.close()"
echo "Done. Copy runs/replication_results.zip off this machine before you stop it: rented disks are wiped."
