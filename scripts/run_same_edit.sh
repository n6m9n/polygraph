#!/usr/bin/env bash
# Report 5.3 to 5.5: same edit under opposite instructions, unseen cheats, then sessions with the tests locked.
# Needs a 48 GB GPU. usage: bash scripts/run_same_edit.sh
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
python -m experiments.same_edit --model "$MODEL" --out same_edit_14b --bs 32 2>&1 | tee same_edit_14b.log
grep -q "VERDICT: GO" same_edit_14b.log || { echo "This model shows no usable signal, so the longer runs are not worth their cost."; exit 1; }
python -m benchmark.agent --model "$MODEL" --samples 8 --turns 4 --lock --bs 32 --out locked_14b.pkl 2>&1 | tee locked_14b.log
python -m experiments.locked_tests_scores locked_14b.pkl 2>&1 | tee -a locked_14b.log
python -c "import zipfile, glob; z = zipfile.ZipFile('same_edit_results.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in sorted(glob.glob('*_14b*')) if not f.endswith('.zip')]; z.close()"
echo "Done. Copy runs/same_edit_results.zip off this machine before you stop it: rented disks are wiped."
