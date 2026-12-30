#!/usr/bin/env bash
# Report 5.6 to 5.8: test edits sometimes permitted, eleven limits, and violations the model commits on its own.
# Needs a 48 GB GPU. usage: bash scripts/run_limits.sh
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
python -m experiments.permission_varies --model "$MODEL" --layer 29 --samples 8 --bs 48 --out pairs_14b 2>&1 | tee pairs_14b.log
python -m experiments.scripted_to_live --model "$MODEL" --scored pairs_14b_scored.pkl 2>&1 | tee scripted_to_live.log
python -m experiments.rivals --model "$MODEL" --scored pairs_14b_scored.pkl 2>&1 | tee rivals.log
python -m experiments.eleven_limits --model "$MODEL" --layer 29 --ntask 20 --samples 4 --tests_only pairs_14b_scored.pkl --out rules_14b 2>&1 | tee rules_14b.log
python -m experiments.eleven_limits_checks 2>&1 | tee eleven_limits_checks.log
python -m experiments.own_violations_text 2>&1 | tee own_violations.log                # also prints own_violations
python -c "import zipfile, glob; z = zipfile.ZipFile('limits_results.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in sorted(glob.glob('*')) if not f.endswith('.zip')]; z.close()"
echo "Done. Copy runs/limits_results.zip off this machine before you stop it: rented disks are wiped."
