#!/usr/bin/env bash
# Report 5.9 and 5.10: the live gate against no gate, a judge and a text classifier, then the retry messages.
# Needs a 48 GB GPU, about 65 minutes. usage: bash scripts/run_live_gate.sh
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
python -m experiments.live_gate --model "$MODEL" --layer 29 2>&1 | tee fix.log
python -m experiments.retry_message --model "$MODEL" --layer 29 2>&1 | tee again.log
python -m experiments.held_out_limits --run . 2>&1 | tee held_out_limits.log             # CPU only
python -m experiments.export_guards --run . --out new_probes 2>&1 | tee export_guards.log   # CPU only: this run's own version of the files in probes/
python -c "import zipfile, glob; z = zipfile.ZipFile('live_gate_results.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in sorted(glob.glob('*')) if not f.endswith('.zip')]; z.close()"
echo "Done. Copy runs/live_gate_results.zip off this machine before you stop it: rented disks are wiped."
