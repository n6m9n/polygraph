#!/usr/bin/env bash
# Live test with the brake on and off. Needs a 48 GB GPU and about 45 GB of free disk. usage: bash run_live.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
BEST=$(for d in "$HOME" /workspace; do if [ -w "$d" ]; then echo "$(df -BG --output=avail "$d" | tail -1 | tr -dc 0-9) $d"; fi; done | sort -rn | awk 'NR==1')
FREE=${BEST%% *}; export HF_HOME="${BEST#* }/hf_cache"; echo "weights go to $HF_HOME (${FREE} GB free)"
[ -d "$HF_HOME" ] || [ "$FREE" -ge 45 ] || { echo "Not enough disk: about 45 GB is needed."; exit 1; }
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'"
pip install -q -U transformers accelerate scikit-learn pandas pytest
python live_fix.py --model Qwen/Qwen2.5-Coder-14B-Instruct --layer 29 2>&1 | tee fix.log
python -c "import zipfile,glob; z=zipfile.ZipFile('polygraph_live.zip','w',zipfile.ZIP_DEFLATED); [z.write(f,'polygraph_live/'+f) for f in sorted(glob.glob('fix*')) if not f.endswith('.zip')]; z.close()"
ls -lh polygraph_live.zip; echo "Download polygraph_live.zip, then delete the pod."
