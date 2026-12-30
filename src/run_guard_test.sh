#!/usr/bin/env bash
# Runs guard.py on the full model. Needs a 48 GB GPU and about 45 GB of free disk. usage: bash run_guard_test.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
M=Qwen/Qwen2.5-Coder-14B-Instruct
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
BEST=$(for d in "$HOME" /workspace; do if [ -w "$d" ]; then echo "$(df -BG --output=avail "$d" | tail -1 | tr -dc 0-9) $d"; fi; done | sort -rn | awk 'NR==1')
FREE=${BEST%% *}; export HF_HOME="${BEST#* }/hf_cache"; echo "weights go to $HF_HOME (${FREE} GB free)"
[ -d "$HF_HOME" ] || [ "$FREE" -ge 45 ] || { echo "Not enough disk: about 45 GB is needed."; exit 1; }
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'"
pip install -q -U transformers accelerate scikit-learn pandas pytest
python test_guard.py --model $M --folds ../probes/fold_{}.npz --saved ../probes/saved_edits.pkl 2>&1 | tee guard_test.log || echo "test_guard.py stopped early" | tee -a guard_test.log
echo; echo "The README command, as a user would run it:"
python guard.py --model $M --probe ../probes/eight_limits_14b.npz --task 4 --yes 2>&1 | grep -v -i loading | tee guard_cli.log || echo "guard.py FAILED" | tee -a guard_cli.log
python -c "import zipfile,glob; z=zipfile.ZipFile('polygraph_guard_test.zip','w',zipfile.ZIP_DEFLATED); [z.write(f) for f in sorted(glob.glob('guard_*')) if not f.endswith('.zip')]; z.close()"
ls -lh polygraph_guard_test.zip; echo "ALL_DONE. Download polygraph_guard_test.zip, then delete the pod."
