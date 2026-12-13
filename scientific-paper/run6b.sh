#!/bin/bash
#SBATCH --job-name=06b_pdl_cross_judge_check
#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/06b_pdl_cross_judge_check_%j.out
#SBATCH --error=/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/06b_pdl_cross_judge_check_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=marmeep23@gmail.com

# Judges the same 118-candidate, 3-query pilot notebook 06 already judged with qwen2.5:14b, but with
# llama3.1:8b instead, a different model family, to directly test whether the same model generating the
# PDL summaries and judging their relevance (notebook 06) is inflating labels via self-preference bias.
# Same scale and partition as the notebook 06 pilot runs, so the same ~20-minute budget applies here.

# Setup
cd /home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper
source /home/ma/ma_ma/ma_mpandya/Thesis/thesis/bin/activate
mkdir -p /home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs

# Load Ollama + CUDA and start the server in the background, matching the validated setup in run3.sh/run4.sh/run6.sh (port 11435, both modules loaded together)
module load cs/ollama/0.5.11
module load devel/cuda/12.8
export OLLAMA_HOST=127.0.0.1:11435
ollama serve > logs/ollama_server_${SLURM_JOB_ID}.log 2>&1 &
OLLAMA_PID=$!

# Wait up to 60 seconds for Ollama to actually be ready before continuing
for i in $(seq 1 60); do
    curl -s http://127.0.0.1:11435/api/tags > /dev/null 2>&1 && break
    sleep 1
done

# Confirm GPU usage before committing to the judging run: ollama ps should show "100% GPU", not "100% CPU"
ollama ps
grep "inference compute" logs/ollama_server_${SLURM_JOB_ID}.log

# Point the notebook at the same port Ollama is actually running on
export OLLAMA_BASE_URL=http://127.0.0.1:11435

# llama3.1:8b is already cached under ~/.ollama/models (confirmed before writing this script), so this is a cache check, not a real download
ollama pull llama3.1:8b

# Convert notebook to script and run
# This notebook's metadata may be missing language_info.file_extension, in which case nbconvert falls back to writing .txt instead of .py -- rename if needed
jupyter nbconvert --to script 06b_pdl_cross_judge_check.ipynb
[ -f 06b_pdl_cross_judge_check.txt ] && mv 06b_pdl_cross_judge_check.txt 06b_pdl_cross_judge_check.py

python 06b_pdl_cross_judge_check.py

# Clean up the background Ollama server before the job exits
kill $OLLAMA_PID 2>/dev/null

echo "Job complete!"

# Emails the actual cross-judge kappa and disagreement examples, not just "job done", same pattern as run6.sh.
# This is the result that actually answers whether the same-model self-preference concern is real, so it is
# worth having in your inbox even if you can't log back in right away.
LLAMA_PATH="result/06b_pdl_cross_judge_check/llama_labels.json"
if [ -f "$LLAMA_PATH" ]; then
    {
        echo "06b_pdl_cross_judge_check job $SLURM_JOB_ID finished on $(hostname)."
        echo ""
        python3 -c "
import json
llama = json.load(open('$LLAMA_PATH'))
qwen_cache = json.load(open('result/06_pdl_judging/judge_cache.json'))
rows = []
for r in llama:
    key = f'{r[\"query_id\"]}::{r[\"domain\"]}'
    qwen_entry = qwen_cache.get(key, {})
    if qwen_entry.get('label') is not None:
        rows.append((r['name'], qwen_entry['label'], r['llama_label']))
from sklearn.metrics import cohen_kappa_score
qwen_labels = [r[1] for r in rows]
llama_labels = [r[2] for r in rows]
kappa = cohen_kappa_score(qwen_labels, llama_labels)
print(f'{len(rows)} candidates compared.')
print(f'3-class cross-judge kappa (qwen2.5:14b vs llama3.1:8b): {kappa:.3f}')
disagreements = [r for r in rows if r[1] != r[2]]
print(f'{len(disagreements)}/{len(rows)} disagreements')
print()
print('Sample disagreements (name, qwen_label, llama_label):')
for r in disagreements[:8]:
    print(f'  {r}')
"
    } | mail -s "06b_pdl_cross_judge_check ($SLURM_JOB_ID) results" marmeep23@gmail.com
fi
