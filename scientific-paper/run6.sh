#!/bin/bash
#SBATCH --job-name=06_pdl_judging
#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/06_pdl_judging_%j.out
#SBATCH --error=/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/06_pdl_judging_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=marmeep23@gmail.com

# Judges all candidates pooled by notebook 05 with the local qwen2.5:14b Ollama judge. Pool depth was raised
# from 20 to 1,000 per retriever (matching the thesis's own original, cost-abandoned pooling ambition, see
# notebook 05's comments), which raised the candidate count from 907 to roughly 42K. At the measured rate from
# the 907-candidate run (6.5 minutes), that is an estimated 5-5.5 hours of actual judging.
#
# Runs on gpu_h100_short (MaxTime=00:30:00, confirmed via `scontrol show partition`) instead of the full
# gpu_h100 queue, because at submission time gpu_h100_short had an idle node sitting ready while gpu_h100 had
# none and an unknown wait, and grabbing a guaranteed immediate start was judged better than gambling on the
# empty gpu_h100 queue. This means the ~5.5-hour job happens across many 30-minute chunks instead of one
# allocation, which is exactly what the auto-resubmit machinery below (same pattern run4.sh used for Phase 3's
# 18h49m generation job) automates: SLURM warns this script 180s before the 30-minute limit kills it, a trap
# on that signal (and SIGTERM, covering a manual scancel) stops the run cleanly and resubmits itself if the
# final output does not yet exist. At roughly 3,000-3,500 candidates judged per 30-minute chunk (27 effective
# minutes after the 180s signal buffer, plus ~1 minute of startup overhead each time), finishing ~41,500
# remaining candidates needs on the order of 12-15 resubmissions, so the cap below has real margin above that,
# not tuned to the bare minimum. A stop-file escape hatch (logs/.stop_resubmit_06) exists to deliberately halt
# the chain if needed. Judging itself is resumable (notebook 06 checkpoints judge_cache.json every 50
# candidates), so each new 30-minute chunk picks up close to where the last one left off, not from zero.

SCRIPT_PATH="/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/run6.sh"
FINAL_OUTPUT="/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/result/06_pdl_judging/silver_labels.json"
STOP_FILE="/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/.stop_resubmit_06"
RESUBMIT_COUNT_FILE="/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/.resubmit_count_06"
MAX_RESUBMITS=25

# Setup
cd /home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper
source /home/ma/ma_ma/ma_mpandya/Thesis/thesis/bin/activate
mkdir -p /home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs

# Load Ollama + CUDA and start the server in the background, matching the validated setup in run3.sh/run4.sh (port 11435, both modules loaded together)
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

# Pull qwen2.5:14b ahead of the notebook run, in case this node hasn't served it before, a cold pull mid-notebook would eat into the budget
ollama pull qwen2.5:14b

# Convert notebook to script
# This notebook's metadata may be missing language_info.file_extension, in which case nbconvert falls back to writing .txt instead of .py -- rename if needed
jupyter nbconvert --to script 06_pdl_judging.ipynb
[ -f 06_pdl_judging.txt ] && mv 06_pdl_judging.txt 06_pdl_judging.py

# Runs python in the background and traps the incoming signal, rather than running it as a blocking foreground
# command, so the trap actually fires while python is still running instead of only after it exits on its own
cleanup_and_maybe_resubmit() {
    echo "Caught interrupt/time-limit signal, stopping this run..."
    kill "$PYPID" 2>/dev/null
    wait "$PYPID" 2>/dev/null
    kill "$OLLAMA_PID" 2>/dev/null
    if [ -f "$FINAL_OUTPUT" ]; then
        echo "Final output already exists, run is complete, not resubmitting."
        rm -f "$RESUBMIT_COUNT_FILE"
    elif [ -f "$STOP_FILE" ]; then
        echo "Stop file found at $STOP_FILE, not resubmitting. Remove it to allow auto-resubmit again."
    else
        COUNT=$(cat "$RESUBMIT_COUNT_FILE" 2>/dev/null || echo 0)
        if [ "$COUNT" -ge "$MAX_RESUBMITS" ]; then
            echo "Hit MAX_RESUBMITS=$MAX_RESUBMITS, not resubmitting again. Check the logs, something is probably stuck."
        else
            echo $((COUNT + 1)) > "$RESUBMIT_COUNT_FILE"
            echo "Resubmitting ($((COUNT + 1))/$MAX_RESUBMITS)..."
            sbatch "$SCRIPT_PATH"
        fi
    fi
    exit 0
}
trap cleanup_and_maybe_resubmit USR1 TERM

python 06_pdl_judging.py &
PYPID=$!
wait "$PYPID"
PYEXIT=$?

# Reached only if python finished on its own, without being interrupted by a signal
kill "$OLLAMA_PID" 2>/dev/null

if [ "$PYEXIT" -ne 0 ]; then
    echo "Python script exited with error code $PYEXIT, not auto-resubmitting, check the .err log."
    exit $PYEXIT
fi

if [ -f "$FINAL_OUTPUT" ]; then
    echo "Job complete! Final output exists at $FINAL_OUTPUT"
    rm -f "$RESUBMIT_COUNT_FILE"
else
    echo "Python finished but the final output is missing, not auto-resubmitting, check the logs."
fi

# Emails the actual result, not just "job done": the #SBATCH --mail-user above only sends SLURM's own generic
# job-accounting notice (exit code, resource usage), nothing about what the job produced. This best-effort
# block reads silver_labels.json for the label distribution and a few sample judge reasons, so you don't have
# to log back in just to see whether it worked. `mail` exists on this cluster, but outbound delivery from a
# compute node isn't guaranteed the way SLURM's own built-in notification is, so treat this as unverified
# until it's actually landed in your inbox once.
SILVER_PATH="result/06_pdl_judging/silver_labels.json"
if [ -f "$SILVER_PATH" ]; then
    {
        echo "06_pdl_judging job $SLURM_JOB_ID finished on $(hostname)."
        echo ""
        python3 -c "
import json
d = json.load(open('$SILVER_PATH'))
print(f'{len(d)} candidates got a usable silver label.')
from collections import Counter
counts = Counter(row['silver_label'] for row in d)
for label in sorted(counts):
    print(f'  label {label}: {counts[label]}')
print()
print('Sample judged candidates:')
for row in d[:5]:
    print(f\"  [{row[\\\"silver_label\\\"]}] {row[\\\"name\\\"]!r} -- query: {row[\\\"query\\\"]!r}\")
    print(f\"      reason: {row[\\\"reason\\\"]}\")
"
    } | mail -s "06_pdl_judging ($SLURM_JOB_ID) results" marmeep23@gmail.com
fi
