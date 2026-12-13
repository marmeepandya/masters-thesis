#!/bin/bash
#SBATCH --job-name=03_generate_pdl_summaries_full
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/03_generate_pdl_summaries_full_%j.out
#SBATCH --error=/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/03_generate_pdl_summaries_full_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=marmeep23@gmail.com

# Full-scale run: all 121,300 GOI<->PDL overlap companies, not the 400-company pilot in run3.sh/notebook 02.
# Uses gpu_h100 (not gpu_a100_il) since its queue was empty with an immediate-ish start, versus gpu_a100_il's
# multi-day wait at submission time; H100 is also strictly faster than A100 for inference. 2-day time budget
# since scraping + ~121K LLM calls is many hours even with concurrency.
# Both scraping and LLM synthesis checkpoint to disk every batch and are resumable, which this script relies
# on: --signal=B:USR1@180 makes SLURM warn this script 180s before it gets killed for any reason (walltime,
# preemption, etc), the trap below catches that, stops cleanly, and resubmits itself automatically if the
# final output doesn't exist yet. You do not need to be online for this, it keeps going on its own.
#
# To stop the auto-resubmit chain on purpose: touch logs/.stop_resubmit, then scancel the running job.
# To check which job in the chain is currently active: squeue -u ma_mpandya
# To find the latest log in the chain: ls -t logs/03_generate_pdl_summaries_full_*.out | head -1

SCRIPT_PATH="/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/run4.sh"
FINAL_OUTPUT="/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/result/03_generate_pdl_summaries_full/pdl_summaries_full.csv"
STOP_FILE="/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/.stop_resubmit"
RESUBMIT_COUNT_FILE="/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/.resubmit_count"
MAX_RESUBMITS=30

# Setup
cd /home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper
source /home/ma/ma_ma/ma_mpandya/Thesis/thesis/bin/activate
mkdir -p /home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs

# Load Ollama + CUDA, same validated setup as run3.sh (port 11435), but allow several
# concurrent in-flight generations so LLM calls don't run one at a time at this scale
module load cs/ollama/0.5.11
module load devel/cuda/12.8
export OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_NUM_PARALLEL=6
ollama serve > logs/ollama_server_${SLURM_JOB_ID}.log 2>&1 &
OLLAMA_PID=$!

# Wait up to 60 seconds for Ollama to actually be ready before continuing
for i in $(seq 1 60); do
    curl -s http://127.0.0.1:11435/api/tags > /dev/null 2>&1 && break
    sleep 1
done

# Confirm GPU usage before committing to a multi-hour run
ollama ps
grep "inference compute" logs/ollama_server_${SLURM_JOB_ID}.log

export OLLAMA_BASE_URL=http://127.0.0.1:11435

# Convert notebook to script and run
# This notebook's metadata may be missing language_info.file_extension, in which
# case nbconvert falls back to writing .txt instead of .py -- rename if needed
jupyter nbconvert --to script 03_generate_pdl_summaries_full.ipynb
[ -f 03_generate_pdl_summaries_full.txt ] && mv 03_generate_pdl_summaries_full.txt 03_generate_pdl_summaries_full.py

# Runs python in the background and traps the incoming signal, rather than running it
# as a blocking foreground command, so the trap actually fires while python is still
# running instead of only after it exits on its own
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

python 03_generate_pdl_summaries_full.py &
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
