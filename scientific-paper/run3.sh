#!/bin/bash
#SBATCH --job-name=02_generate_pdl_summaries_pilot
#SBATCH --partition=gpu_a100_il
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/02_generate_pdl_summaries_pilot_%j.out
#SBATCH --error=/home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs/02_generate_pdl_summaries_pilot_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=marmeep23@gmail.com

# Uses gpu_a100_il (not gpu_a100_short) since this job scrapes 400 sites then makes 400 sequential LLM calls, likely 30-60+ minutes total, longer than gpu_a100_short's 30 minute cap. This also runs as a real batch job rather than an interactive salloc/srun session, so it survives you disconnecting from the cluster.

# Setup
cd /home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper
source /home/ma/ma_ma/ma_mpandya/Thesis/thesis/bin/activate
mkdir -p /home/ma/ma_ma/ma_mpandya/Thesis/scientific-paper/logs

# Load Ollama + CUDA and start the server in the background, matching the validated
# setup in common-commands.md (port 11435, both modules loaded together)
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

# Confirm GPU usage the way common-commands.md recommends: ollama ps should show
# "100% GPU", not "100% CPU". Also kept in the log in case results look slow later.
ollama ps
grep "inference compute" logs/ollama_server_${SLURM_JOB_ID}.log

# Point the notebook at the same port Ollama is actually running on
export OLLAMA_BASE_URL=http://127.0.0.1:11435

# Convert notebook to script and run
# This notebook's metadata may be missing language_info.file_extension, in which
# case nbconvert falls back to writing .txt instead of .py -- rename if needed
jupyter nbconvert --to script 02_generate_pdl_summaries_pilot.ipynb
[ -f 02_generate_pdl_summaries_pilot.txt ] && mv 02_generate_pdl_summaries_pilot.txt 02_generate_pdl_summaries_pilot.py

python 02_generate_pdl_summaries_pilot.py

# Clean up the background Ollama server before the job exits
kill $OLLAMA_PID 2>/dev/null

echo "Job complete!"
