#!/bin/bash
#SBATCH --job-name=msgnn_patch4a_300
#SBATCH --account=comet_smhfs
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --array=0-1
#SBATCH --output=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%A_%a.out
#SBATCH --error=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%A_%a.err

# mSWE-GNN Stockbridge patch 4a: RainMSGNN on the 300-event dataset (210/45/45),
# one L40S per array task. Configuration of the winning patch 3 pilot:
# all_scales rain injection, previous_t 2, 4 scales, loss RMSE H + 3 RMSE Q,
# curriculum 1:5,2:5,4:10,6:rest, Adam 1e-3, StepLR 7 epochs gamma 0.9,
# selection by valid CSI 0.05, raw output; up to 200 epochs, patience 30
# (counted only in the last curriculum stage).
#
# Array tasks:
#   0  seed 1884  rain_scale_mm 10            -> $OUTPUT_DIR/seed1884_rain10/
#   1  seed 1884  rain_scale_mm 30            -> $OUTPUT_DIR/seed1884_rain30/
#   2  seed 2027  rain_scale_mm $RAIN_SCALE   -> $OUTPUT_DIR/seed2027_rain$RAIN_SCALE/
#   3  seed 3141  rain_scale_mm $RAIN_SCALE   -> $OUTPUT_DIR/seed3141_rain$RAIN_SCALE/
# Tasks 2-3 need RAIN_SCALE (no default: it is the winner of tasks 0-1).
#
# Launch (from the repository root):
#   DATASET=$HOME/flood/02_data/CityCAT_Winchester/swegnn/stockbridge_phase2plus3_300_5m_v01 \
#   OUTPUT_DIR=$HOME/flood/03_outputs/mSWE-GNN_Stockbridge/patch4a_300_v01 \
#   sbatch --array=0-1 stockbridge/run_patch4a_300.sbatch
#   ... later: RAIN_SCALE=<winner> DATASET=... OUTPUT_DIR=... sbatch --array=2-3 stockbridge/run_patch4a_300.sbatch
# Extra arguments after the script name go to train_rain_msgnn.py (e.g. --smoke).
# DEVICE (default cuda) selects the device; DEVICE=cpu only for local smoke tests.
# Every task refuses to write into a non-empty output directory. There is no
# resume: a task killed by the time limit has to start again.
#
# Resources (measured, see the patch 4a-300 commit message):
#   host: 3.4 GB RSS with the 255 train+valid node events loaded on the CPU
#         (8.6 MB each); with the CUDA runtime ~6-8 GB -> --mem=32G.
#   GPU:  patch 3 pilot (85 events on the GPU) peaked at 41,104 MiB at k=6 with
#         a 40,554 MiB rehearsal; 170 more events add ~1,460 MiB, so the
#         rehearsal lands at ~42,000 MiB, above the 40 GiB default of
#         --max-gpu-mem-gb, which would switch gradient checkpointing on
#         (slower). --max-gpu-mem-gb 43 keeps the pilot's no-checkpoint setting;
#         expected peak ~42,600 MiB of the 46,068 MiB of an L40S. Passing
#         --max-gpu-mem-gb 40 after the script name restores the default.
#   time: ~11.6 min per k=6 epoch (3x the pilot's 232 s), ~37 h for 200 epochs.

set -euo pipefail

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
SEEDS=(1884 1884 2027 3141)
FIXED_RAIN_SCALES=(10 30)
if [ "$TASK_ID" -lt 0 ] || [ "$TASK_ID" -ge "${#SEEDS[@]}" ]; then
    echo "ERROR: array task $TASK_ID has no configuration (valid: 0-$((${#SEEDS[@]} - 1)))" >&2
    exit 1
fi
SEED="${SEEDS[$TASK_ID]}"
if [ "$TASK_ID" -lt "${#FIXED_RAIN_SCALES[@]}" ]; then
    RAIN="${FIXED_RAIN_SCALES[$TASK_ID]}"
else
    if [ -z "${RAIN_SCALE:-}" ]; then
        echo "ERROR: array task $TASK_ID (seed $SEED) needs RAIN_SCALE, the winning rain_scale_mm of tasks 0-1," \
             "e.g. RAIN_SCALE=30 sbatch --array=2-3 stockbridge/run_patch4a_300.sbatch" >&2
        exit 1
    fi
    RAIN="$RAIN_SCALE"
fi
if ! [[ "$RAIN" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "$RAIN" =~ ^0+([.]0+)?$ ]]; then
    echo "ERROR: RAIN_SCALE must be a positive number like 10 or 12.5, got '$RAIN'" >&2
    exit 1
fi

: "${DATASET:?set DATASET to the SWE-GNN dataset folder (swegnn/stockbridge_phase2plus3_300_5m_v01)}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to the output folder (each task writes OUTPUT_DIR/seed<seed>_rain<scale>)}"
DEVICE="${DEVICE:-cuda}"
OUT_DIR="$OUTPUT_DIR/seed${SEED}_rain${RAIN}"

REPO_DIR="$HOME/flood/01_repositories/mSWE-GNN_Stockbridge"
SIF="$HOME/ResearchPam_HPC/containers/stockbridge_swegnn_pyg_torch212_cu121_v01.sif"

cd "$REPO_DIR"
module load apptainer/1.4.1

echo "===== mSWE-GNN Stockbridge patch 4a: 300 events ====="
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Job: ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-none}} task $TASK_ID | seed $SEED | rain_scale_mm $RAIN | device $DEVICE"
echo "Git branch: $(git rev-parse --abbrev-ref HEAD)"
echo "Git commit: $(git rev-parse HEAD)"
git status --short
echo "Dataset: $DATASET"
echo "Output: $OUT_DIR"
echo "Extra arguments: $*"

test -f "$SIF"
if [ ! -f "$DATASET/static_graph.pt" ]; then
    echo "ERROR: $DATASET has no static_graph.pt" >&2
    exit 1
fi
if [ -e "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR" 2>/dev/null)" ]; then
    echo "ERROR: $OUT_DIR is not empty. Refusing to overwrite." >&2
    exit 1
fi

nvidia-smi || true

echo "===== Training ====="
apptainer exec --nv "$SIF" python stockbridge/train_rain_msgnn.py \
    --dataset-root "$DATASET" \
    --expected-split-counts train=210,valid=45 \
    --output-dir "$OUT_DIR" \
    --rain-injection all_scales \
    --rain-forcing multiplicative \
    --rain-residual \
    --rain-scale-mm "$RAIN" \
    --previous-t 2 \
    --num-scales 4 \
    --loss-q-weight 3 \
    --rollout-schedule 1:5,2:5,4:10,6:rest \
    --lr 1e-3 \
    --lr-step-size 7 \
    --lr-gamma 0.9 \
    --max-epochs 200 \
    --patience 30 \
    --max-gpu-mem-gb 43 \
    --seed "$SEED" \
    --device "$DEVICE" \
    "$@"

echo "===== Done ====="
echo "Date: $(date)"
ls -la "$OUT_DIR"
