#!/bin/bash
#SBATCH --job-name=msgnn_export_pred
#SBATCH --account=comet_smhfs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.out
#SBATCH --error=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.err

# Export RainMSGNN rollout predictions to the common evaluation format
# (stockbridge/export_predictions.py): float32 (24, 305, 326) H per event in
# $OUT_DIR/predictions/RainMSGNN_<run>/, plus meta.json and export_report.json
# with checks (a) export vs best_metrics.json, (b) inactive cells = 0,
# (c) T1..T24 aligned with the PT obs. The job fails if a check fails.
#
# DEVICE selects the device and the resources (default cuda):
#   cuda  gpu-s_free,   --gres=gpu:1, 4 CPU, 16G, 30 min, tolerance 1e-5
#   cpu   default_free, no GPU,       4 CPU, 48G, 1 h,    tolerance 1e-4
# best_metrics.json was computed on a GPU and CUDA scatter sums are not
# bit-reproducible, so a CPU export differs by float round-off; TOLERANCE
# (relative, check (a)) overrides the default of the device; JOB_TIME the time
# limit. On the CPU (4 threads) one event takes ~2.5 min on the workstation
# (export rollout + the evaluate_rollout of check a): ~40 min for 15 events.
#
# Slurm cannot drop a #SBATCH --gres written in this file from the command
# line, so the resources are not in the #SBATCH lines: they are given to
# sbatch. Run this file with bash (outside a job) and it submits itself with
# the resources of DEVICE, printing the exact sbatch command:
#   DEVICE=cpu OUT_DIR=$HOME/flood/03_outputs/eval_protocol/rainmsgnn_pilot_export_v01 \
#       bash stockbridge/run_export_predictions.sbatch
# The equivalent explicit command for the CPU:
#   sbatch --partition=default_free --cpus-per-task=4 --mem=48G --time=01:00:00 \
#       --export=ALL,DEVICE=cpu,OUT_DIR=$HOME/flood/03_outputs/eval_protocol/rainmsgnn_pilot_export_v01 \
#       stockbridge/run_export_predictions.sbatch
#
# Defaults: the patch 3 pilot all_scales best.pt on its 15 phase 2 valid
# events. Extra arguments go to export_predictions.py (e.g. --split test).

set -euo pipefail

DEVICE="${DEVICE:-cuda}"
case "$DEVICE" in
    cuda) RESOURCES=(--partition=gpu-s_free --gres=gpu:1 --cpus-per-task=4 --mem=16G --time="${JOB_TIME:-00:30:00}")
          DEFAULT_TOLERANCE=1e-5 ;;
    cpu)  RESOURCES=(--partition=default_free --cpus-per-task=4 --mem=48G --time="${JOB_TIME:-01:00:00}")
          DEFAULT_TOLERANCE=1e-4 ;;
    *)    echo "ERROR: DEVICE must be cuda or cpu, got '$DEVICE'" >&2; exit 1 ;;
esac
TOLERANCE="${TOLERANCE:-$DEFAULT_TOLERANCE}"
: "${OUT_DIR:?set OUT_DIR to the export folder (predictions/RainMSGNN_<run>/ is written inside)}"

# Outside a job: submit this file with the resources of DEVICE.
if [ -z "${SLURM_JOB_ID:-}" ]; then
    CMD=(sbatch "${RESOURCES[@]}" --export=ALL,DEVICE="$DEVICE",TOLERANCE="$TOLERANCE",OUT_DIR="$OUT_DIR" "$0" "$@")
    echo "Submitting: ${CMD[*]}"
    exec "${CMD[@]}"
fi

CHECKPOINT="${CHECKPOINT:-$HOME/flood/03_outputs/mSWE-GNN_Stockbridge/patch3_pilot_v01/all_scales/best.pt}"
DATASET="${DATASET:-$HOME/flood/02_data/CityCAT_Winchester/swegnn/stockbridge_phase2_100_5m_v01}"
PT_MANIFEST="${PT_MANIFEST:-$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv}"

# REPO_DIR: a checkout of eval-export. A separate worktree keeps the clone used by
# the running training jobs on its branch:
#   git -C $HOME/flood/01_repositories/mSWE-GNN_Stockbridge worktree add \
#       $HOME/flood/01_repositories/mSWE-GNN_Stockbridge-eval eval-export
REPO_DIR="${REPO_DIR:-$HOME/flood/01_repositories/mSWE-GNN_Stockbridge-eval}"
SIF="$HOME/ResearchPam_HPC/containers/stockbridge_swegnn_pyg_torch212_cu121_v01.sif"

cd "$REPO_DIR"
module load apptainer/1.4.1

echo "===== RainMSGNN prediction export ====="
echo "Date: $(date) | Host: $(hostname) | Job: ${SLURM_JOB_ID} | partition ${SLURM_JOB_PARTITION:-?}"
echo "Device: $DEVICE | tolerance (check a): $TOLERANCE | CPUs: ${SLURM_CPUS_PER_TASK:-?}"
echo "Git branch: $(git rev-parse --abbrev-ref HEAD) | commit: $(git rev-parse HEAD)"
git status --short
echo "Checkpoint: $CHECKPOINT"
echo "Dataset: $DATASET"
echo "PT manifest: $PT_MANIFEST"
echo "Output: $OUT_DIR"
echo "Extra arguments: $*"

if [ ! -f stockbridge/export_predictions.py ]; then
    echo "ERROR: $REPO_DIR has no stockbridge/export_predictions.py (check out eval-export there)" >&2
    exit 1
fi
for f in "$SIF" "$CHECKPOINT" "$DATASET/static_graph.pt" "$PT_MANIFEST"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $f not found" >&2
        exit 1
    fi
done

NV=()
if [ "$DEVICE" = cuda ]; then
    if ! nvidia-smi; then
        echo "ERROR: DEVICE=cuda but no GPU in this job; submit with bash (see the header) or DEVICE=cpu" >&2
        exit 1
    fi
    NV=(--nv)
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

apptainer exec ${NV[@]+"${NV[@]}"} "$SIF" python stockbridge/export_predictions.py \
    --checkpoint "$CHECKPOINT" \
    --dataset-root "$DATASET" \
    --pt-manifest "$PT_MANIFEST" \
    --out "$OUT_DIR" \
    --device "$DEVICE" \
    --tolerance "$TOLERANCE" \
    "$@"

echo "===== Done: $(date) ====="
ls -la "$OUT_DIR"/predictions/*/
