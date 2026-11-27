#!/bin/bash
#SBATCH --job-name=msgnn_export_pred
#SBATCH --account=comet_smhfs
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.out
#SBATCH --error=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.err

# Export RainMSGNN rollout predictions to the common evaluation format
# (stockbridge/export_predictions.py): float32 (24, 305, 326) H per event in
# $OUT_DIR/predictions/RainMSGNN_<run>/, plus meta.json and export_report.json
# with checks (a) export vs best_metrics.json, (b) inactive cells = 0,
# (c) T1..T24 aligned with the PT obs. The job fails if a check fails.
#
# On the GPU, like the validation that wrote best_metrics.json (CUDA scatter
# sums are not bit-reproducible; the relative tolerance is 1e-5).
#
# Defaults: the patch 3 pilot all_scales run on its 15 phase 2 valid events.
#   OUT_DIR=$HOME/flood/03_outputs/eval_protocol/rainmsgnn_pilot_export_v01 \
#   sbatch stockbridge/run_export_predictions.sbatch
# Other run / events (extra arguments go to export_predictions.py):
#   CHECKPOINT=.../best.pt DATASET=... OUT_DIR=... sbatch stockbridge/run_export_predictions.sbatch --split test

set -euo pipefail

: "${OUT_DIR:?set OUT_DIR to the export folder (predictions/RainMSGNN_<run>/ is written inside)}"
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
echo "Date: $(date) | Host: $(hostname) | Job: ${SLURM_JOB_ID:-none}"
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
nvidia-smi || true

apptainer exec --nv "$SIF" python stockbridge/export_predictions.py \
    --checkpoint "$CHECKPOINT" \
    --dataset-root "$DATASET" \
    --pt-manifest "$PT_MANIFEST" \
    --out "$OUT_DIR" \
    --device cuda \
    "$@"

echo "===== Done: $(date) ====="
ls -la "$OUT_DIR"/predictions/*/
