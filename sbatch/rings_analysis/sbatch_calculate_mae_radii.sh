#!/bin/bash

#SBATCH --partition=main
#SBATCH --time=2-00:00:00
#SBATCH --job-name=mae_radii
#SBATCH --output=out/%x_%A_%a.out
#SBATCH --mail-user=reutme@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL
#SBATCH --mem=512G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-53

set -euo pipefail

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST}"

module load anaconda
source activate tnbc_flim_test

REPO_DIR="/home/reutme/TNBC-SPATIAL-CHROMATIN-COMPACTION"
LEAP_LIST="${REPO_DIR}/leap_ids_core.txt"
PY="${REPO_DIR}/flim_analysis/spatial_analysis/calculate_mae_radii.py"
INPUT_PATH="/groups/assafza_group/assafza/reut/FLIM_FINAL_PAPER/full_tissue/core/FLIM_features_full_tissue.csv"

cd "${REPO_DIR}"


LEAP_ID=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${LEAP_LIST}" | tr -d '[:space:]')

if [ -z "${LEAP_ID}" ]; then
    echo "No leap_ID found for array task ${SLURM_ARRAY_TASK_ID}"
    exit 1
fi

LEAP_ID=$(printf "%03d" "$((10#${LEAP_ID}))")

echo "Processing leap_ID=${LEAP_ID}"
echo "Input file=${INPUT_PATH}"

python -u "${PY}" \
    --sample-type core \
    --leap-id "${LEAP_ID}" \
    --input-path "${INPUT_PATH}" \
    --start-radius 0 \
    --end-radius 1500 \
    --radius-size 50 \
    --batch-size 500 \
    --chunksize 100000

echo "Finished leap_ID=${LEAP_ID}"