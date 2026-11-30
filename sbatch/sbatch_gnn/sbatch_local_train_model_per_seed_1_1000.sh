#!/bin/bash

#SBATCH --partition=rtx6000
#SBATCH --qos=assafza
#SBATCH --time=4-00:00:00
#SBATCH --job-name=train_gnn_all_seeds
#SBATCH --output=out/train_gnn_all_seeds-%A_%a.out
#SBATCH --mail-user=reutme@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL
#SBATCH --cpus-per-task=2
# params.seed_list currently contains 20 seeds. Update this range if its length changes.
#SBATCH --array=0-19%10
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --mem=64G
#SBATCH --exclude=cs-6000-[01-04],ise-cpu256-[04,09,28,22,29,31,01,03,10]

set -euo pipefail

module load anaconda
source activate tnbc_flim_test

PY="flim_analysis/gnn_classification/train_model/train_gnn_model_main.py"

# Support submission from either the repository root or its parent directory.
if [[ -f "${SLURM_SUBMIT_DIR}/${PY}" ]]; then
  PROJECT_DIR="${SLURM_SUBMIT_DIR}"
elif [[ -f "${SLURM_SUBMIT_DIR}/TNBC-SPATIAL-CHROMATIN-COMPACTION/${PY}" ]]; then
  PROJECT_DIR="${SLURM_SUBMIT_DIR}/TNBC-SPATIAL-CHROMATIN-COMPACTION"
else
  echo "ERROR: Cannot find ${PY} from ${SLURM_SUBMIT_DIR}" >&2
  exit 1
fi

cd "${PROJECT_DIR}"

GRAPH_TYPE="${1:-gnn}"
case "${GRAPH_TYPE}" in
  gnn|structure_gnn|shuffling_gnn) ;;
  *)
    echo "ERROR: graph type must be gnn, structure_gnn, or shuffling_gnn" >&2
    exit 1
    ;;
esac

# Read the authoritative values from config/params.py after activating the
# project environment. Each array index selects one actual seed value.
mapfile -t seeds < <(
  python -c 'import config.params as params; print(*params.seed_list, sep="\n")'
)

task_index="${SLURM_ARRAY_TASK_ID}"

SEED="${seeds[$task_index]}"

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "GRAPH_TYPE=${GRAPH_TYPE}"
echo "SEED=${SEED}"
echo "Started=$(date)"

python -u "${PY}" "${GRAPH_TYPE}" \
  --patch-size 1000 \
  --overlap 0.75 \
  --feature_type lifetime \
  --max_dist 30 \
  --model-id 1 \
  --seed "${SEED}"

echo "Finished=$(date)"
