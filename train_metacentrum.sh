
#!/bin/bash
#PBS -N r2gs_compression_train
#PBS -l select=1:ncpus=1:mem=32gb:scratch_local=400gb:ngpus=1:gpu_mem=40gb:gpu_cap=compute_70
#PBS -l walltime=12:00:00

set -euo pipefail

test -n "${SCRATCHDIR:-}" || { echo "SCRATCHDIR is not set"; exit 1; }
export TMPDIR="${SCRATCHDIR}"

WORK_SRC="${PBS_O_WORKDIR:-$HOME/r2gs-compression}"

RUN_TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="${WORK_SRC}/output/${RUN_TIMESTAMP}"

cleanup() {
  local exit_code=$?
  trap - EXIT TERM

  local scratch_run_dir="${SCRATCHDIR}/output/${RUN_TIMESTAMP}"
  local zip_file="${SCRATCHDIR}/output_${RUN_TIMESTAMP}.zip"

  if [ -d "${scratch_run_dir}" ]; then
    (
      cd "${scratch_run_dir}" &&
      zip -r "${zip_file}" .
    ) || echo "ZIP creation failed, copying uncompressed output"

    mkdir -p "${OUTPUT_DIR}"
    cp -r "${scratch_run_dir}/." "${OUTPUT_DIR}/"

    if [ -f "${zip_file}" ]; then
      cp "${zip_file}" "${OUTPUT_DIR}/"
    fi

    echo "Output saved to: ${OUTPUT_DIR}"
  fi

  clean_scratch || true
  exit "${exit_code}"
}

trap cleanup EXIT
trap 'exit 143' TERM

cd "${WORK_SRC}"

module purge
module load cuda/12.6.1-gcc-10.2.1-hplxoqp
module load gcc/12.1.0-gcc-10.2.1-q5ykv26

source .venv/bin/activate

cp -r "${WORK_SRC}/src" "${SCRATCHDIR}/"
cp -r "${WORK_SRC}/thirdparty" "${SCRATCHDIR}/"
cp -r "${WORK_SRC}/input" "${SCRATCHDIR}/"

cd "${SCRATCHDIR}"

CASES=(
  "0_chest_cone"
  "0_head_cone"
  "usb"
  "egg1"
)

nvidia-smi

# Train dataset using R2 gaussian
for case in "${CASES[@]}"; do
  src_dir="input/init_data/${case}"
  model_dir="output/${RUN_TIMESTAMP}/${case}"

  echo "R2 gaussian training case: ${case}"
  python thirdparty/r2_gaussian/train.py -s "${src_dir}" -m "${model_dir}"
done

RATIOS=(
  90
  80
  70
  60
  50
  40
  30
  20
  10
)

# Compact using PUP
for case in "${CASES[@]}"; do
  for ratio in "${RATIOS[@]}"; do
    src_dir="input/init_data/${case}"
    model_dir="output/${RUN_TIMESTAMP}/${case}"

    prune_ratio=$(awk -v r="${ratio}" 'BEGIN { printf "%.2g", r / 100 }')
    
    echo "PUP training case: ${ratio} with no refinement: ${case}"
    python src/train.py -s "${src_dir}" -m "${model_dir}" --prune_ratios "${prune_ratio}" --scene_file_name "point_cloud_pup_${ratio}.pickle" --volume_file_name "vol_pred_pup_${ratio}.npy"
    python src/eval.py -i "${model_dir}/point_cloud/iteration_30000/vol_pred_pup_${ratio}.npy" -gt "${model_dir}/point_cloud/iteration_30000/vol_gt.npy"
    python src/print_gaussians.py -i "${model_dir}/point_cloud/iteration_30000/point_cloud_pup_${ratio}.pickle"
    
    echo "PUP training case: ${ratio} with refinement: ${case}"
    python src/train.py -s "${src_dir}" -m "${model_dir}" --prune_ratios "${prune_ratio}" --refine --scene_file_name "point_cloud_pup_${ratio}_refine.pickle" --volume_file_name "vol_pred_pup_${ratio}_refine.npy"
    python src/eval.py -i "${model_dir}/point_cloud/iteration_30000/vol_pred_pup_${ratio}_refine.npy" -gt "${model_dir}/point_cloud/iteration_30000/vol_gt.npy"
    python src/print_gaussians.py -i "${model_dir}/point_cloud/iteration_30000/point_cloud_pup_${ratio}_refine.pickle"
  done
done

# Compact using PUP using multi-round prune refine
for case in "${CASES[@]}"; do
  src_dir="input/init_data/${case}"
  model_dir="output/${RUN_TIMESTAMP}/${case}"
  
  echo "PUP training case: 80_50 with no refinement: ${case}"
  python src/train.py -s "${src_dir}" -m "${model_dir}" --prune_ratios 0.8 0.5 --scene_file_name "point_cloud_pup_80_50.pickle" --volume_file_name "vol_pred_pup_80_50.npy"
  python src/eval.py -i "${model_dir}/point_cloud/iteration_30000/vol_pred_pup_80_50.npy" -gt "${model_dir}/point_cloud/iteration_30000/vol_gt.npy"
  python src/print_gaussians.py -i "${model_dir}/point_cloud/iteration_30000/point_cloud_pup_80_50.pickle"

  echo "PUP training case: 80_50 with refinement: ${case}"
  python src/train.py -s "${src_dir}" -m "${model_dir}" --prune_ratios 0.8 0.5 --refine --scene_file_name "point_cloud_pup_80_50_refine.pickle" --volume_file_name "vol_pred_pup_80_50_refine.npy"
  python src/eval.py -i "${model_dir}/point_cloud/iteration_30000/vol_pred_pup_80_50_refine.npy" -gt "${model_dir}/point_cloud/iteration_30000/vol_gt.npy"
  python src/print_gaussians.py -i "${model_dir}/point_cloud/iteration_30000/point_cloud_pup_80_50_refine.pickle"
done

echo "Training complete"
exit 0
