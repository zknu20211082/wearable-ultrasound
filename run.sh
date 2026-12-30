#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
mkdir -p data/processed results figures models
stage="${1:-test}"
case "$stage" in
    full|statistics|train)
        index="${GPU_INDEX:-2}"
        [[ "$index" =~ ^[0-9]+$ ]] || { echo 'GPU_INDEX must be one integer' >&2; exit 2; }
        gpu_uuid="$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)"
        [[ "$gpu_uuid" =~ ^GPU-[0-9a-fA-F-]+$ ]] || exit 2
        export CUDA_VISIBLE_DEVICES="$gpu_uuid"
        printf 'Using physical accelerator %s\n' "$index"
        ;;
    *) export CUDA_VISIBLE_DEVICES="" ;;
esac
run_analysis_step() {
    local script="$1"
    shift
    python -u "src/${script}.py" "$@"
}
case "$stage" in
    test) python -m unittest discover -v -s tests ;;
    check) run_analysis_step check_inputs ;;
    full|prepare)
        run_analysis_step check_inputs
        run_analysis_step reach_prepare
        run_analysis_step reach_prepare video
        run_analysis_step gait_prepare
        run_analysis_step fascicle_prepare
        run_analysis_step trigger
        [[ "$stage" == full ]] || exit 0
        ;&
    train)
        run_analysis_step reach_models ridge neural
        run_analysis_step calibration
        [[ "$stage" == full ]] || exit 0
        ;&
    statistics)
        run_analysis_step reach_stats
        run_analysis_step personal
        run_analysis_step simple_baselines
        run_analysis_step replications ankle gait holm
        run_analysis_step gait_calibration
        run_analysis_step fascicle_transfer
        run_analysis_step refinement
        [[ "$stage" == full ]] || exit 0
        ;&
    figures) run_analysis_step plates; run_analysis_step verify_results ;;
    verify) run_analysis_step verify_results ;;
    refine) run_analysis_step refinement ;;
    *) echo 'Usage: ./run.sh {test|check|prepare|train|statistics|refine|figures|verify|full}' >&2; exit 2 ;;
esac
