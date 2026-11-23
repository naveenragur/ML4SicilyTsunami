#!/bin/bash
#SBATCH --account=PR_carisma
#SBATCH --job-name=oq_article_risk
#SBATCH --time=0-24:00
#SBATCH --array=0-25%1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=cpuq
#SBATCH --output=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-oq-article-risk-%A_%a.out
#SBATCH --error=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-oq-article-risk-%A_%a.err

set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    RISK_DIR=${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required for Slurm jobs}
else
    SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    RISK_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
fi
SCRIPT_DIR="${RISK_DIR}/jobs"
JOBS_DIR="${SCRIPT_DIR}/article_jobs"
MANIFEST="${JOBS_DIR}/job_manifest.csv"
SUPPORT="${SCRIPT_DIR}/article_utils.py"
OQ_BIN=${OQ_BIN:-/home/naveen.raguramalinga/opt/src/.venv/bin/oq}
OQ_PYTHON=${OQ_PYTHON:-/home/naveen.raguramalinga/opt/src/.venv/bin/python}
OQDATA_DIR=${OQDATA_DIR:-/home/naveen.raguramalinga/oqdata}
DRY_RUN=${DRY_RUN:-0}
task_id=${TASK_ID:-${SLURM_ARRAY_TASK_ID:-}}

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

[[ -n "${task_id}" ]] || fail "Set TASK_ID or SLURM_ARRAY_TASK_ID (valid range: 0-25)"
[[ "${task_id}" =~ ^[0-9]+$ ]] || fail "Task ID must be an integer: ${task_id}"
(( task_id >= 0 && task_id <= 25 )) || fail "Task ID is outside the manifest range 0-25: ${task_id}"
[[ "${DRY_RUN}" == "0" || "${DRY_RUN}" == "1" ]] || fail "DRY_RUN must be 0 or 1"
[[ -f "${MANIFEST}" ]] || fail "Missing manifest: ${MANIFEST}"
[[ -f "${SUPPORT}" ]] || fail "Missing support script: ${SUPPORT}"
[[ -x "${OQ_BIN}" ]] || fail "OpenQuake executable is unavailable: ${OQ_BIN}"
[[ -x "${OQ_PYTHON}" ]] || fail "OpenQuake Python is unavailable: ${OQ_PYTHON}"

manifest_line=$((task_id + 2))
IFS=, read -r listed_task profile scope token job_ini aggregation hazard_file export_dir required_outputs datastore_policy < <(
    sed -n "${manifest_line}p" "${MANIFEST}"
)
datastore_policy=${datastore_policy%$'\r'}
[[ -n "${job_ini:-}" && "${listed_task}" == "${task_id}" ]] || \
    fail "No valid manifest entry for task ${task_id}"

job_path="${JOBS_DIR}/${job_ini}"
hazard_path="${RISK_DIR}/${hazard_file}"
output_path="${RISK_DIR}/${export_dir}"
exposure_path="${RISK_DIR}/exposure/oq_inputs/exposure_model.xml"
vulnerability_path="${RISK_DIR}/vulnerability/oq_inputs/vulnerability_model_cm.xml"
event_rates_path="${RISK_DIR}/hazard/oq_inputs/event_rate_samples.csv"

for required in \
    "${job_path}" \
    "${hazard_path}" \
    "${exposure_path}" \
    "${vulnerability_path}" \
    "${event_rates_path}"
do
    [[ -f "${required}" ]] || fail "Missing required input: ${required}"
done

lock_file="/tmp/oq-article-risk-${USER}.lock"
exec 9>"${lock_file}"
flock -n 9 || fail "Another article-risk launcher holds ${lock_file}"

if [[ -f "${output_path}/.complete" ]]; then
    "${OQ_PYTHON}" "${SUPPORT}" check-completion \
        --output "${output_path}" \
        --required-outputs "${required_outputs}" \
        --task-id "${task_id}" \
        --job-ini "${job_path}"
    exit 0
fi
if [[ -d "${output_path}" ]] && [[ -n "$(find "${output_path}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    fail "Refusing to overwrite incomplete/non-empty output directory: ${output_path}"
fi

export OQ_DISTRIBUTE=processpool
export OQ_NUM_CORES=${SLURM_CPUS_PER_TASK:-16}
export NUMBA_CACHE_DIR=/tmp/oq-numba-${SLURM_JOB_ID:-manual}-${task_id}

effective_cores=$("${OQ_PYTHON}" -c 'from openquake.baselib import parallel; print(parallel.num_cores)')
[[ "${effective_cores}" == "${OQ_NUM_CORES}" ]] || \
    fail "OpenQuake sees ${effective_cores} workers; expected ${OQ_NUM_CORES}"

echo "Article risk task preflight passed"
echo "  task_id: ${task_id}"
echo "  profile: ${profile}"
echo "  scope: ${scope}"
echo "  token: ${token}"
echo "  aggregation: ${aggregation}"
echo "  job_ini: ${job_path}"
echo "  hazard: ${hazard_path}"
echo "  output: ${output_path}"
echo "  workers: ${effective_cores}"
echo "  datastore_policy: ${datastore_policy}"

if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'DRY RUN command: cd %q && %q engine --run %q\n' "${JOBS_DIR}" "${OQ_BIN}" "${job_ini}"
    printf 'DRY RUN postprocessing: resolve calculation ID, export risk_by_event, export agg_keys, validate outputs, write provenance\n'
    exit 0
fi

mkdir -p "${SCRIPT_DIR}/log" "${OQDATA_DIR}"
before_calc_id=$("${OQ_PYTHON}" "${SUPPORT}" max-calc-id --oqdata "${OQDATA_DIR}")
cd "${JOBS_DIR}"
"${OQ_BIN}" engine --run "${job_ini}"

calc_id=$("${OQ_PYTHON}" "${SUPPORT}" resolve-calc-id \
    --oqdata "${OQDATA_DIR}" \
    --after "${before_calc_id}" \
    --job-ini "${job_path}")

mkdir -p "${output_path}"
"${OQ_BIN}" export risk_by_event "${calc_id}" -d "${output_path}"
"${OQ_BIN}" show agg_keys "${calc_id}" > "${output_path}/agg_keys.txt"
openquake_version=$("${OQ_BIN}" --version)

"${OQ_PYTHON}" "${SUPPORT}" write-provenance \
    --output "${output_path}" \
    --oqdata "${OQDATA_DIR}" \
    --task-id "${task_id}" \
    --profile "${profile}" \
    --scope "${scope}" \
    --token "${token}" \
    --aggregation "${aggregation}" \
    --calculation-id "${calc_id}" \
    --job-ini "${job_path}" \
    --manifest "${MANIFEST}" \
    --hazard "${hazard_path}" \
    --exposure "${exposure_path}" \
    --vulnerability "${vulnerability_path}" \
    --event-rates "${event_rates_path}" \
    --datastore-policy "${datastore_policy}" \
    --openquake-version "${openquake_version}"

touch "${output_path}/.complete"
"${OQ_PYTHON}" "${SUPPORT}" validate-outputs \
    --output "${output_path}" \
    --required-outputs "${required_outputs}"
echo "Completed article risk task ${task_id} with OpenQuake calculation ${calc_id}"
