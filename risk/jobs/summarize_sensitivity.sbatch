#!/bin/bash
#SBATCH --account=PR_carisma
#SBATCH --job-name=oq_sensitivity_summary
#SBATCH --time=0-01:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --partition=cpuq
#SBATCH --output=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-sensitivity-summary-%j.out
#SBATCH --error=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-sensitivity-summary-%j.err

set -euo pipefail
RISK_DIR=${SLURM_SUBMIT_DIR:?Submit this job from the risk repository}
cd "${RISK_DIR}"
PYTHON=/home/naveen.raguramalinga/opt/src/.venv/bin/python
"${PYTHON}" results/scripts/build_sensitivity_evidence.py
"${PYTHON}" ../../JCRR-EmulationRisk/scripts/sync_sensitivity_analysis.py \
  --sigma-job-id "${SIGMA_JOB_ID:?}" \
  --exposure-job-id "${EXPOSURE_JOB_ID:?}"
