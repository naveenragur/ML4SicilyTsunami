#!/bin/bash
#SBATCH --account=PR_carisma
#SBATCH --job-name=oq_core_summary
#SBATCH --time=0-00:30
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=cpuq
#SBATCH --output=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-oq-core-summary-%j.out
#SBATCH --error=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-oq-core-summary-%j.err

set -euo pipefail

RISK_DIR=${SLURM_SUBMIT_DIR:?Submit this script from the risk directory}
cd "${RISK_DIR}"
PYTHON=/home/naveen.raguramalinga/opt/src/.venv/bin/python
if [[ ! -f results/article_analysis/computational_cost_report.json && \
      ! -f results/article_analysis/computational_cost/reports/computational_cost_report.json ]]; then
  echo "Run build_run_costs.py with the array ID from the login node before submitting this job" >&2
  exit 1
fi

"${PYTHON}" results/scripts/build_paper_figures.py
"${PYTHON}" results/scripts/write_core_findings.py
"${PYTHON}" results/scripts/organize_article_analysis.py
"${PYTHON}" /mnt/beegfs/nragu/tsunami/JCRR-EmulationRisk/scripts/sync_core_analysis.py
echo "Core results summarized and copied to paper workspace"
