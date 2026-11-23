#!/bin/bash
#SBATCH --account=PR_carisma
#SBATCH --job-name=oq_core_analysis
#SBATCH --time=0-08:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=cpuq
#SBATCH --output=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-oq-core-analysis-%j.out
#SBATCH --error=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-oq-core-analysis-%j.err

set -euo pipefail

RISK_DIR=${SLURM_SUBMIT_DIR:?Submit this script from the risk directory}
cd "${RISK_DIR}"
PYTHON=/home/naveen.raguramalinga/opt/src/.venv/bin/python

"${PYTHON}" results/scripts/audit_training_events.py
"${PYTHON}" results/scripts/build_article_analysis.py
"${PYTHON}" results/scripts/audit_pml_support.py
"${PYTHON}" results/scripts/build_core_evidence.py
"${PYTHON}" results/scripts/build_counterfactual_evidence.py
ASSOCIATION="${RISK_DIR}/results/article_analysis/oq_asset_site_association_true.csv"
if [[ ! -f "${ASSOCIATION}" ]]; then
  ASSOCIATION="${RISK_DIR}/results/article_analysis/shared/inputs/oq_asset_site_association_true.csv"
fi
"${PYTHON}" results/scripts/build_asset_convergence.py \
    --association "${ASSOCIATION}"
/home/naveen.raguramalinga/opt/miniconda3/envs/pygmt/bin/python results/scripts/build_domain_map.py

echo "Core article analysis completed from the 14 article OQ cases"
