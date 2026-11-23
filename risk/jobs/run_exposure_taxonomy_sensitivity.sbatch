#!/bin/bash
#SBATCH --account=PR_carisma
#SBATCH --job-name=oq_exposure_sensitivity
#SBATCH --time=0-08:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=cpuq
#SBATCH --output=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-exposure-sensitivity-%j.out
#SBATCH --error=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-exposure-sensitivity-%j.err

set -euo pipefail
RISK_DIR=${SLURM_SUBMIT_DIR:?Submit this job from the risk repository}
cd "${RISK_DIR}"
/home/naveen.raguramalinga/opt/src/.venv/bin/python \
  results/scripts/exposure_seed_sensitivity.py \
  --association-reference results/article_analysis/shared/inputs/oq_asset_site_association_true.csv \
  --output-dir results/article_analysis/sensitivity/exposure_assignment/outputs
/home/naveen.raguramalinga/opt/src/.venv/bin/python results/scripts/organize_article_analysis.py
