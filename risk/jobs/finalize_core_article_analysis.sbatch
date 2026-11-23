#!/bin/bash
#SBATCH --account=PR_carisma
#SBATCH --job-name=oq_core_tables
#SBATCH --time=0-01:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=cpuq
#SBATCH --output=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-oq-core-tables-%j.out
#SBATCH --error=/mnt/beegfs/nragu/tsunami/ML4SicilyTsunami/risk/jobs/log/slurm-oq-core-tables-%j.err

set -euo pipefail

RISK_DIR=${SLURM_SUBMIT_DIR:?Submit this script from the risk directory}
cd "${RISK_DIR}"
/home/naveen.raguramalinga/opt/src/.venv/bin/python results/scripts/make_paper_tables.py
/home/naveen.raguramalinga/opt/src/.venv/bin/python results/scripts/build_paper_figures.py
/home/naveen.raguramalinga/opt/miniconda3/envs/pygmt/bin/python results/scripts/build_domain_map.py
echo "Paper tables, figures, and domain map complete; read sacct from the login node"
