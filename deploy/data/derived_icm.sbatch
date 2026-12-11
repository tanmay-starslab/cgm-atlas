#!/bin/bash
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J v1496-icm
#SBATCH -o /scratch/tsingh65/cgm_work/data/viz_1496/logs/v1496-icm-%A_%a.out
exec ${CODE:-/scratch/tsingh65/cgm-absorber-requirements}/deploy/data/run_derived_icm_task.sh /scratch/tsingh65/cgm_work/data/viz_1496/tasks_icm.tsv
