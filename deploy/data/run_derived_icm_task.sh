#!/bin/bash
# usage: run_task.sh tasks.tsv  (uses SLURM_ARRAY_TASK_ID, 1-based line)  -- issue 1496
D=/scratch/tsingh65/cgm_work/data; CODE=${CODE:-/scratch/tsingh65/cgm-absorber-requirements}
export TNG_WORK=/scratch/tsingh65/cgm_work OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
IFS=$'\t' read -r SUITE REPO OBJ CACHE CUT GAL BASE NEL < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
OUT=$D/viz_1496/$REPO/$OBJ; mkdir -p $OUT
PY=/scratch/tsingh65/cgm_work/envs/tng311/bin/python
cd $CODE
if [ -f $OUT/verify_report.json ] && grep -q '"pass": true' $OUT/verify_report.json; then echo skip; exit 0; fi
if ! { grep -q '"files_ok": true' $OUT/build_report.json 2>/dev/null && [ -f $OUT/cache/L4_derived.npz ]; }; then
rm -rf $OUT/viz $OUT/build_report.json
$PY deploy/data/build_derived.py --cache $CACHE --cutout $CUT --galaxy $GAL --ion-table-dir $D/trident_slim_v3 \
  --base-manifest $BASE --only-new --out $OUT --workers ${SLURM_CPUS_PER_TASK:-4} || exit 1
fi
$PY $CODE/deploy/data/verify_derived_cubes.py --cache $CACHE --cutout $CUT --galaxy $GAL --out $OUT || exit 2
rm -f $OUT/cache/*_derived.npz
echo done $REPO $OBJ
