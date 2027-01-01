set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python prep.py
python newdata.py
for stage in fit cal test; do python model.py "$stage"; done
for stage in fit cal test; do python refine.py "$stage"; done
python stats.py
python report.py
python length_check.py --train
python length_check.py
python features.py --build
python tables.py
python predict_final.py --check
python validation.py
python lengths_extra.py
python matched.py
for view in 0 1 2; do python pair_controls.py "$view"; done
for method in D R; do python runtime.py "$method"; done
python sage.py
python screenext.py
python external.py
python rank_check.py
python audit_analysis.py
python compact.py --profile
python raid_panel.py
python raid_score.py
python encode_parallel.py
python transfer.py
python local_run.py
python extra_encoder.py
python local_analysis.py
