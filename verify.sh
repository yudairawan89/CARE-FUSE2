set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python stats.py --verify
python report.py --verify
python length_check.py --verify
python tables.py --verify
python rank_check.py --verify
python audit_analysis.py --verify
python integrity.py
python transfer.py --verify
python local_analysis.py --verify
