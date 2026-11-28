#!/bin/sh
set -eu
if [ ! -f models/best_model.joblib ]; then
  if [ "${ALLOW_SYNTHETIC_DEMO:-false}" != "true" ]; then
    echo "No trained model found. Provide a trained model artifact, or explicitly set ALLOW_SYNTHETIC_DEMO=true to build the synthetic demo model." >&2
    exit 1
  fi
  if [ ! -f data/raw/loan_applications.csv ]; then python -m src.data --make-demo; fi
  python -m src.data
  python -m src.train
fi
exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}"
