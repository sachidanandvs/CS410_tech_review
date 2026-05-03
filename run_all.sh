#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "preparing data ..."
python data.py

echo "FP baseline training ..."
python train_fp.py

echo "QAT int8 fine-tune ..."
python train_qat.py --scheme int8

echo "QAT int4 fine-tune ..."
python train_qat.py --scheme int4

echo "convert + evaluate all 5 models ..."
python eval.py

echo "plotting ..."
python plot.py

echo "DONE. See runs/ and runs/plots/ for results."
