#!/bin/bash
# Fetch the EO-WM benchmark files (github.com/Luo-Z13/EO-WM, pinned commit). They are not redistributed here
# because the EO-WM repository has no licence. Creates:
#   benchmark_csv/{seasonal_pairs,extreme_summer}_benchmark.csv
#   eval/eowm_seasonal_metrics.py   (verbatim lines 60-446 of script/earthformer_eval_seasonal_bench.py)
#   eval/eowm_extreme_metrics.py    (verbatim lines 66-303 of script/earthformer_eval_extreme_summer_bench.py)
set -euo pipefail
COMMIT=113aa6050abffe830c08bc5b62618183e81869be
RAW=https://raw.githubusercontent.com/Luo-Z13/EO-WM/$COMMIT
cd "$(dirname "$0")/.."
mkdir -p benchmark_csv eval
for f in seasonal_pairs_benchmark.csv extreme_summer_benchmark.csv; do curl -sSfL -o benchmark_csv/$f $RAW/benchmark_csv/$f; done
tmp=$(mktemp -d)
curl -sSfL -o $tmp/seasonal.py $RAW/script/earthformer_eval_seasonal_bench.py
curl -sSfL -o $tmp/extreme.py $RAW/script/earthformer_eval_extreme_summer_bench.py
{ cat <<HDR
"""EO-WM Seasonal Matched-Pair metrics, copied verbatim from
https://github.com/Luo-Z13/EO-WM script/earthformer_eval_seasonal_bench.py (lines 60-446, commit ${COMMIT:0:7})
by scripts/fetch_eowm.sh. Earthformer-specific parts omitted.
"""
import dataclasses
import json
import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats as scipy_stats

HDR
  sed -n 60,446p $tmp/seasonal.py; } > eval/eowm_seasonal_metrics.py
{ cat <<HDR
"""EO-WM Extreme Summer metrics, copied verbatim from
https://github.com/Luo-Z13/EO-WM script/earthformer_eval_extreme_summer_bench.py (lines 66-303, commit ${COMMIT:0:7})
by scripts/fetch_eowm.sh. Earthformer-specific parts omitted.
"""
import json
import math

import numpy as np
import torch

HDR
  sed -n 66,303p $tmp/extreme.py; } > eval/eowm_extreme_metrics.py
rm -rf $tmp
echo "fetched EO-WM benchmark CSVs and metric code at ${COMMIT:0:7}"
