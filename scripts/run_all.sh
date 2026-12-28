#!/usr/bin/env bash
# 전체 재현: 데이터 → 정답 → 테스트 → 실험 전부. 로그는 logs/, 표는 results/, 그림은 figures/.
#   bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync
uv run python scripts/download_data.py
uv run python scripts/build_annotations.py
uv run python tests/test_core.py | tee logs/test_core.log

for exp in exp_eda exp_evaluate exp_param_grid exp_param_fine exp_failures exp_rules \
           exp_binarize exp_bonus_conv exp_bonus_aspect exp_bonus_pdf exp_architecture exp_theory exp_mechanics exp_blur_sliding exp_svd_vs_blur exp_second_derivative exp_r13 exp_app_demo exp_edge_lineage; do
  echo "=== ${exp} ==="
  uv run python "experiments/${exp}.py" > /dev/null
  echo "    logs/${exp}.log"
done
echo "완료"
