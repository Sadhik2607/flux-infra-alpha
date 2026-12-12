#!/usr/bin/env bash
# Paired 4×4 comparison. All arms replay each block seed once in a balanced order.
set -Eeuo pipefail

output=${1:?usage: GPU_RATE_USD=... RATE_SOURCE=... bash benchmarks/study.sh RESULT_DIR}
rate=${GPU_RATE_USD:?set GPU_RATE_USD to the attributed hourly GPU and disk rate}
source_note=${RATE_SOURCE:?set RATE_SOURCE to the provider quote, scope and date}
python=${PYTHON:-python}
export PYTHONPATH=src
mkdir -p "$output"
printf 'block\tseed\tarm\tstatus\n' > "$output/study.tsv"
failed=0
for block in 0 1 2 3; do
  case "$block" in
    0) order=(eager full hotshape dynamic) ;;
    1) order=(full dynamic eager hotshape) ;;
    2) order=(dynamic hotshape full eager) ;;
    3) order=(hotshape eager dynamic full) ;;
  esac
  seed=$((431700 + block))
  for arm in "${order[@]}"; do
    dir="$output/block-$block/$arm"
    opt=(--label "$arm")
    if [[ "$arm" != eager ]]; then
      opt+=(--compile --compiled-only --compiled-policy sequential
            --compile-strategy "$arm" --isolate-compile-cache)
    fi
    printf 'STUDY_START block=%s arm=%s seed=%s UTC=%s\n' "$block" "$arm" "$seed" "$(date -u +%FT%TZ)"
    if "$python" -m benchmarks.run --backend cuda --output "$dir" --policies sequential \
        --trace bursty --trace-shapes 512x512,768x512 --hot-shape-percent 75 \
        --burst-size 4 --prompt-repeat-percent 0 --seed "$seed" --rates 1.25 \
        --seconds 32 --repeats 1 --precondition 12 --steps 4 --width 512 --height 512 \
        --max-batch 2 --retain-images 6 --startup-timeout 350 --timeout 120 \
        --usd-per-hour "$rate" --rate-source "$source_note" "${opt[@]}" \
      && "$python" -m benchmarks.report "$dir"; then
      state=complete
    else
      state=invalid
      failed=1
    fi
    printf '%s\t%s\t%s\t%s\n' "$block" "$seed" "$arm" "$state" >> "$output/study.tsv"
    printf 'STUDY_END block=%s arm=%s status=%s UTC=%s\n' "$block" "$arm" "$state" "$(date -u +%FT%TZ)"
  done
done
exit "$failed"
