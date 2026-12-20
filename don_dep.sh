#!/usr/bin/env bash
# Dry run by default: lists what would be removed. Run with DRY=0 to delete.
cd "$(dirname "$0")" || exit 1
DRY="${DRY:-1}"
V=value_aware_squeezed_project; S=SqueezedAttention-main; T=$S/transformers
LIST=(
  "$V/docs" "$V/benchmarks" "$V/configs" "$V/README.md" "$V/pyproject.toml" "$V/requirements.txt"
  "$V/scripts/logs_P0" "$V/scripts/ket_qua_vb_nogate"
  "$S/thu.jsonl" "$S/squeezedattention/old_clustering.py" "$S/environment.yml"
  "$S/awq_quantize_llama2_32k.py" "$S/quantize_awq.py" "$S/figs"
  environment.yml requirement_win.yml
  "$T/docs" "$T/examples" "$T/tests" "$T/docker" "$T/notebooks" "$T/templates" "$T/i18n"
  "$T/.circleci" "$T/.github"
)
for f in "$T"/README_*.md; do [ -e "$f" ] && LIST+=("$f"); done
for p in "${LIST[@]}"; do
  [ -e "$p" ] || continue
  if [ "$DRY" = 1 ]; then echo "would remove: $p"; else rm -rf -- "$p" && echo "removed: $p"; fi
done
if [ "$DRY" != 1 ] && [ -f requirement_conda.yml ]; then mv requirement_conda.yml environment.yml; echo "renamed requirement_conda.yml -> environment.yml"; fi
[ "$DRY" = 1 ] && echo "(dry run; DRY=0 bash don_dep.sh to delete, then mv requirement_conda.yml environment.yml is done automatically)"
