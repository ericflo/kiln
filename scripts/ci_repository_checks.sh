#!/usr/bin/env bash
# Main always checks the full portable gate, including historical evidence.
set -euo pipefail
python3 scripts/check_repository_artifacts.py
python3 scripts/check_production_file_budget.py
python3 scripts/check_runtime_env_contract.py --check
python3 scripts/check_source_parsing_tests.py
python3 scripts/check_config_schema.py --self-test
python3 scripts/check_openenv_contract.py --self-test
python3 scripts/check_http_api_contract.py --self-test
python3 scripts/generate_observability_schema.py --check
python3 scripts/generate_artifact_schema.py --check
python3 scripts/generate_eval_schema.py --check
python3 scripts/generate_control_plane_schema.py --check
python3 scripts/check_release_versions.py

python3 -m unittest discover -s scripts/qualification/tests
mapfile -d '' receipts < <(find qualification/receipts -type f -name '*.json' -print0 | sort -z)
if [ "${#receipts[@]}" -gt 0 ]; then
  python3 scripts/qualification/receipt.py "${receipts[@]}"
fi
git cat-file -e 9371035bfeb3908ebf47bd107eb53f98c529be3e^{commit} 2>/dev/null || git fetch --no-tags --depth=1 https://github.com/ericflo/kiln.git 9371035bfeb3908ebf47bd107eb53f98c529be3e
scripts/qualification/validate_retained_evidence.sh
