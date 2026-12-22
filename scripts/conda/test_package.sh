#!/usr/bin/env bash
# Install boreal-solar from indexed build/channel via pixi; run non-bench/non-io tests.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=env_common.sh
source "${ROOT}/scripts/conda/env_common.sh"

ensure_pixi_ci
conda_ci_channel_args

FAIL=0
PASS=0
log_pass() { echo "PASS: $*"; PASS=$((PASS + 1)); }
log_fail() { echo "FAIL: $*"; FAIL=$((FAIL + 1)); }

if ! ls "${BOREAL_SOLAR_CONDA_OUTPUT}/linux-64"/boreal-solar-*.conda &>/dev/null 2>&1; then
  echo "No boreal-solar conda packages built under ${BOREAL_SOLAR_CONDA_OUTPUT}/linux-64" >&2
  exit 1
fi
if [[ ! -f "${BOREAL_SOLAR_CONDA_OUTPUT}/linux-64/repodata.json" ]]; then
  echo "Missing repodata.json; run index_channel before conda-test" >&2
  exit 1
fi

unset LD_LIBRARY_PATH
pixi_conda_test_cleanup_all

for py in ${BOREAL_SOLAR_PYTHON_VERSIONS}; do
  echo "=== Python ${py} (pixi) ==="
  work=$(pixi_conda_test_workdir "${py}")

  write_pixi_conda_test_manifest "${work}" "${py}" \
    'max = "==26.8.0.dev2026111105"' \
    'numpy = ">=2,<3"' \
    'xarray = ">=2024.1"' \
    'shapely = ">=2.0"' \
    'pandas = ">=2"' \
    'pyarrow = ">=16"' \
    'netcdf4 = "*"' \
    'dask = ">=2024.1"' \
    'zarr = ">=2.18,<3"' \
    'polars = ">=1.0"' \
    'aether = ">=2026.9"' \
    'pytest = "*"' \
    "$(pixi_conda_test_pkg_dep "${py}")"

  if ! pixi_conda_test_install "${work}"; then
    log_fail "pixi install python=${py} (max + boreal-solar)"
    pixi_conda_test_cleanup "${work}"
    continue
  fi

  if pixi_conda_test_run "${work}" python -c "
from pathlib import Path
import boreal.solar
import boreal.solar._mojo as m

path = Path(boreal.solar.__file__).resolve()
text = str(path)
print(f'boreal-solar {boreal.solar.__version__} @ {path}')
if '/src/boreal/solar/' in text:
    raise SystemExit('refusing editable/repo src import: ' + text)
if 'site-packages' not in text:
    raise SystemExit('expected site-packages install, got: ' + text)
root = path.parents[2]
assert (root / 'boreal_solar_kernels.so').is_file(), f'missing .so in {root}'
ok = m.available()
print('mojo available', ok, 'root', root)
assert ok, 'boreal_solar_kernels failed to load from package'
"; then
    log_pass "import + mojo py${py}"
  else
    log_fail "import + mojo py${py}"
    pixi_conda_test_cleanup "${work}"
    continue
  fi

  echo "=== pytest (not bench and not io and not live) python ${py} ==="
  if pixi_conda_test_run "${work}" env -u PYTHONPATH PYTHONNOUSERSITE=1 \
    pytest -q -m "not bench and not io and not live" "${ROOT}/tests"; then
    log_pass "pytest py${py}"
  else
    log_fail "pytest py${py}"
  fi

  pixi_conda_test_cleanup "${work}"
done

echo "=== boreal-solar conda test summary: ${PASS} passed, ${FAIL} failed ==="
[[ "${FAIL}" -eq 0 ]]
