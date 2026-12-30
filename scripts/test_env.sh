#!/usr/bin/env bash
# Run the tests in a temporary environment with a given set of versions.
#
#   scripts/test_env.sh <row> [pytest arguments]
#
# The rows are listed below, and in ROWS in the Makefile and row in
# .github/workflows/ci.yml.  uv.lock isn't used or changed.
set -euo pipefail

row=${1:-}
shift || true

# numpy is limited for older rows, since older versions of pandas and
# scikit-learn weren't built for numpy 2
case "$row" in
    oldest)
        python=3.9
        versions=('scikit-learn==1.0' 'pandas==1.3.0' 'numpy==1.21.*'
                  'scipy==1.7.*' 'patsy==0.5.2') ;;
    baseline)  # what sktutor 0.2.3 was built with
        python=3.10
        versions=('scikit-learn==1.1.2' 'pandas==1.4.3' 'numpy==1.22.*'
                  'scipy==1.8.*' 'patsy==0.5.2') ;;
    py311)
        python=3.11
        versions=('scikit-learn==1.2.*' 'pandas==1.5.*' 'numpy==1.23.*') ;;
    py39-newest)
        python=3.9
        versions=('scikit-learn==1.6.*' 'pandas==2.3.*' 'numpy==2.0.*') ;;
    py310-newest)
        python=3.10
        versions=('scikit-learn==1.7.*' 'pandas==2.3.*' 'numpy==2.2.*') ;;
    py312)
        python=3.12
        versions=('scikit-learn==1.4.*' 'pandas==2.1.*' 'numpy==1.26.*') ;;
    py313)
        python=3.13
        versions=('scikit-learn==1.6.*' 'pandas==2.2.*' 'numpy==2.1.*') ;;
    py314)
        python=3.14
        versions=('scikit-learn==1.8.*' 'pandas==3.0.*' 'numpy==2.4.*') ;;
    newest)
        python=3.15
        versions=('scikit-learn' 'pandas' 'numpy') ;;
    *)
        echo "unknown row: '$row'" >&2
        exit 2 ;;
esac

cd "$(dirname "$0")/.."

with=()
for version in "${versions[@]}"; do
    with+=(--with "$version")
done

run=(uv run --quiet --no-project --isolated --python "$python"
     --with-editable . --with 'pytest>=8' "${with[@]}")

"${run[@]}" python - "$row" <<'EOF'
import platform
import sys
from importlib.metadata import version

names = ['scikit-learn', 'pandas', 'numpy', 'scipy', 'patsy']
print('{}: python {}, {}'.format(
    sys.argv[1], platform.python_version(),
    ', '.join(name + ' ' + version(name) for name in names)))
EOF
"${run[@]}" python -m pytest -q --tb=short -p no:cacheprovider "$@"
