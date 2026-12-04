#!/usr/bin/env bash
# Downloads public LendingClub loan data (2007-2017) and converts it to one parquet file.
set -euo pipefail
mkdir -p data
git clone --depth 1 https://github.com/kuhnrl30/LendingClubData /tmp/LendingClubData
python scripts/convert.py /tmp/LendingClubData/data data/lc_all.parquet
