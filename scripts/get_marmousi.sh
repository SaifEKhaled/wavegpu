#!/usr/bin/env bash
# Marmousi P-wave velocity (km/s), 1601 x 401 samples, 7.5 m spacing,
# float32 little endian, x-major. Mirrored in the Devito data repository.
set -euo pipefail
cd "$(dirname "$0")/../data"
url=https://raw.githubusercontent.com/devitocodes/data/master/Simple2D/vp_marmousi_bi
if [ ! -f vp_marmousi_bi ]; then
    if command -v curl >/dev/null; then curl -fL -o vp_marmousi_bi "$url"
    else wget -O vp_marmousi_bi "$url"; fi
fi
echo "2568004 bytes expected:"; wc -c vp_marmousi_bi
