#!/usr/bin/env bash
# Isolation E2E runner for tests/test_pipeline_429.py (AstrBot 4.29.4).
#
# - image ID pinned from the read-only `docker inspect astrbot` of production
#   (astrbot-with-scipy:latest, base 4.27.5; production runs 4.29.4 from its
#   writable layer, so the checksum-verified 4.29.4 source is mounted over
#   /AstrBot/astrbot read-only),
# - production dependency overlay (opentelemetry/croniter only, no config or
#   credentials) mounted read-only at /overlay,
# - no network (--network none), read-only rootfs, tmpfs for /tmp and /work,
#   capabilities dropped, plugin mounted read-only into a fresh data root,
# - no production mounts: production data (/srv/docker/astrbot/data) is never
#   referenced here.
#
# Usage: bash tests/run-429.sh [extra pytest args]
set -euo pipefail

plugin_dir=$(cd "$(dirname "$0")/.." && pwd)
base=sha256:e0b0e73f6422ad944b1541416c3a8a4dc31cc555973d5016ae0e39739c309764
src=${ASTRBOT_429_SRC:-/srv/workspace/scratch/astrbot-429-router.OlSbgE/astrbot}
overlay=${ASTRBOT_429_OVERLAY:-/srv/workspace/scratch/astrbot-429-router.OlSbgE/site-overlay}

if [[ ! -f "$src/__init__.py" ]]; then
    printf '4.29.4 source snapshot not found: %s\n' "$src" >&2
    exit 2
fi
if [[ ! -d "$overlay" ]]; then
    printf 'dependency overlay not found: %s\n' "$overlay" >&2
    exit 2
fi

data_root=/work/ab
target=$data_root/data/plugins/astrbot_plugin_subagent_router_guard

printf 'pinned image: %s\n' "$base"
printf 'source:       %s\n' "$src"
printf 'overlay:      %s\n' "$overlay"
printf 'plugin:       %s\n\n' "$plugin_dir"

exec docker run --rm --pull=never --network none --read-only \
    --tmpfs /tmp --tmpfs /work \
    --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=bind,src=$src,dst=/AstrBot/astrbot,readonly" \
    --mount "type=bind,src=$overlay,dst=/overlay,readonly" \
    --mount "type=bind,src=$plugin_dir,dst=$target,readonly" \
    -e ASTRBOT_ROOT="$data_root" \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH="/overlay:/AstrBot:$data_root" \
    -e ASTRBOT_DISABLE_METRICS=1 \
    -e TESTING=1 \
    -w /work --entrypoint python3 "$base" \
    -m pytest -q --disable-warnings -p no:cacheprovider \
    "$target/tests/test_pipeline_429.py" "$@"
