#!/usr/bin/env bash
# Reuse the server's immutable image plus a read-only 4.29.4 source snapshot.
set -euo pipefail
snapshot=$(realpath "${ASTRBOT_429_SNAPSHOT:?Set ASTRBOT_429_SNAPSHOT to the isolated source/dependency directory}")
plugin=$(cd "$(dirname "$0")/.." && pwd)
image=${ASTRBOT_TEST_IMAGE:?Set ASTRBOT_TEST_IMAGE to a locally available image ID}
name=astrbot_plugin_subagent_router_guard
mounts=(--mount "type=bind,src=$snapshot/astrbot,dst=/AstrBot/astrbot,readonly")
if [[ -d "$snapshot/site-overlay" ]]; then
    mounts+=(--mount "type=bind,src=$snapshot/site-overlay,dst=/overlay,readonly")
fi
if [[ -n "${ASTRBOT_TEST_ZIP:-}" ]]; then
    mounts+=(--mount "type=bind,src=$(realpath "$ASTRBOT_TEST_ZIP"),dst=/artifact.zip,readonly")
fi
if [[ -n "${ASTRBOT_ROLLBACK_TEST_ZIP:-}" ]]; then
    mounts+=(--mount "type=bind,src=$(realpath "$ASTRBOT_ROLLBACK_TEST_ZIP"),dst=/rollback.zip,readonly")
fi
exec docker run --rm --pull=never --network none --read-only --tmpfs /tmp --tmpfs /work \
    --cap-drop ALL --security-opt no-new-privileges "${mounts[@]}" \
    --mount "type=bind,src=$plugin,dst=/src/$name,readonly" \
    -e ASTRBOT_ROOT=/work -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work:/AstrBot:/overlay \
    -e SAR_INTEGRATION_429=1 -w /work --entrypoint python3 "$image" \
    -m pytest -q -p no:cacheprovider "/src/$name/tests/test_real_429.py" "$@"
