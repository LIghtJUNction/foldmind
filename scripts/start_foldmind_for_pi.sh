#!/usr/bin/env bash
# Thin alias to the single canonical launcher (rolling-update architecture).
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/launch_pi_foldmind.sh" --server-only --restart "$@"
