#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname "$0")" && pwd -P)
if [ "$#" -eq 0 ]; then
    set -- --pick
fi
exec "$root/qwen35-chat" "$@"
