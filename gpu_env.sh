#!/bin/sh

SITE_PACKAGES="$(pwd)/.venv/lib/python3.12/site-packages"
if [ -d "$SITE_PACKAGES/nvidia" ]; then
    NVIDIA_LIBS="$(
        find "$SITE_PACKAGES/nvidia" -type d -name lib -printf '%p:' |
        tr -d '\n'
    )"
    export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
