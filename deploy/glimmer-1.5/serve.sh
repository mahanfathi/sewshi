#!/bin/sh
# Only the disposable Glimmer 1.5 container's writable layer changes.
set -eu
loader=/usr/local/lib/python3.14/dist-packages/vllm/model_executor/models/muse_glimmer.py
patch --batch --fuzz=0 "$loader" /glimmer-1.5/loader.patch
echo "47650fafdac2281a84f9c1eb126f445e71a7ab3f1f9b457a5a77f107a0b04e5c  $loader" | sha256sum --check -
exec vllm serve "$@"
