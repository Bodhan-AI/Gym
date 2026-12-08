#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build the renderer image with enroot (no Docker needed) and unpack it to a directory for the server:
#
#   build_enroot.sh OUTPUT_DIR
#
# writes OUTPUT_DIR/mathvdiagram-render.sqsh and OUTPUT_DIR/mathvdiagram-render-rootfs/. Set
# MATHVDIAGRAM_RENDERER_ROOTFS to the second. Installs the same packages as the Dockerfile. Needs network access,
# enroot, unsquashfs, and about 15 GB free in ENROOT_DATA_PATH (default: a temporary directory).
set -euo pipefail

out=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
base="python@sha256:1cbf5090b131eace73aff87e4e5d3d27900ee5ffbe8d61fa2ede4bd6e231c7cf"  # python:3.13-slim-bookworm
work=$(mktemp -d)
export ENROOT_DATA_PATH=${ENROOT_DATA_PATH:-$work/data} ENROOT_CACHE_PATH=${ENROOT_CACHE_PATH:-$work/cache}
# Keep host files out of the image: no home directory mount during the build.
export ENROOT_MOUNT_HOME=no
name="mathvdiagram-build-$$"
trap 'enroot remove -f "$name" >/dev/null 2>&1 || true; rm -rf "$work"' EXIT

mkdir -p "$out"
enroot import -o "$work/base.sqsh" "docker://$base"
enroot create -n "$name" "$work/base.sqsh"
# `enroot start` hooks add the calling host user to /etc/passwd, /etc/group and /etc/shadow and create their home
# directory in the image. Keep the base image's account files so they can be restored after the build.
rootfs="$ENROOT_DATA_PATH/$name"
host_home=$(getent passwd "$(id -u)" | cut -d: -f6)
[[ -e $rootfs$host_home ]] && home_existed=1 || home_existed=0
mkdir "$work/accounts"
for file in passwd group shadow gshadow; do
    if [[ -e $rootfs/etc/$file ]]; then cp -a "$rootfs/etc/$file" "$work/accounts/"; fi
done
enroot start --root --rw --env DEBIAN_FRONTEND=noninteractive \
    --mount "$here/requirements.txt:/tmp/requirements.txt" --mount "$here/../renderer.py:/tmp/renderer.py" \
    "$name" sh -c '
set -e
apt-get update
apt-get install -y --no-install-recommends \
    texlive-full=2022.20230122-3 poppler-utils=22.12.0-2+deb12u3 libcairo2=1.16.0-7 \
    fonts-dejavu-core=2.37-6 fonts-liberation2=2.1.5-1 util-linux=2.38.1-5+deb12u3
rm -rf /var/lib/apt/lists/* /root/.cache /root/.wget-hsts /root/.python_history
python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.txt
python -m pip check
mkdir -p /workspace
cd /tmp && HOME=/tmp python -I /tmp/renderer.py --check
'
# Undo what the enroot hooks added for the host user, then drop the empty mount-point directories they created.
cp -a "$work/accounts/." "$rootfs/etc/"
if (( ! home_existed )); then rm -rf "${rootfs:?}$host_home"; fi
find "$rootfs/mnt" "$rootfs/home" "$rootfs/media" -mindepth 1 -depth -type d -empty -delete
rm -rf "$rootfs/tmp/requirements.txt" "$rootfs/tmp/renderer.py" "$rootfs/tmp/matplotlib" "$rootfs/tmp/.cache"
enroot export -f -o "$out/mathvdiagram-render.sqsh" "$name"
rm -rf "$out/mathvdiagram-render-rootfs"
unsquashfs -q -d "$out/mathvdiagram-render-rootfs" "$out/mathvdiagram-render.sqsh"
sha256sum "$out/mathvdiagram-render.sqsh"
echo "MATHVDIAGRAM_RENDERER_ROOTFS=$out/mathvdiagram-render-rootfs"
