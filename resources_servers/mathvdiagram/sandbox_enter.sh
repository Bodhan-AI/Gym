#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Runs renderer.py inside the unpacked renderer image, isolated from the host. sandbox.py starts this script as the
# first process of fresh user, mount, network and PID namespaces:
#
#   unshare --user --map-root-user --mount --net --pid --fork --kill-child sh sandbox_enter.sh ROOTFS JOB SIZE_MIB ARGS...
#
# - The image (ROOTFS) is bind-mounted read-only; /dev holds only null, zero, full, random and urandom; /tmp and
#   /workspace are private tmpfs mounts of at most SIZE_MIB each; /proc belongs to the new PID namespace. The
#   network namespace has no interfaces up, so there is no network. Host files outside ROOTFS are not visible.
# - JOB/request.json and JOB/renderer.py are copied into /workspace. After renderer.py exits, only result.json and
#   output.png are copied back to JOB, as regular files (cp -P never follows a symbolic link).
# - The renderer runs with every capability dropped and no_new_privs, so it cannot change these mounts.
# - When this script exits, the kernel kills every process left in the PID namespace.
set -eu

root=$1
job=$2
size_mib=$3
shift 3

mount --make-rprivate /
mount --bind "$root" "$root"
mount -o remount,bind,ro,nosuid,nodev "$root"
mount -t tmpfs -o mode=755,nosuid,noexec tmpfs "$root/dev"
for name in null zero full random urandom; do
    touch "$root/dev/$name"
    mount --bind "/dev/$name" "$root/dev/$name"
done
mount -t tmpfs -o "mode=1777,nosuid,nodev,size=${size_mib}m" tmpfs "$root/tmp"
mount -t tmpfs -o "mode=755,nosuid,nodev,size=${size_mib}m" tmpfs "$root/workspace"
mount -t proc -o nosuid,nodev,noexec proc "$root/proc"
cp "$job/request.json" "$job/renderer.py" "$root/workspace/"

status=0
chroot "$root" /usr/bin/setpriv --no-new-privs --inh-caps=-all --ambient-caps=-all --bounding-set=-all -- \
    /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/tmp TMPDIR=/tmp LANG=C.UTF-8 \
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /bin/sh -c 'cd /workspace && exec /usr/local/bin/python -I /workspace/renderer.py "$@"' renderer "$@" \
    || status=$?

for name in result.json output.png; do
    if [ -f "$root/workspace/$name" ] && [ ! -L "$root/workspace/$name" ]; then
        cp -P "$root/workspace/$name" "$job/$name"
    fi
done
exit "$status"
