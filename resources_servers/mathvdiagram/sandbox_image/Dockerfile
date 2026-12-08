# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Renderer image for mathvdiagram: full TeX Live 2022 (Debian bookworm), Poppler, Cairo and the MathVDiagram authors'
# Python libraries minus torch. The server does not run containers: it runs renderer.py in Linux namespaces over this
# image unpacked to a directory (see README.md). build_enroot.sh builds the same image on a host without Docker.
#
#   docker build -t mathvdiagram-render:1 -f resources_servers/mathvdiagram/sandbox_image/Dockerfile \
#       resources_servers/mathvdiagram
FROM docker.io/library/python:3.13-slim-bookworm@sha256:1cbf5090b131eace73aff87e4e5d3d27900ee5ffbe8d61fa2ede4bd6e231c7cf

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        texlive-full=2022.20230122-3 poppler-utils=22.12.0-2+deb12u3 libcairo2=1.16.0-7 \
        fonts-dejavu-core=2.37-6 fonts-liberation2=2.1.5-1 util-linux=2.38.1-5+deb12u3 \
    && rm -rf /var/lib/apt/lists/*

COPY sandbox_image/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.txt && python -m pip check \
    && rm /tmp/requirements.txt && mkdir -p /workspace

# The build fails here unless every compiler renders a known-good answer.
COPY renderer.py /tmp/renderer.py
RUN cd /tmp && python -I /tmp/renderer.py --check && rm /tmp/renderer.py
