# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

ARG REGISTRY="docker.io"
FROM ${REGISTRY}/library/ubuntu:26.04

USER root

# APT configuration
RUN echo 'Acquire::Retries "10";' > /etc/apt/apt.conf && \
    echo 'APT::Get::Assume-Yes "true";' >> /etc/apt/apt.conf && \
    echo 'APT::Get::Fix-Broken "true";' >> /etc/apt/apt.conf && \
    echo 'APT::Get::no-install-recommends "true";' >> /etc/apt/apt.conf

ENV DEBIAN_FRONTEND="noninteractive" \
    TZ="Europe/London"

RUN apt-get update && \
    apt-get install software-properties-common && \
    add-apt-repository --yes --no-update ppa:git-core/ppa && \
    add-apt-repository --yes --no-update ppa:deadsnakes/ppa && \
    add-apt-repository --yes --no-update ppa:kobuk-team/intel-graphics && \
    apt-get update && \
    apt-get install \
        curl \
        git \
        libze-dev \
        libze1 \
        ca-certificates \
        gpg-agent \
        tzdata \
        # coverage
        lcov \
        # parallel gzip
        pigz \
        # Samples
        clang \
        # Python
        python3-full \
        python3-dev \
        libhdf5-dev \
        # JS API
        xvfb \
        libgtk-3-0 \
        libgbm1 \
        libnss3 \
        # For TF Models tests
        wget \
        # libGL for PyTorch Models tests
        ffmpeg  \
        libsm6  \
        libxext6 \
        libgl1 \
        libglib2.0-0 \
        && \
    rm -rf /var/lib/apt/lists/*

# Install openvino dependencies
ADD scripts/install_dependencies/install_openvino_dependencies.sh /install_openvino_dependencies.sh
RUN chmod +x /install_openvino_dependencies.sh && \
    /install_openvino_dependencies.sh && \
    rm -rf /var/lib/apt/lists/*

# Create a virtual environment for the system Python as Python in Ubuntu 26 complains about installing
# packages into the system Python
RUN python3 -m venv venv
ENV PATH="/venv/bin:$PATH"

# Setup pip
ENV PIP_VERSION="24.0"
RUN python3 -m pip install --no-cache-dir --upgrade pip==${PIP_VERSION}

ENV PIP_INSTALL_PATH=/venv/lib/python3/site-packages
