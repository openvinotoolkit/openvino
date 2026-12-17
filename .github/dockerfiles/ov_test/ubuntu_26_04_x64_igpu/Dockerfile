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
        git-lfs \
        ca-certificates \
        gpg-agent \
        tzdata \
        lcov \
        pigz \
        clang \
        python3-full \
        libhdf5-dev \
        xvfb \
        libgtk-3-0 \
        libgbm1 \
        libnss3 \
        wget \
        ffmpeg \
        libsm6 \
        libxext6 \
        libgl1 \
        libglib2.0-0 \
        clinfo \
        libegl-mesa0 \
        libegl1-mesa \
        libgl1-mesa-glx \
        libglapi-mesa \
        libegl1-mesa-dev \
        libgl1-mesa-dev \
        libgl1-mesa-dri \
        libgles2-mesa-dev \
        libglx-mesa0 \
        libxatracker2 \
        mesa-va-drivers \
        mesa-vdpau-drivers \
        mesa-vulkan-drivers \
        va-driver-all && \
    rm -rf /var/lib/apt/lists/*

ADD scripts/install_dependencies/install_openvino_dependencies.sh /install_openvino_dependencies.sh
RUN chmod +x /install_openvino_dependencies.sh && \
    /install_openvino_dependencies.sh -c=core -c=dev -c=gpu -y && \
    rm -rf /var/lib/apt/lists/*

RUN wget https://raw.githubusercontent.com/google/gtest-parallel/master/gtest_parallel.py -O /usr/local/bin/gtest_parallel.py && \
    chmod +x /usr/local/bin/gtest_parallel.py

# Install igpu drivers
RUN wget https://github.com/intel/intel-graphics-compiler/releases/download/v2.42.6/intel-igc-core-2_2.42.6+23070_amd64.deb && \
    wget https://github.com/intel/intel-graphics-compiler/releases/download/v2.42.6/intel-igc-opencl-2_2.42.6+23070_amd64.deb && \
    wget https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/intel-ocloc-dbgsym_26.40.40196.8-0_amd64.ddeb && \
    wget https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/intel-ocloc_26.40.40196.8-0_amd64.deb && \
    wget https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/intel-opencl-icd-dbgsym_26.40.40196.8-0_amd64.ddeb && \
    wget https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/intel-opencl-icd_26.40.40196.8-0_amd64.deb && \
    wget https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/libigdgmm12_22.10.2_amd64.deb && \
    wget https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/libze-intel-gpu1-dbgsym_26.40.40196.8-0_amd64.ddeb && \
    wget https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/libze-intel-gpu1_26.40.40196.8-0_amd64.deb && \
    dpkg -i *.deb *.ddeb && \
    rm -f *.deb *.ddeb

# Create a virtual environment for the system Python as Python in Ubuntu 26 complains about installing
# packages into the system Python
RUN python3 -m venv venv
ENV PATH="/venv/bin:$PATH"

ENV PIP_VERSION="24.0"
RUN python3 -m pip install --no-cache-dir --upgrade pip==${PIP_VERSION}

ENV PIP_INSTALL_PATH=/venv/lib/python3/site-packages
