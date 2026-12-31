# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# EXPERIMENTAL oneAPI 2026.2 build image for the SYCL lane.
#
# Mirrors ov_build/ubuntu_24_04_x64_sycl (which pins
# intel-oneapi-compiler-dpcpp-cpp=2024.2.1-1079, June 2024) with the
# compiler bumped to 2026.2.1 to measure the ~2.5 years of toolchain
# drift documented in #39534 before the default lane is flipped.
# Consumed by .github/workflows/ubuntu_24_sycl_2026.yml only; the
# default SYCL lane is untouched.

ARG REGISTRY="docker.io"
FROM ${REGISTRY}/library/ubuntu:24.04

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
    apt-get update && \
    apt-get install \
        wget \
        curl \
        git \
        ca-certificates \
        gpg-agent \
        tzdata \
        # parallel gzip
        pigz \
        # Pythons \
        python3.11-dev \
        python3.11-venv \
        python3.11-distutils \
        default-jdk \
        && \
    rm -rf /var/lib/apt/lists/*


# Install OneAPI Toolkit — 2026.x experimental lane
RUN wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor | tee /usr/share/keyrings/intel-oneapi-archive-keyring.gpg
RUN echo "deb [signed-by=/usr/share/keyrings/intel-oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main " > /etc/apt/sources.list.d/oneAPI.list

RUN apt-get update && \
    apt-get install \
        intel-oneapi-compiler-dpcpp-cpp=2026.2.1-990 \
        && \
    rm -rf /var/lib/apt/lists/*

# Install build dependencies
ADD install_build_dependencies.sh /install_build_dependencies.sh
RUN chmod +x /install_build_dependencies.sh && \
    bash -e /install_build_dependencies.sh && \
    rm -rf /var/lib/apt/lists/*

# Install Intel offline compiler (OCLOC)
RUN wget -qO - https://repositories.intel.com/gpu/intel-graphics.key | \
        gpg --yes --dearmor \
            --output /usr/share/keyrings/intel-graphics.gpg && \
    echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu noble/lts/2523 unified" \
        > /etc/apt/sources.list.d/intel-gpu-noble.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        intel-ocloc \
        intel-ocloc-dev \
	&& \
    rm -rf /var/lib/apt/lists/*

# Install sscache
ARG SCCACHE_VERSION="v0.7.5"
ENV SCCACHE_HOME="/opt/sccache" \
    SCCACHE_PATH="/opt/sccache/sccache"

RUN mkdir ${SCCACHE_HOME} && cd ${SCCACHE_HOME} && \
    SCCACHE_ARCHIVE="sccache-${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz" && \
    curl -SLO https://github.com/mozilla/sccache/releases/download/${SCCACHE_VERSION}/${SCCACHE_ARCHIVE} && \
    tar -xzf ${SCCACHE_ARCHIVE} --strip-components=1 && rm ${SCCACHE_ARCHIVE}

# Use Python 3.11 as default
# Using venv here 'cause other methods to switch the default Python on Ubuntu break both system and wheels build
RUN python3.11 -m venv venv
ENV PATH="/venv/bin:$SCCACHE_HOME:$PATH"

# Setup pip
ENV PIP_VERSION="24.0"
RUN curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py && \
    python3.11 get-pip.py --no-cache-dir pip==${PIP_VERSION} && \
    rm -f get-pip.py

# Install newer ninja (apt ships 1.10.1 on 22.04 which lacks --quiet)
RUN python3 -m pip install --no-cache-dir ninja==1.13.0

ENV PIP_CACHE_DIR=/mount/caches/pip/linux/${PIP_VERSION}

# OneAPI env — 2026 layout. Only the compiler package is installed in this
# image, so the auxiliary component envs from the 2024.2 image (dpcpp-ct,
# debugger, dpl, mkl) are intentionally omitted.
ENV ONEAPI_ROOT=/opt/intel/oneapi
ENV PKG_CONFIG_PATH=/opt/intel/oneapi/compiler/2026.2/lib/pkgconfig
ENV CMAKE_PREFIX_PATH=/opt/intel/oneapi/compiler/2026.2
ENV CMPLR_ROOT=/opt/intel/oneapi/compiler/2026.2
ENV LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.2/lib
ENV OCL_ICD_FILENAMES=/opt/intel/oneapi/compiler/2026.2/lib/libintelocl.so
ENV LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.2/opt/compiler/lib:/opt/intel/oneapi/compiler/2026.2/lib
ENV PATH=$PATH:/opt/intel/oneapi/compiler/2026.2/bin

# Set Intel DPC++ as a default compiler
ENV CC=icx
ENV CXX=icpx
