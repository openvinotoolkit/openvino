ARG REGISTRY="docker.io"
FROM ${REGISTRY}/nvidia/cuda:13.4.3-cudnn-devel-ubuntu26.04

USER root

RUN echo 'Acquire::Retries "10";' > /etc/apt/apt.conf && \
    echo 'APT::Get::Assume-Yes "true";' >> /etc/apt/apt.conf && \
    echo 'APT::Get::Fix-Broken "true";' >> /etc/apt/apt.conf && \
    echo 'APT::Get::no-install-recommends "true";' >> /etc/apt/apt.conf

ENV DEBIAN_FRONTEND="noninteractive" \
    TZ="Europe/London"

RUN apt-get update && \
    apt-get install \
    curl \
    wget \
    git \
    gpg-agent \
    software-properties-common \
    tzdata \
    pigz \
    python3-dev \
    python3-venv \
    python3-pip \
    python3-full \
    default-jdk \
    && \
    rm -rf /var/lib/apt/lists/*

ADD install_build_dependencies.sh /install_build_dependencies.sh
RUN chmod +x /install_build_dependencies.sh && \
    bash -e /install_build_dependencies.sh && \
    rm -rf /var/lib/apt/lists/*

RUN wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && \
    rm cuda-keyring_1.1-1_all.deb && \
    apt-get update && \
    apt-get install \
    libcutensor2-cuda-13=2.8.1.0-1 \
    libcutensor2-dev-cuda-13=2.8.1.0-1 && \
    rm -rf /var/lib/apt/lists/*

ARG SCCACHE_VERSION="v0.18.0"
ENV SCCACHE_HOME="/opt/sccache" \
    SCCACHE_PATH="/opt/sccache/sccache"

RUN mkdir ${SCCACHE_HOME} && cd ${SCCACHE_HOME} && \
    SCCACHE_ARCHIVE="sccache-${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz" && \
    curl -SLO https://github.com/mozilla/sccache/releases/download/${SCCACHE_VERSION}/${SCCACHE_ARCHIVE} && \
    tar -xzf ${SCCACHE_ARCHIVE} --strip-components=1 && rm ${SCCACHE_ARCHIVE}

RUN python3 -m venv /venv
ENV PATH="/venv/bin:$SCCACHE_HOME:$PATH"

RUN python3 -m pip install --no-cache-dir pip==24.0 ninja==1.13.0