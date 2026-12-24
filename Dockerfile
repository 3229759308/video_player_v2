# syntax=docker/dockerfile:1.7
# Video Player v2: Reproducible Debian 12 (bookworm) development & execution environment.
# Supports CPU + OpenVINO 2025.2 by default, and optional NVIDIA CUDA via ENABLE_CUDA=1.

ARG BASE_IMAGE=python:3.11-slim-bookworm
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG TZ=Asia/Shanghai
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000
ARG ENABLE_CUDA=0

ENV TZ=${TZ} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    QT_XKB_CONFIG_ROOT=/usr/share/X11/xkb

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    tzdata \
    sudo \
    libgl1 \
    libegl1 \
    libglib2.0-0 \
    libgomp1 \
    libdbus-1-3 \
    libfontconfig1 \
    libxkbcommon0 \
    libxkbcommon-x11-0 \
    libxcb1 \
    libxcb-cursor0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-shape0 \
    libxcb-xfixes0 \
    libxcb-xinerama0 \
    libxcb-xkb1 \
    libxrender1 \
    libxi6 \
    libsm6 \
    libice6 \
    xkb-data \
    fonts-noto-cjk \
    xvfb \
    && ln -snf /usr/share/zoneinfo/${TZ} /etc/localtime \
    && echo ${TZ} > /etc/timezone \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid "${USER_GID}" "${USERNAME}" || true \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" -m -s /bin/bash "${USERNAME}" || true \
    && echo "${USERNAME} ALL=(ALL:ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && mkdir -p /workspace /data /models /home/${USERNAME}/.config /home/${USERNAME}/.local/state \
    && chown -R "${USER_UID}:${USER_GID}" /workspace /home/${USERNAME}

WORKDIR /workspace

COPY docker/requirements-core.lock.txt /tmp/requirements-core.lock.txt
COPY docker/requirements-runtime.lock.txt /tmp/requirements-runtime.lock.txt
COPY docker/requirements-cuda.lock.txt /tmp/requirements-cuda.lock.txt
COPY docker/requirements-dev.lock.txt /tmp/requirements-dev.lock.txt

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

RUN --mount=type=cache,target=/root/.cache/pip \
    export PIP_INDEX_URL="${PIP_INDEX_URL}"; \
    case "${PIP_INDEX_URL}" in \
        *tsinghua.edu.cn*|*aliyun.com*|*ustc.edu.cn*) \
            unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy ;; \
    esac; \
    if [ "${ENABLE_CUDA}" = "1" ]; then \
        pip install --retries 5 --timeout 120 \
            -r /tmp/requirements-core.lock.txt \
            -r /tmp/requirements-cuda.lock.txt \
            -r /tmp/requirements-dev.lock.txt \
        && find /usr/local/lib/python3.11/site-packages/nvidia -type d -name lib 2>/dev/null \
            > /etc/ld.so.conf.d/nvidia-pip.conf \
        && ldconfig; \
    else \
        pip install --retries 5 --timeout 120 \
            -r /tmp/requirements-core.lock.txt \
            -r /tmp/requirements-runtime.lock.txt \
            -r /tmp/requirements-dev.lock.txt; \
    fi \
    && rm -f /tmp/requirements-*.lock.txt

COPY --chown=${USER_UID}:${USER_GID} pyproject.toml README.md /workspace/
COPY --chown=${USER_UID}:${USER_GID} src /workspace/src
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e /workspace

USER ${USERNAME}
CMD ["bash"]
