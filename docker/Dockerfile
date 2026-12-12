# syntax=docker/dockerfile:1.7
# Pinned CUDA 13.0 development base (linux/amd64 digest resolved 2026-12-11).
FROM nvidia/cuda:13.0.0-devel-ubuntu22.04@sha256:e2643be902109ce09777070c45834c74c76f89a1df84ade6455c0e8013312f3f AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ISAC_ROOT=/workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl git build-essential \
        libatomic1 && \
    add-apt-repository -y ppa:deadsnakes/ppa && apt-get update && \
    apt-get install -y --no-install-recommends python3.12 python3.12-venv \
        python3.12-dev && \
    rm -rf /var/lib/apt/lists/*

RUN python3.12 -m ensurepip --upgrade && python3.12 -m pip install --upgrade \
        pip==25.0.1 setuptools==75.8.0 wheel==0.45.1

COPY locks/requirements.txt /tmp/requirements.txt
RUN python3.12 -m venv /opt/venvs/core && \
    /opt/venvs/core/bin/pip install --no-cache-dir -r /tmp/requirements.txt && \
    /opt/venvs/core/bin/pip check

# Non-editable project install, no runtime installation.
COPY pyproject.toml /build/pyproject.toml
COPY src /build/src
RUN cd /build && /opt/venvs/core/bin/pip install --no-cache-dir --no-deps .

COPY tests /workspace/tests
COPY docker/entrypoint.sh /usr/local/bin/isac-entrypoint
RUN chmod 0755 /usr/local/bin/isac-entrypoint && \
    groupadd -g 1000 isac && useradd -m -u 1000 -g 1000 isac && \
    mkdir -p /workspace/artifacts /workspace/data /workspace/configs && \
    chown -R 1000:1000 /workspace

USER 1000:1000
WORKDIR /workspace
ENV PATH=/opt/venvs/core/bin:$PATH
ENTRYPOINT ["/usr/local/bin/isac-entrypoint"]
CMD ["status"]
