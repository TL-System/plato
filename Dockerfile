# Match the PyTorch CUDA 13.2 series. Its wheels supply the runtime and cuDNN.
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63
LABEL maintainer="Baochun Li"

COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /uvx /usr/local/bin/

# Keep import bytecode off the writable host checkout. User outputs still persist.
# Both the managed interpreter and project environment survive a checkout mount.
ENV UV_PYTHON_INSTALL_DIR=/opt/plato/python \
    UV_PROJECT_ENVIRONMENT=/opt/plato/.venv \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_NO_DEFAULT_GROUPS=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/plato/.venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && uv --no-cache python install 3.13

WORKDIR /root/plato
# The complete retained workspace must exist before the locked editable sync.
COPY . /root/plato/
RUN uv sync --locked --python 3.13 --no-default-groups --no-cache \
    && sha256sum uv.lock > /opt/plato/lock.sha256

ARG PLATO_SOURCE_COMMIT=unknown
LABEL org.opencontainers.image.source="https://github.com/TL-System/plato" \
      org.opencontainers.image.revision="$PLATO_SOURCE_COMMIT"

CMD ["/bin/bash"]
