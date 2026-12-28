FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HOME=/tmp
RUN --mount=type=bind,source=wheels,target=/wheels,ro \
    python -I -m pip --isolated install --no-cache-dir --no-compile --no-index --only-binary=:all: --find-links=/wheels \
    --require-hashes -r /wheels/requirements.lock \
    && python -I -m pip check
RUN --mount=type=bind,source=sdk,target=/sdk,ro \
    python -I -m pip --isolated install --no-cache-dir --no-compile --no-index --only-binary=:all: --find-links=/sdk \
    --require-hashes -r /sdk/requirements.lock \
    && python -I -m pip check \
    && ascendvox doctor "$(cat /sdk/family)" --files --probe
USER 65532:65532
WORKDIR /work
ENTRYPOINT ["ascendvox"]
CMD ["models"]
