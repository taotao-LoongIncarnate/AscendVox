FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann@sha256:5f3e719edaf03382efb679a7917f921108ed8cf1f8cf749b9d2bd8823fa61e58 AS cann
FROM cann AS deps
WORKDIR /build
COPY requirements.lock wheels.sha256 ./
COPY wheels/ wheels/
RUN test "$(uname -m)" = aarch64 && \
    sha256sum --strict --quiet -c wheels.sha256 && \
    python3.11 -I -B -m pip --isolated install --no-index --find-links=/build/wheels \
      --disable-pip-version-check --no-cache-dir --no-compile --ignore-installed \
      --require-hashes --only-binary=:all: --target=/opt/ascendvox/site -r requirements.lock

FROM cann AS runtime
WORKDIR /opt/ascendvox
ENV LANG=C.UTF-8 PYTHONUTF8=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
COPY --from=deps /opt/ascendvox/site/ site/
COPY entrypoint.sh runtime.sha256 ./
COPY licenses/ licenses/
COPY app/ app/
RUN chmod -R a+rX entrypoint.sh runtime.sha256 licenses app && \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 bash ./entrypoint.sh --help && \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=/opt/ascendvox/site \
    python3.11 -B -c 'import torch, torchaudio, numpy, onnxruntime, soundfile, inflect, yaml, tokenizers, safetensors'
STOPSIGNAL SIGTERM
ENTRYPOINT ["/bin/bash", "/opt/ascendvox/entrypoint.sh"]
CMD ["--help"]
