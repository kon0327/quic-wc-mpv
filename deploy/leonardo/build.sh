#!/bin/bash
# Unprivileged build of the QuIC-WC image: clone of the verified openvla-quic.sif (pinned SHA-256) plus what the
# QuIC-WC pipeline needs and the base lacks: tensorflow-datasets (M4-lite frames) and flash-attn (M4-lite, same
# attention as all local M4-lite results). Run via build.sbatch (lrd_all_serial: internet, no 600 s CPU limit).
# Never overwrites an existing image. Writes images/quic-wc.sif(.sha256) under $Q.
set -euo pipefail
Q=${Q:-$WORK/jkonecny/quic-wc}
BASE=$WORK/jkonecny/openvla-quic-pilot/images/openvla-quic.sif
BASE_SHA=92ef01b8ff4fe9bb1ddb10f2c896937ffe5fe5a4703139dd6983d7d802c2ec45
TFDS=tensorflow-datasets==4.9.3
# tensorflow-metadata pinned to the local, verified env: newer releases need protobuf>=5.26 (runtime_version),
# the base image has protobuf 4.25 under tensorflow-cpu 2.15.
TFMD=tensorflow-metadata==1.17.2
FA_VERSION=2.5.5
cd "$Q"
export SINGULARITY_CACHEDIR=$Q/build/cache SINGULARITY_TMPDIR=$Q/build/tmp
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" images build
exec > >(tee -a build/build.log) 2>&1
date -u
image=$Q/images/quic-wc.sif
[[ ! -e "$image" ]] || { echo "Image already exists: $image"; exit 1; }
echo "$BASE_SHA  $BASE" | sha256sum --check
if [[ ! -f build/sandbox.ready ]]; then
    [[ ! -e build/rootfs ]] || { echo 'Incomplete sandbox; inspect build/rootfs before retrying.' >&2; exit 1; }
    singularity build --sandbox build/rootfs "$BASE"
    touch build/sandbox.ready
fi
singularity exec --cleanenv --no-home --writable --pwd / build/rootfs /bin/bash -eu -o pipefail -c "
    export PATH=/opt/conda/bin:\$PATH PYTHONNOUSERSITE=1
    abi=\$(python -c 'import torch; print(\"TRUE\" if torch._C._GLIBCXX_USE_CXX11_ABI else \"FALSE\")')
    tv=\$(python -c 'import torch; print(\".\".join(torch.__version__.split(\"+\")[0].split(\".\")[:2]))')
    py=\$(python -c 'import sys; print(f\"cp{sys.version_info.major}{sys.version_info.minor}\")')
    wheel=flash_attn-${FA_VERSION}+cu122torch\${tv}cxx11abi\${abi}-\${py}-\${py}-linux_x86_64.whl
    echo \"torch \$tv abi \$abi python \$py -> \$wheel\"
    python -m pip install --no-cache-dir --no-deps \
        https://github.com/Dao-AILab/flash-attention/releases/download/v${FA_VERSION}/\$wheel
    # ninja: declared runtime dependency of flash-attn (skipped by --no-deps above); pip check fails without it.
    python -m pip install --no-cache-dir einops ninja ${TFDS} ${TFMD}
    python -m pip check
    python -c 'import importlib.util as u; assert u.find_spec(\"flash_attn\") and u.find_spec(\"flash_attn_2_cuda\")'
    python -c 'import tensorflow_datasets, tensorflow, transformers, timm, torch, safetensors, prismatic.extern.hf.modeling_prismatic; print(\"imports ok\", torch.__version__, transformers.__version__)'
    python -m pip freeze > /opt/quic-wc-pip-freeze.txt
"
cat > build/rootfs/.singularity.d/env/92-quic-wc.sh <<'ENV'
export PATH=/opt/conda/bin:$PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/tmp/huggingface XDG_CACHE_HOME=/tmp/cache TF_CPP_MIN_LOG_LEVEL=2
ENV
mkdir -p build/rootfs/code build/rootfs/work build/rootfs/models build/rootfs/datasets
printf 'base=%s\nbase_sha256=%s\nadded=flash-attn %s (prebuilt wheel), %s, %s\n' "$BASE" "$BASE_SHA" "$FA_VERSION" "$TFDS" "$TFMD" \
    > build/rootfs/opt/quic-wc-sources.txt
singularity build "$image" build/rootfs
singularity exec --cleanenv --no-home "$image" python -c 'import tensorflow_datasets, transformers; print("image ok")'
sha256sum "$image" > images/quic-wc.sif.sha256
echo 'QUIC-WC IMAGE BUILD PASS'
