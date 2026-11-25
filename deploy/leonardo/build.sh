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
# dlimp: imported by external/openvla prismatic.vla (ActionTokenizer import chain); same commit as the local env.
DLIMP_COMMIT=040105d256bd28866cc6620621a3d5f7b6b91b46
# tensorflow-graphics: imported at module level by prismatic.vla (oxe droid_utils). dlimp and tensorflow-graphics
# declare the distribution `tensorflow`, the base image has the same TF as `tensorflow-cpu` 2.15.0: installing them
# with dependencies pulls tensorflow 2.19 + keras 3 (build 65233950). So they go in with --no-deps, their other
# dependencies explicitly at the local env versions (networkx 3.1 is in the base), and GUARD repeats the image
# versions of the TF stack, numpy, torch and protobuf so that pip cannot change them.
NODEPS="https://github.com/moojink/dlimp_openvla/archive/${DLIMP_COMMIT}.zip tensorflow-graphics==2021.12.3 tensorflow-addons==0.23.0"
TFG_DEPS='typeguard==2.13.3 scipy==1.15.3 trimesh==4.12.2 OpenEXR==3.4.13 matplotlib==3.10.9'
GUARD='tensorflow-cpu==2.15.0 keras==2.15.0 ml-dtypes==0.2.0 tensorboard==2.15.2 numpy==1.26.3 torch==2.2.0 protobuf==4.21.12'
# pip check may report only this (tensorflow-cpu provides the module; its version is asserted below):
PIPCHECK_OK='^(dlimp|tensorflow-graphics) [^ ]+ requires tensorflow, which is not installed\.$'
cd "$Q"
export SINGULARITY_CACHEDIR=$Q/build/cache SINGULARITY_TMPDIR=$Q/build/tmp
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" images build
exec > >(tee -a build/build.log) 2>&1
date -u
image=$Q/images/quic-wc.sif
[[ ! -e "$image" ]] || { echo "Image already exists: $image"; exit 1; }
echo "$BASE_SHA  $BASE" | sha256sum --check
# Always a fresh sandbox from the pinned base: a failed pip step must not leak into the next build (65233950).
rootfs=build/rootfs-${SLURM_JOB_ID:-$$}
[[ ! -e "$rootfs" ]] || { echo "Sandbox $rootfs exists" >&2; exit 1; }
singularity build --sandbox "$rootfs" "$BASE"
singularity exec --cleanenv --no-home --writable --pwd / "$rootfs" /bin/bash -eu -o pipefail -c "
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
    python -m pip install --no-cache-dir --no-deps ${NODEPS}
    python -m pip install --no-cache-dir ${TFG_DEPS} ${GUARD}
    python -m pip check > /tmp/pipcheck.txt || true
    cat /tmp/pipcheck.txt
    { grep -vE '${PIPCHECK_OK}' /tmp/pipcheck.txt | grep -v '^No broken requirements found.\$' || true; } > /tmp/pipbad.txt
    if [[ -s /tmp/pipbad.txt ]]; then echo 'pip check: unexpected problems' >&2; exit 1; fi
    python -c 'import tensorflow as tf, keras; assert tf.__version__ == \"2.15.0\" and keras.__version__.startswith(\"2.15\"), (tf.__version__, keras.__version__)'
    python -c 'import importlib.util as u; assert u.find_spec(\"flash_attn\") and u.find_spec(\"flash_attn_2_cuda\")'
    python -c 'import dlimp, tensorflow_graphics.geometry.transformation, tensorflow_datasets, tensorflow, transformers, timm, torch, safetensors, prismatic.extern.hf.modeling_prismatic; print(\"imports ok\", torch.__version__, transformers.__version__)'
    python -m pip freeze > /opt/quic-wc-pip-freeze.txt
"
cat > "$rootfs/.singularity.d/env/92-quic-wc.sh" <<'ENV'
export PATH=/opt/conda/bin:$PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/tmp/huggingface XDG_CACHE_HOME=/tmp/cache TF_CPP_MIN_LOG_LEVEL=2
ENV
mkdir -p "$rootfs"/{code,work,models,datasets}
printf 'base=%s\nbase_sha256=%s\nadded=flash-attn %s (prebuilt wheel), %s, %s, dlimp_openvla@%s, %s\n' "$BASE" "$BASE_SHA" "$FA_VERSION" "$TFDS" "$TFMD" "$DLIMP_COMMIT" "$NODEPS $TFG_DEPS" \
    > "$rootfs/opt/quic-wc-sources.txt"
singularity build "$image" "$rootfs"
singularity exec --cleanenv --no-home "$image" python -c 'import dlimp, tensorflow_datasets, transformers; print("image ok")'
sha256sum "$image" > images/quic-wc.sif.sha256
chmod -R u+w "$rootfs" && rm -rf "$rootfs"
echo 'QUIC-WC IMAGE BUILD PASS'
