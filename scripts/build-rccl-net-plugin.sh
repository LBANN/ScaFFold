#!/bin/bash
# Build the aws-ofi-nccl RCCL network plugin (librccl-net.so) against the
# currently loaded rocm module. The prebuilt plugin under
# /collab/usr/global/tools/rccl/... only exists for rocm-7.14.
#
# Usage: scripts/build-rccl-net-plugin.sh [install_prefix]
# Then, in the job script:
#   export NCCL_NET_PLUGIN=<install_prefix>/lib/librccl-net.so
set -euo pipefail

ml cce/21.0.4 cray-mpich/9.1.0 rocm/10.2

# Same commit as the prebuilt rocm-7.14 plugin ("aws-ofi-nccl git-e6c4eb1")
AWS_OFI_NCCL_COMMIT=e6c4eb1
LIBFABRIC=/opt/cray/libfabric/2.1   # what the prebuilt plugin links against

PREFIX=${1:-$(pwd)/.rccl-net-plugin/rocm-${ROCM_PATH##*-}}
SRC=$(pwd)/.rccl-net-plugin/aws-ofi-nccl

if [ ! -d "$SRC" ]; then
    git clone https://github.com/aws/aws-ofi-nccl.git "$SRC"
fi
cd "$SRC"
git checkout "$AWS_OFI_NCCL_COMMIT"

./autogen.sh
rm -rf build && mkdir -p build && cd build
../configure --prefix="$PREFIX" \
    --with-rocm="$ROCM_PATH" \
    --with-libfabric="$LIBFABRIC"
make -j16
make install

ls -l "$PREFIX/lib/librccl-net.so"
