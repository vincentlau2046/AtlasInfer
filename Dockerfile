# syntax=docker/dockerfile:1.7
#
# AtlasInfer multi-stage slim OCI container image for NVIDIA Blackwell (sm_120a).
#
#   ./scripts/build-image.sh --tag atlasinfer:0.1.0-sm120a
#   docker build --network=none -t atlasinfer:0.1.0-sm120a .    (offline rebuild once base layers exist)
#   docker build --target unit-test -t atlasinfer:unit-test .   (Gate-0 C++ unit tests without host pollution)

ARG CUDA_VERSION=13.1.2
ARG UBUNTU_VERSION=24.04
ARG APT_MIRROR=mirrors.aliyun.com
ARG TOOLCHAIN_BASE=toolchain
ARG RUNTIME_OS_BASE=runtime-os

# --- toolchain: hermetic CUDA + C++20 builder with pre-verified static media/TLS archives ---
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS toolchain
ARG APT_MIRROR
ARG DEBIAN_FRONTEND=noninteractive
RUN rm -f /etc/apt/sources.list.d/cuda*.list \
    && if [ -n "$APT_MIRROR" ] && [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
         sed -i "s|http://archive.ubuntu.com|http://${APT_MIRROR}|g; s|http://security.ubuntu.com|http://${APT_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; \
       fi \
    && apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates \
        ccache \
        cmake \
        curl \
        file \
        git \
        libzstd-dev \
        make \
        meson \
        nasm \
        ninja-build \
        pkg-config \
        python3 \
        python3-jinja2 \
        rsync \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Pre-stage SHA-256-verified static release tarballs (FFmpeg, dav1d, Mbed TLS) inside toolchain so
# subsequent `build`, `unit-test`, and `--network=none` offline builds never access the internet.
COPY cmake/MediaSources.cmake cmake/FetchMediaSources.cmake /tmp/atlas-media/cmake/
COPY third_party/media-sources* /opt/media-sources/
RUN cmake -DNINFER_MEDIA_SOURCES_DIR=/opt/media-sources -P /tmp/atlas-media/cmake/FetchMediaSources.cmake \
    && rm -rf /tmp/atlas-media

# --- unit-test: Gate-0 C++ unit tests run inside builder container without touching host OS ---
FROM ${TOOLCHAIN_BASE} AS unit-test
ARG ARCHS="120a"
ARG UNIT_TEST_TARGETS="atlas_host_weight_evictor_test"
ARG JOBS=""
ARG NINFER_VERSION=""
ARG NINFER_BUILD_ID=""
WORKDIR /src
COPY . .
RUN --network=none \
    --mount=type=cache,id=atlasinfer-ut-build,target=/ut-build,sharing=locked \
    --mount=type=cache,id=atlasinfer-ccache,target=/ccache \
    export CCACHE_DIR=/ccache CCACHE_MAXSIZE=20G \
           NINFER_TESTS=ON NINFER_MULTICALL=OFF \
           NINFER_MEDIA_SOURCES=/opt/media-sources \
           NINFER_VERSION="$NINFER_VERSION" \
           NINFER_BUILD_ID="$NINFER_BUILD_ID" \
    && if [ -n "$JOBS" ]; then export NINFER_JOBS="$JOBS"; fi \
    && first_arch="${ARCHS%% *}" \
    && rsync --recursive --links --checksum --delete /src/ /ut-build/src/ \
    && NINFER_CUDA_ARCH="$first_arch" NINFER_BUILD_DIR=/ut-build/tree /ut-build/src/scripts/build-native.sh configure \
    && NINFER_BUILD_DIR=/ut-build/tree /ut-build/src/scripts/build-native.sh target $UNIT_TEST_TARGETS \
    && mkdir -p /tmp/cuda-stubs \
    && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cuda-stubs/libcuda.so.1 \
    && export LD_LIBRARY_PATH="/tmp/cuda-stubs:${LD_LIBRARY_PATH:-}" \
    && mkdir -p /dist-tests \
    && for t in $UNIT_TEST_TARGETS; do \
         if [ -x "/ut-build/tree/tests/$t" ]; then bin="/ut-build/tree/tests/$t"; \
         elif [ -x "/ut-build/tree/bin/$t" ]; then bin="/ut-build/tree/bin/$t"; \
         else bin=""; fi; \
         if [ -n "$bin" ]; then \
           cp "$bin" "/dist-tests/$t"; \
           if [ "$t" = "ninfer_tests" ]; then continue; fi; \
           set +e; "$bin"; rc=$?; set -e; \
           if [ "$rc" -ne 0 ] && [ "$rc" -ne 77 ]; then exit "$rc"; fi; \
         else \
           ctest --test-dir /ut-build/tree --output-on-failure -R "^${t}$"; \
         fi; \
       done

# --- build: offline sm_120a compilation & ELF kernel audit --------------------------------------
FROM ${TOOLCHAIN_BASE} AS build
ARG ARCHS="120a"
ARG JOBS=""
ARG NINFER_VERSION=""
ARG NINFER_BUILD_ID=""
WORKDIR /src
COPY . .

RUN --network=none \
    --mount=type=cache,id=atlasinfer-build,target=/build,sharing=locked \
    --mount=type=cache,id=atlasinfer-ccache,target=/ccache \
    export CCACHE_DIR=/ccache CCACHE_MAXSIZE=20G \
           NINFER_TESTS=OFF NINFER_MULTICALL=ON \
           NINFER_MEDIA_SOURCES=/opt/media-sources \
           NINFER_VERSION="$NINFER_VERSION" \
           NINFER_BUILD_ID="$NINFER_BUILD_ID" \
    && if [ -n "$JOBS" ]; then export NINFER_JOBS="$JOBS"; fi \
    && find . -type f \( -path ./Dockerfile -o -path ./scripts/build-native.sh \
        -o -name CMakeLists.txt -o -name '*.cmake' \) -exec sha256sum {} + > /build/configuration \
    && dpkg-query -W >> /build/configuration \
    && LC_ALL=C sort -o /build/configuration /build/configuration \
    && rsync --recursive --links --checksum --delete /src/ /build/src/ \
    && mkdir -p /dist \
    && for arch in $ARCHS; do \
         build_dir="/build/$( { cat /build/configuration; echo "arch $arch"; } | sha256sum | cut -d ' ' -f 1)" \
         && NINFER_CUDA_ARCH="$arch" NINFER_BUILD_DIR="$build_dir" /build/src/scripts/build-native.sh configure \
         && NINFER_BUILD_DIR="$build_dir" /build/src/scripts/build-native.sh target ninfer-multicall \
         && /usr/local/cuda/bin/cuobjdump --list-elf "$build_dir/apps/ninfer-multicall" > "/dist/kernel_audit_sm${arch}.txt" \
         && grep -q "sm_${arch}" "/dist/kernel_audit_sm${arch}.txt" \
         && /build/src/docker/stage-dist.sh "$build_dir" "$arch" /dist || exit 1; \
       done \
    && mkdir -p /dist/cuda-lib \
    && cp -a /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so* \
             /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so* \
             /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so* \
             /dist/cuda-lib/ \
    && ccache --show-stats

# --- runtime-os: cached minimal Ubuntu OS packages (zero forward-compat CUDA bloat) -------------
FROM ubuntu:${UBUNTU_VERSION} AS runtime-os
ARG APT_MIRROR
ARG DEBIAN_FRONTEND=noninteractive
RUN if [ -n "$APT_MIRROR" ] && [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
      sed -i "s|http://archive.ubuntu.com|http://${APT_MIRROR}|g; s|http://security.ubuntu.com|http://${APT_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; \
    fi \
    && apt-get update \
    && apt-get install --yes --no-install-recommends \
        aria2 \
        ca-certificates \
        curl \
        libstdc++6 \
        libzstd1 \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

# --- runtime: slim OCI production image (< 2.2 GB, non-root UID safe, GeForce P0 profile) -------
FROM ${RUNTIME_OS_BASE} AS runtime
COPY --from=build --chmod=0755 /dist/cuda-lib/ /usr/local/lib/atlasinfer-cuda/
RUN printf '/usr/local/lib/atlasinfer-cuda\n' > /etc/ld.so.conf.d/atlasinfer-cuda.conf \
    && ldconfig

COPY --from=build --chmod=0755 /dist/bin/ /opt/atlasinfer/
COPY --from=build /dist/kernel_audit_*.txt /opt/atlasinfer/
COPY ORIGIN.json NOTICE LICENSE /opt/atlasinfer/
RUN ln -s /opt/atlasinfer /opt/ninfer \
    && for build in /opt/atlasinfer/sm* /opt/atlasinfer/multi; do \
         [ -d "$build" ] || continue; \
         ln -sf ninfer-multicall "$build/atlasinfer-multicall"; \
         for name in \
             atlasinfer atlasinfer-serve atlasinfer-calibrate atlasinfer-perplexity atlasinfer-ngram-profile \
             ninfer ninfer-serve ninfer-calibrate ninfer-perplexity ninfer-ngram-profile; do \
           ln -sf ninfer-multicall "$build/$name"; \
         done; \
       done

COPY scripts/run.sh scripts/download-model.sh /opt/atlasinfer/
COPY configs/ /opt/atlasinfer/configs/
COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/atlasinfer-entrypoint
RUN ln -sf /usr/local/bin/atlasinfer-entrypoint /usr/local/bin/ninfer-entrypoint \
    && mkdir -p /models /grafts /cache \
    && chmod 0777 /cache

# Unlock P0 full-speed memory clocks for consumer GeForce Blackwell cards (RTX 5090 / 5090 D).
COPY scripts/nvidia-application-profile.json /etc/nvidia/nvidia-application-profiles-rc.d/50-atlasinfer

ENV HOME=/tmp \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_REQUIRE_CUDA="cuda>=13.0" \
    NINFER_MODEL_DIR=/models \
    NINFER_DEVICE_PROFILES=/cache/device-profiles.json \
    NINFER_HOST=0.0.0.0 \
    NINFER_PORT=8080 \
    ATLASINFER_ADMIN_HOST=0.0.0.0 \
    ATLASINFER_ADMIN_PORT=8081

VOLUME ["/models", "/grafts", "/cache"]
WORKDIR /models
EXPOSE 8080 8081
STOPSIGNAL SIGTERM
ENTRYPOINT ["atlasinfer-entrypoint"]
CMD ["atlasinfer-serve", "--help"]
