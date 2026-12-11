# CI image: every check runs inside this Dockerfile, so CI and a local `docker buildx build` run the
# same steps. The dependencies, isobmff-rs, av1-rs and hevc-rs, are git dependencies pinned by rev
# in public GitHub repos. They are fetched in their own layer from the manifest and lockfile alone,
# so only a change to those fetches again; every later step runs offline.
FROM rust:1.99.1-bookworm AS toolchain
RUN rustup component add rustfmt clippy
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
RUN mkdir src tests && touch src/lib.rs tests/census.rs tests/entry.rs tests/copies.rs && cargo fetch --locked && rm -rf src tests
ENV CARGO_NET_OFFLINE=true

FROM toolchain AS src
COPY . .

# The checks run in the build, so a red check fails the build; a rerun of the same source is a
# BuildKit cache hit. The target dir is a cache mount, shared by every branch: sharing=locked lets
# one build at a time use it, and the touch of the sources before every cargo RUN covers a mount
# that another branch wrote earlier (a cached artifact newer than the copied files would count as
# fresh and cargo would build stale code).
FROM src AS ci
RUN cargo fmt --check
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo clippy --locked --all-targets --all-features -- -D warnings
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo test --locked
# The unit tests again on the scalar SHA-256 kernel.
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && VIDGATE_SIMD=scalar cargo test --locked --lib

# examples/score.rs in release, the crate's side of the oracle.
FROM src AS score
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples -type f -exec touch {} + \
    && cargo build --locked --release --example score && cp target/release/examples/score /usr/local/bin/vidgate-score

# The image tools, pinned: the Debian 12.0 image with apt on the snapshot of the 12.0 release, so
# ffmpeg (5.1.3) and x265 (3.5) never move (tests/oracle/run.sh and the fixtures).
FROM debian:12.0-slim AS fixture-tools
RUN rm -f /etc/apt/sources.list.d/debian.sources \
    && echo 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20230612T000000Z bookworm main' \
        > /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg=7:5.1.3-1 libx265-199=3.5-2+b1 \
    && rm -rf /var/lib/apt/lists/*

# ssimulacra2 from libjxl v0.11.2 (BSD-3-Clause, commit 332feb17d173), the oracle (CI only, never
# linked into the crate). Only that tool is built, static, with highway, brotli and skcms from the
# submodules at the commits libjxl pins; it reads PPM files, so no image library is needed. The
# build is plain x86-64 (no -march), as docs/ssimulacra2.md assumes: Highway picks its AVX2 code
# at run time and the scalar C++ is not contracted to FMA. The build tools come from the same
# Debian snapshot as ffmpeg.
FROM debian:12.0-slim AS ssimulacra2
RUN rm -f /etc/apt/sources.list.d/debian.sources \
    && echo 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20230612T000000Z bookworm main' \
        > /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git clone -q --depth 1 --branch v0.11.2 https://github.com/libjxl/libjxl.git /libjxl \
    && test "$(git -C /libjxl rev-parse HEAD)" = 332feb17d17311c748445f7ee75c4fb55cc38530 \
    && git -C /libjxl submodule update -q --init third_party/highway third_party/brotli third_party/skcms
RUN --network=none cmake -S /libjxl -B /b -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF \
       -DJPEGXL_ENABLE_DEVTOOLS=ON -DJPEGXL_ENABLE_JPEGLI=OFF -DJPEGXL_ENABLE_SJPEG=OFF -DJPEGXL_ENABLE_OPENEXR=OFF \
       -DJPEGXL_ENABLE_BENCHMARK=OFF -DJPEGXL_ENABLE_EXAMPLES=OFF -DJPEGXL_ENABLE_MANPAGES=OFF \
       -DJPEGXL_ENABLE_DOXYGEN=OFF -DJPEGXL_ENABLE_JNI=OFF -DJPEGXL_ENABLE_TCMALLOC=OFF \
       -DJPEGXL_ENABLE_TRANSCODE_JPEG=OFF -DJPEGXL_BUNDLE_LIBPNG=OFF -DJPEGXL_ENABLE_SKCMS=ON \
    && cmake --build /b --target ssimulacra2 -j"$(nproc)" && cp /b/tools/ssimulacra2 /usr/local/bin/ssimulacra2

# The oracle comparison (tests/oracle/run.sh): synthetic pairs scored by libjxl and by the crate.
# The stage never fails on a difference: the report (oracle.txt, status) is the build output
# (target oracle-report), so a cache hit still shows it, and the workflow fails on `status`.
FROM fixture-tools AS oracle
COPY --from=ssimulacra2 /usr/local/bin/ssimulacra2 /usr/local/bin/ssimulacra2
COPY --from=score /usr/local/bin/vidgate-score /usr/local/bin/vidgate-score
COPY tests/oracle/run.sh /work/run.sh
RUN mkdir /report \
    && { sh /work/run.sh /usr/local/bin/vidgate-score /usr/local/bin/ssimulacra2 /work/pairs > /report/oracle.txt; \
         echo $? > /report/status; } \
    && rm -rf /work/pairs

FROM scratch AS oracle-report
COPY --from=oracle /report /

# The fixture recipe of vidcopy-rs (tests/fixtures/make.sh and SHA256SUMS), fetched at a pinned
# commit: a file fetch, not a Cargo dependency. vidgate runs the same script and checks the same
# sums, so there is one recipe.
FROM rust:1.99.1-bookworm AS fixture-recipe
RUN mkdir /recipe \
    && for f in make.sh SHA256SUMS; do \
         curl -fsSL -o "/recipe/$f" \
           "https://raw.githubusercontent.com/dobbo-ca/vidcopy-rs/c9019c194c37cd8e21eb7d895ccd2bd522618b11/tests/fixtures/$f"; \
       done

# The fixtures, made by that script with the tools of the fixture-tools stage and checked against
# its SHA256SUMS.
FROM fixture-tools AS fixtures
COPY --from=fixture-recipe /recipe/ /work/
RUN sh /work/make.sh /fixtures

# Real copies: vidcopy-rs's pipeline tests at a pinned commit encode the fixtures to fragmented
# AV1 MP4 copies and keep every checked copy in /copies. This stage only makes files; vidgate has
# no Cargo dependency on vidcopy-rs.
FROM rust:1.99.1-bookworm AS copies
RUN git clone -q https://github.com/dobbo-ca/vidcopy-rs.git /vidcopy \
    && git -C /vidcopy checkout -q c9019c194c37cd8e21eb7d895ccd2bd522618b11 \
    && test "$(git -C /vidcopy rev-parse HEAD)" = c9019c194c37cd8e21eb7d895ccd2bd522618b11
WORKDIR /vidcopy
RUN cargo fetch --locked
COPY --from=fixtures /fixtures /fixtures
ENV VIDCOPY_FIXTURES=/fixtures VIDCOPY_OUT=/copies
RUN --mount=type=cache,id=vidgate-copies-target,sharing=locked,target=/vidcopy/target \
    find src tests -type f -exec touch {} + \
    && cargo test --release --locked --offline --features fixtures --test pipeline

# The sample census and the sample-entry walk over every fixture and every copy, and the timing
# checks of every copy against its source (tests/census.rs,
# tests/entry.rs, tests/copies.rs).
FROM src AS fixture-tests
COPY --from=fixtures /fixtures /fixtures
COPY --from=copies /copies /copies
ENV VIDGATE_FIXTURES=/fixtures VIDGATE_COPIES=/copies
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + \
    && cargo test --locked --features fixtures --test census --test entry --test copies
