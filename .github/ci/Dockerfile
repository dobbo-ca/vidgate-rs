# CI image: every check runs inside this Dockerfile, so CI and a local `docker buildx build` run the
# same steps. The dependencies, isobmff-rs, av1-rs, hevc-rs, h264-rs, yuvscale-rs and dovi-rs, are git
# dependencies pinned by rev in public GitHub repos (yuvscale-rs brings rayon from crates.io,
# pinned by the lockfile). They are fetched in their own layer from the manifest and lockfile
# alone, so only a change to those fetches again; every later step runs offline.
# The base images are the Docker Official Images, by digest, from mirror.gcr.io, a cache of Docker
# Hub: CI does not pull them from Docker Hub.
FROM mirror.gcr.io/library/rust:1.99.1-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS toolchain
WORKDIR /src
# No rust:1.101.0-bookworm image is published yet, so rustup installs the channel and components
# of rust-toolchain.toml into the 1.99.1 image.
COPY rust-toolchain.toml ./
RUN rustup toolchain install
COPY Cargo.toml Cargo.lock ./
RUN mkdir src tests && touch src/lib.rs tests/census.rs tests/entry.rs tests/copies.rs && cargo fetch --locked && rm -rf src tests
ENV CARGO_NET_OFFLINE=true

FROM toolchain AS src
COPY src/ src/
COPY examples/ examples/
COPY tests/ tests/

# The checks run in the build, so a red check fails the build; a rerun of the same source is a
# BuildKit cache hit. The target dir is a cache mount, shared by every branch: sharing=locked lets
# one build at a time use it, and the touch of the sources before every cargo RUN covers a mount
# that another branch wrote earlier (a cached artifact newer than the copied files would count as
# fresh and cargo would build stale code).
FROM src AS ci
RUN cargo fmt --check && cargo fmt --check --manifest-path tests/fuzz/Cargo.toml
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo clippy --locked --all-targets --all-features -- -D warnings
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo test --locked -- --skip decode_peak
# The peak heap of the copy decode, skipped above, with its output shown: the log carries the peak,
# the part and the spare (tests/decode_peak.rs). The target dir builds the dev profile, where av1 is
# optimised ([profile.dev.package.av1]).
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo test --locked --test decode_peak -- --nocapture --test-threads=1
# The unit tests again on the scalar kernels (SHA-256 and SSIMULACRA2).
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && VIDGATE_SIMD=scalar cargo test --locked --lib

# examples/score.rs in release, the crate's side of the oracle.
FROM src AS score
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples -type f -exec touch {} + \
    && cargo build --locked --release --example score && cp target/release/examples/score /usr/local/bin/vidgate-score

# dovi_tool 2.3.4 (MIT, tag commit 614c816b6446) from the GitHub release, the static musl build
# for the build architecture, checked by SHA-256. CI only: it makes the Dolby Vision fixtures and is
# never linked into the crate. The binary is found by name, at the tarball root or in a directory.
# The same stage as vidcopy-rs's, on the same Rust image by digest.
FROM mirror.gcr.io/library/rust:1.99.1-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS dovi-tool
ARG TARGETARCH
RUN set -eu; \
    case "$TARGETARCH" in \
      amd64) arch=x86_64; sha=1844258e13c26607b32224bf1fa82b595d3b35949f5467405fda560daad32b3f ;; \
      arm64) arch=aarch64; sha=b4f22a7db56954efe4ed8d02276d0f991799e84602f3584711be6c9df950cb15 ;; \
      *) echo "unsupported architecture: $TARGETARCH" >&2; exit 1 ;; \
    esac; \
    name="dovi_tool-2.3.4-$arch-unknown-linux-musl.tar.gz"; \
    curl -fsSL -o "/tmp/$name" "https://github.com/quietvoid/dovi_tool/releases/download/2.3.4/$name"; \
    echo "$sha  /tmp/$name" | sha256sum -c -; \
    mkdir /tmp/dt && tar -xzf "/tmp/$name" -C /tmp/dt; \
    bin=$(find /tmp/dt -type f -name dovi_tool | head -n 1); \
    [ -n "$bin" ]; \
    install -m 0755 "$bin" /usr/local/bin/dovi_tool; \
    dovi_tool --version

# The image tools, pinned: the Debian 12.0 image with apt on the snapshot of the 12.0 release, so
# ffmpeg (5.1.3) and x265 (3.5) never move (tests/oracle/run.sh and the fixtures), and dovi_tool
# 2.3.4 (the Dolby Vision fixtures of the recipe below).
FROM mirror.gcr.io/library/debian:12.0-slim@sha256:9bd077d2f77c754f4f7f5ee9e6ded9ff1dff92c6dce877754da21b917c122c77 AS fixture-tools
RUN rm -f /etc/apt/sources.list.d/debian.sources \
    && echo 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20230612T000000Z bookworm main' \
        > /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg=7:5.1.3-1 libx265-199=3.5-2+b1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=dovi-tool /usr/local/bin/dovi_tool /usr/local/bin/dovi_tool

# ssimulacra2 from libjxl v0.11.2 (BSD-3-Clause, commit 332feb17d173), the oracle (CI only, never
# linked into the crate). Only that tool is built, static, with highway, brotli and skcms from the
# submodules at the commits libjxl pins; it reads PPM files, so no image library is needed. The
# build is plain x86-64 (no -march), as docs/ssimulacra2.md assumes: Highway picks its AVX2 code
# at run time and the scalar C++ is not contracted to FMA. The build tools come from the same
# Debian snapshot as ffmpeg.
FROM mirror.gcr.io/library/debian:12.0-slim@sha256:9bd077d2f77c754f4f7f5ee9e6ded9ff1dff92c6dce877754da21b917c122c77 AS ssimulacra2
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
FROM mirror.gcr.io/library/rust:1.99.1-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS fixture-recipe
RUN mkdir /recipe \
    && for f in make.sh SHA256SUMS; do \
         curl -fsSL --retry 6 --retry-all-errors --retry-delay 5 -o "/recipe/$f" \
           "https://raw.githubusercontent.com/dobbo-ca/vidcopy-rs/5e8fd061ed03101a783d5217856e3e0f157c39d1/tests/fixtures/$f"; \
       done

# The fixtures, made by that script with the tools of the fixture-tools stage and checked against
# its SHA256SUMS.
FROM fixture-tools AS fixtures
COPY --from=fixture-recipe /recipe/ /work/
RUN sh /work/make.sh /fixtures
# One fixture that the recipe does not make (tests/copies.rs, h264_refusals): H.264 with
# frame_mbs_only_flag 0, no MBAFF and every picture a frame (x264 fake-interlaced), with the size
# of h264_slices.mov. Its test needs only the refusal, so no sum is pinned.
RUN ffmpeg -nostdin -hide_banner -loglevel error -f lavfi -i testsrc2=size=320x180:rate=30 \
      -frames:v 3 -pix_fmt yuv420p -c:v libx264 -preset fast -color_primaries bt709 -color_trc bt709 \
      -colorspace bt709 -color_range tv -x264-params colorprim=bt709:transfer=bt709:colormatrix=bt709:fake-interlaced=1 \
      -f mov /fixtures/h264_fi.mov

# Real copies: vidcopy-rs's pipeline tests at a pinned commit encode the fixtures to fragmented
# AV1 MP4 copies (Dolby Vision 8.4 sources to AV1 Dolby Vision 10.4 included) and keep every
# checked copy in /copies. This stage only makes files; vidgate has
# no Cargo dependency on vidcopy-rs. The skipped tests write no copy, and vidcopy-rs's own CI runs
# them: check the list again when the pin moves.
FROM mirror.gcr.io/library/rust:1.99.1-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS copies
RUN git clone -q https://github.com/dobbo-ca/vidcopy-rs.git /vidcopy \
    && git -C /vidcopy checkout -q 5e8fd061ed03101a783d5217856e3e0f157c39d1 \
    && test "$(git -C /vidcopy rev-parse HEAD)" = 5e8fd061ed03101a783d5217856e3e0f157c39d1
WORKDIR /vidcopy
RUN cargo fetch --locked
COPY --from=fixtures /fixtures /fixtures
ENV VIDCOPY_FIXTURES=/fixtures VIDCOPY_OUT=/copies
RUN --mount=type=cache,id=vidgate-copies-target,sharing=locked,target=/vidcopy/target \
    find src tests -type f -exec touch {} + \
    && cargo test --release --locked --offline --features fixtures --test pipeline -- --skip encode_with_knobs --skip key_frame_at_every_fragment_start --skip peak_heap_does_not_grow_with_length --skip pre_check_inputs --skip keep_original_under_20_percent --skip copy_reports_its_bytes --skip encode_share_at_2184x1080

# dav1d's output for every copy (tests/copies.rs, copies_match_dav1d): ffmpeg 5.1.3 decodes with
# libdav1d, film grain off, to raw planar 4:2:0 in the pixel format of the stream (yuv420p for 8
# bits, yuv420p10le for 10 bits; no -pix_fmt, so no conversion), every frame kept (no edit list,
# no frame rate change). One /dav1d/<copy>.yuv for each copy.
FROM fixture-tools AS dav1d
COPY --from=copies /copies /copies
RUN ffmpeg -hide_banner -decoders | grep -q libdav1d \
    && mkdir /dav1d \
    && for f in /copies/*.av1.mp4; do \
         ffmpeg -nostdin -hide_banner -loglevel error -y -ignore_editlist 1 -c:v libdav1d \
           -export_side_data film_grain -i "$f" -an -sn -fps_mode passthrough -f rawvideo \
           "/dav1d/$(basename "$f").yuv" || exit 1; \
       done \
    && ls -l /dav1d

# The source hash fixtures (docs/testing.md, Reference source side): md5sum's digests of the
# inputs of the MD5 test, and two HEVC movies of 204x64 and 204x116, which x265 codes with a
# conformance window, with its CRC and checksum picture hash SEI (the fixtures above carry MD5).
# The CRC movie is one row of 64x64 CTUs (below 64 rows ffmpeg sets smaller CTUs): x265 3.5
# starts the chroma CRC again at every CTU row (FrameEncoder::initDecodedPictureHashSEI), so its
# CRC of a taller picture is wrong. The tests compare the crate's hash with what coreutils and
# x265 wrote, so no sum of these files is pinned.
FROM fixture-tools AS hash-fixtures
RUN mkdir /hash && cd /hash \
    && a=abcdefghijklmnopqrstuvwxyz \
    && for n in 55 56 63 64 119 120; do \
         printf '%s' "$a$a$a$a$a" | head -c "$n" | md5sum | sed "s/ .*//; s/^/$n /"; \
       done > md5sum.txt \
    && cat md5sum.txt \
    && ff='ffmpeg -nostdin -hide_banner -loglevel error -y' \
    && mux='-fflags +bitexact -flags:v +bitexact -map_metadata -1 -tag:v hvc1 -f mov' \
    && col='-color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv' \
    && x='pools=none:frame-threads=1:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited' \
    && $ff -f lavfi -i testsrc2=size=204x64:rate=30 -frames:v 8 -pix_fmt yuv420p \
         -c:v libx265 -preset fast $col -x265-params "$x:hash=2" $mux crop_crc.mov \
    && $ff -f lavfi -i testsrc2=size=204x116:rate=60 -frames:v 12 -pix_fmt yuv420p10le \
         -c:v libx265 -preset fast $col -x265-params "$x:hash=3:bframes=3" $mux crop_sum.mov

# The colour conversion fixtures (docs/testing.md, Colour conversion): raw 4:2:0 frames of 8 and
# 10 bits, and ffmpeg zscale's conversion of each to 16-bit sRGB-encoded RGB for every case of
# tests/oracle/colour.sh, whose comment says why its graph is the crate's conversion.
FROM fixture-tools AS colour-fixtures
COPY tests/oracle/colour.sh /work/colour.sh
RUN sh /work/colour.sh /colour

# H.265 conformance streams with a decoded picture hash SEI on every picture (tests/conformance.txt:
# set, name, size and SHA-256, from hevc-rs's tests/parity/corpus.toml), unpacked to one directory
# per stream. The server may refuse curl's default user agent and answers a burst of requests with
# short error pages, so a short or failed fetch is retried after a growing pause.
FROM mirror.gcr.io/library/debian:12.0-slim@sha256:9bd077d2f77c754f4f7f5ee9e6ded9ff1dff92c6dce877754da21b917c122c77 AS conformance
RUN rm -f /etc/apt/sources.list.d/debian.sources \
    && echo 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20230612T000000Z bookworm main' \
        > /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/*
COPY tests/conformance.txt /conformance.txt
RUN ua='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36' \
    && base=https://www.itu.int/wftp3/av-arch/jctvc-site/bitstream_exchange/draft_conformance \
    && mkdir /zip /conformance \
    && while read -r set name size sum; do \
         try=0; \
         while [ "$(stat -c %s "/zip/$name.zip" 2>/dev/null || echo 0)" != "$size" ]; do \
           [ "$try" -lt 6 ] || { echo "$name: fetch failed" >&2; exit 1; }; \
           sleep $((try * 30)); \
           try=$((try + 1)); \
           curl -fsSL --retry 3 -A "$ua" -o "/zip/$name.zip" "$base/$set/$name.zip" || rm -f "/zip/$name.zip"; \
         done; \
         echo "$sum  /zip/$name.zip" | sha256sum -c --quiet - || exit 1; \
         unzip -q -j -o -C "/zip/$name.zip" '*.bit' '*.bin' '*.hevc' '*.265' -d "/conformance/$name" || true; \
         [ -n "$(ls "/conformance/$name")" ] || { echo "$name: no bitstream" >&2; exit 1; }; \
       done < /conformance.txt \
    && rm -rf /zip \
    && find /conformance -type f | sort

# The sample census and the sample-entry walk over every fixture and every copy, the timing
# checks and the record with the reference path of every copy against its source
# (tests/census.rs, tests/entry.rs, tests/copies.rs), the source side of the reference path and
# MD5 over the fixtures, the hash fixtures and the conformance streams, the colour conversion
# against zscale, and the reference path over changed copies and its cost (the `fixture_` tests
# of src/reference.rs, src/md5.rs and src/colour.rs), the SSIMULACRA2 cost (alone, one test
# thread) and every copy against dav1d.
# The tests run in release: the reference path scores every copy with SSIMULACRA2, which is
# slow unoptimised.
FROM src AS fixture-tests
COPY --from=fixtures /fixtures /fixtures
COPY --from=copies /copies /copies
COPY --from=hash-fixtures /hash /hash
COPY --from=conformance /conformance /conformance
COPY --from=colour-fixtures /colour /colour
COPY --from=dav1d /dav1d /dav1d
ENV VIDGATE_FIXTURES=/fixtures VIDGATE_COPIES=/copies VIDGATE_HASH=/hash VIDGATE_CONFORMANCE=/conformance \
    VIDGATE_COLOUR=/colour VIDGATE_DAV1D=/dav1d
RUN --mount=type=cache,id=vidgate-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + \
    && cargo test --release --locked --features fixtures --test census --test entry --test copies -- --show-output \
    && cargo test --release --locked --features fixtures --lib fixture_ -- --show-output --skip fixture_ssimulacra2_cost \
    && nproc && { lscpu | grep -E 'Model name|Thread|Core' || true; } \
    && cargo test --release --locked --features fixtures --lib -- --exact ssimulacra2::tests::fixture_ssimulacra2_cost --test-threads=1 --show-output

# The fixtures and copies, for the arm64 cost report (job cost-arm64): the hosted arm64 runner
# runs fixture_reference_cost and fixture_ssimulacra2_cost on them natively.
FROM scratch AS cost-inputs
COPY --from=fixtures /fixtures /fixtures
COPY --from=copies /copies /copies

# Every stage of fixture-tests that does not need the crate's source, as one target: ci-cache.yml
# saves them on the default branch (one cache export per scope).
FROM scratch AS warm-fixtures
COPY --from=fixtures /fixtures /fixtures
COPY --from=copies /copies /copies
COPY --from=hash-fixtures /hash /hash
COPY --from=conformance /conformance /conformance
COPY --from=colour-fixtures /colour /colour
COPY --from=dav1d /dav1d /dav1d

# Fuzzing (fuzz.yml): nightly and cargo-fuzz, with the targets built into the image. The workflow
# takes the binaries out (stage fuzz-out) and runs them, so a BuildKit cache hit cannot skip the
# fuzzing.
FROM toolchain AS fuzz-tools
ENV CARGO_NET_OFFLINE=false
RUN rustup toolchain install nightly --profile minimal \
    && cargo install cargo-fuzz --locked --version 0.13.1

# Seeds, from the fixtures and the copies made of them, the small ones only (the large ones take
# too long to decode under ASan): each fixture for `source`, and for `pair` and `record` each copy
# with its source (tests/fuzz/common.rs, pair).
FROM fuzz-tools AS fuzz
COPY . .
RUN cargo fetch --locked --manifest-path tests/fuzz/Cargo.toml
ENV CARGO_NET_OFFLINE=true
# Before the fixtures and copies: BuildKit then builds the targets while it makes those.
RUN cargo +nightly fuzz build --fuzz-dir tests/fuzz
COPY --from=fixtures /fixtures /fixtures
COPY --from=copies /copies /copies
RUN set -eu; \
    s=tests/fuzz/seeds; \
    mkdir -p $s/source $s/pair $s/record $s/ssimulacra2 $s/rules; \
    find /fixtures -type f \( -name '*.mov' -o -name '*.mp4' \) -size -200k -exec cp {} $s/source/ \; ; \
    for copy in /copies/*.av1.mp4; do \
      name=$(basename "$copy" .av1.mp4); \
      for src in "/fixtures/$name.mov" "/fixtures/$name.mp4"; do \
        [ -f "$src" ] || continue; \
        n=$(stat -c %s "$src"); \
        [ $((n + $(stat -c %s "$copy"))) -lt 204800 ] || continue; \
        { printf '\000'; \
          for bits in 0 8 16 24; do printf "\\$(printf %o $(((n >> bits) & 255)))"; done; \
          cat "$src" "$copy"; } > "$s/pair/$name"; \
      done; \
    done; \
    cp $s/pair/* $s/record/; \
    ls -l $s/source $s/pair

# The fuzz binaries and the seeds, which fuzz.yml builds once and gives to one job per target.
FROM scratch AS fuzz-out
COPY --from=fuzz /src/tests/fuzz/target/*/release/source /src/tests/fuzz/target/*/release/pair \
    /src/tests/fuzz/target/*/release/record /src/tests/fuzz/target/*/release/ssimulacra2 \
    /src/tests/fuzz/target/*/release/rules /bin/
COPY --from=fuzz /src/tests/fuzz/seeds /seeds
