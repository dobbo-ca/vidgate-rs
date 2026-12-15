# Plan: QuickTime `mp4a` entries of version 1 and 2

## Goal

QuickTime writers store AAC in a sound description of version 1 (16 more fixed bytes) or 2 (36
more), with the `esds` inside a `wave` child. The writer copies such an entry as an ISO entry of
version 0 with the `esds` as a direct child, and refuses the entries it cannot write that way.
The gate refuses the same sources with the same code, and checks the copy's entry against its
own rewrite of the source entry, written here and never taken from the writer.

## Source rule (`src/mp4a.rs`, new)

Offsets are from the start of the `mp4a` box, which has a 32-bit size (a 64-bit size is
refused). The version is the u16 at 16. Every refusal is `Unsupported(AudioCodec)`. The checks
run in this order; the first that fails gives the error.

1. Version. Version 0: at least 36 bytes, and no `wave` child; otherwise unchanged (the copy
   carries it byte for byte). Version 1: at least 52 bytes, children at 52. Version 2: at least
   72 bytes, children at 72. Any other version: refused.
2. Fixed fields, both versions: reserved (8-13) 0; revision (18) 0; vendor (20) 0; sample size
   (26) 16; compression ID (28) -2; packet size (30) 0. Version 2 also: channel count (24) 3;
   sample rate (32) 0x00010000; `sizeOfStructOnly` (36) 72; `always7F000000` (52) 0x7F000000;
   `constBitsPerChannel` (56) 0; `constBytesPerAudioPacket` (64) 0. The version 1 fields at
   36-51 and the version 2 `constLPCMFramesPerAudioPacket` (68) can hold any value.
3. Children. Each child is a whole box with a 32-bit size of at least 8, and the children fill
   the entry. Exactly one `esds` in total: a direct child, or inside `wave`. At most one
   `wave`; a `wave` without an `esds` is refused, also next to a direct `esds`. Inside `wave`,
   in any order: `frma` (12 bytes, payload `mp4a`) and `mp4a` (12 bytes, payload 0), each at
   most once, and the `esds`; then, last, an optional terminator (8 bytes, type 0). Anything
   else in `wave` (a `chan` included), and a direct child of type 0, is refused.
4. Version 2 `formatSpecificFlags` (60): 0, or the first audio object type of the `esds`
   (ISO/IEC 14496-3 1.6.2.1, with the escape 31: 32 + the next 6 bits) of a
   `DecoderConfigDescriptor` with object type 0x40. Flags other than 0 with an `esds` that does
   not give an object type are refused.
5. Channel count and rate. Version 1: the u16 at 24, at least 1; the 16.16 rate at 32, its upper
   16 bits at least 1 and its lower 16 bits 0. Version 2: `numAudioChannels` (u32 at 48) from 1
   to 65535; `audioSampleRate` (f64 at 40) a whole number from 1 to 65535. Anything else (96 kHz
   included) is refused.

The rewrite of a version 1 or 2 entry: size and `mp4a`; 6 zero bytes; the source's
`data_reference_index` (14-15); 8 zero bytes; the channel count (u16); sample size 16; 4 zero
bytes; the rate shifted left by 16 (u32); then the source's children in order, each byte for
byte, with `wave` replaced by the `esds` it holds.

`mp4a::check(r, src, budget, cancel)` applies the rule to every `mp4a` entry of every audio
track. `tracks::source_checks` and `av1::source_checks` call it just before `chan::check`, so the
`chan` rule (`docs/plans/2026-12-12-chan.md`) sees only entries this rule accepts.

## Copy compare (`src/tracks.rs`)

The audio `stsd` is compared byte for byte, as today, when every source entry is version 0.
When the source `stsd` holds an entry of version 1 or 2, the copy's `stsd` must be: version 0,
flags 0, one entry, and that entry equal to the rewrite of the source entry; a source `stsd`
with more than one entry then never matches. A mismatch is an unequal path (`.../stsd#0`), as
any other unequal box.

## Record codecs (`src/record.rs`)

The `mp4a.40.<aot>` string is read from the rewritten entry of a version 1 or 2 source (the
version 0 reader skips 28 bytes of the body, which is the version 0 layout only).

## Tests

- `src/mp4a.rs`: from byte builders, a version 1 and a version 2 entry (with `wave` holding
  `frma`, `mp4a`, `esds` and a terminator, and a direct `btrt` and agreeing `chan`) rewritten to
  the exact expected bytes; a direct `esds`; a `wave` holding only the `esds`; any bytes at
  version 1 36-51 and version 2 68-71; version 2 flags 0, 2 (object type 2) and 42 (escape,
  object type 42). One vector for each refusal: version 3; each short entry; each fixed field
  of step 2; each version 2 field; every child case of step 3; flags 2 against object type 42,
  flags 5 against object type 2, flags 2 with an `esds` that gives no object type; channel count
  0 and 65536; rates 0, 0xFFFF, 44100 << 16 + 1, and version 2 0.0, -48000.0, 44099.5, 65536.0,
  96000.0, NaN and infinity; a version 0 entry with `wave`; a 64-bit size.
- `src/tracks.rs`: a version 1 source against a hand-built version 0 copy passes; the copy with
  one byte of its entry changed, the copy that keeps the version 1 entry, and a copy `stsd` of
  version 1 each give one unequal `stsd#0`; a refused source gives `Unsupported(AudioCodec)`
  before the copy is read, in `tracks::check` and in `av1::check`.
- `src/record.rs`: the codecs string of a version 1 source with the `esds` in `wave`.
- `tests/copies.rs`: the vidcopy-rs pin moves to e5b9c2e, whose pipeline keeps the copies of
  `aac_v1.mov` and `aac_late.mov`; on both, every `tracks::check` check passes with no unequal
  path, and the record's audio codecs are `["mp4a.40.2"]`.
