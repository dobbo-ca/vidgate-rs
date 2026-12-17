#!/bin/sh
# Diagnostic only, easy to remove (this file and its two callers): the release asm of the lib,
# and per function with "ssimulacra2" in its symbol, the float instructions that tell vector code
# from scalar code. It never fails: the caller adds `|| true`, and a missing .s only prints a note.
#   vfma  vector FMA (x86 vfmadd/vfnmadd/vfmsub/vfnmsub *ps|pd; arm64 fmla/fmls .4s|.2d)
#   sfma  scalar FMA (x86 *ss|sd; arm64 fmadd/fmsub/fnmadd/fnmsub on s or d registers)
#   call  calls and tail calls of fmaf / fma
#   vmad  vector mul/add (x86 [v]mulps/addps/pd; arm64 fmul/fadd .4s|.2d)
#   smad  scalar mul/add (x86 [v]mulss/addss/sd; arm64 fmul/fadd on s or d registers)
#   insn  instructions of the function
# Usage: sh asm-count.sh TARGET_DIR (a directory apart from the normal build's).
t=${1:-target/asm}
rustc -V
cargo rustc --release --locked --lib --target-dir "$t" -- --emit asm || echo "asm: build failed"
cat "$t"/release/deps/vidgate*.s > "$t/all.s" 2>/dev/null || { echo "asm: no .s file"; exit 0; }
printf '%6s %6s %5s %6s %6s %7s  %s\n' vfma sfma call vmad smad insn function
awk '
/^[^.# \t][^ \t]*:$/ { cur = substr($0, 1, length($0) - 1); keep = index(cur, "ssimulacra2") > 0; next }
/^\t[a-z]/ && keep {
  m = $1; n[cur]++
  if (m ~ /^vf(n?)m(add|sub)[0-9]*p[sd]$/ || (m ~ /^fml[as]$/ && $0 ~ /\.(4s|2d)/)) vf[cur]++
  else if (m ~ /^vf(n?)m(add|sub)[0-9]*s[sd]$/ || (m ~ /^f(n?)m(add|sub)$/ && $2 ~ /^[sd][0-9]/)) sf[cur]++
  else if (m ~ /^v?(mul|add)p[sd]$/ || (m ~ /^f(mul|add)$/ && $0 ~ /\.(4s|2d)/)) vm[cur]++
  else if (m ~ /^v?(mul|add)s[sd]$/ || (m ~ /^f(mul|add)$/ && $2 ~ /^[sd][0-9]/)) sm[cur]++
  else if (m ~ /^(call|callq|jmp|bl|b)$/ && $0 ~ /[ \t*]fmaf?(@|$)/) fc[cur]++
}
END {
  for (f in n) {
    name = f; sub(/17h[0-9a-f]+E$/, "", name)
    if (length(name) > 100) name = substr(name, length(name) - 99)
    printf "%6d %6d %5d %6d %6d %7d  %s\n", vf[f], sf[f], fc[f], vm[f], sm[f], n[f], name
    tv += vf[f]; ts += sf[f]; tc += fc[f]; tm += vm[f]; tn += sm[f]; ti += n[f]
  }
  printf "%6d %6d %5d %6d %6d %7d  TOTAL\n", tv, ts, tc, tm, tn, ti
}' "$t/all.s" | sort -k6,6nr | head -80
