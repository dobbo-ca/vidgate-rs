# SSIMULACRA2 oracle (docs/testing.md): scores synthetic pairs with libjxl's ssimulacra2 tool and
# with the crate's examples/score.rs, prints a table and the summary line, and exits non-zero
# when a pair fails to score or the largest difference passes the tolerance.
#
# CI only: the `oracle` stage of .github/ci/Dockerfile runs
#   sh run.sh SCORE_BIN SSIMULACRA2_BIN WORK_DIR
# on the Debian 12.0 snapshot image with ffmpeg 7:5.1.3-1. The images are ffmpeg lavfi sources
# written as 8-bit binary PPM (P6), so both scorers read the same sRGB samples; nothing is
# downloaded.
set -eu

score=$1
oracle=$2
work=$3
# Largest allowed |libjxl - vidgate| over all pairs (docs/testing.md).
tol=0.001

mkdir -p "$work"
cd "$work"
: > results.txt

ff() {
	ffmpeg -nostdin -hide_banner -loglevel error -y "$@"
}

# The lavfi graph of reference source $1 at size $2 (WxH).
source_graph() {
	case $1 in
	testsrc2) echo "testsrc2=size=$2:rate=1" ;;
	smptehdbars) echo "smptehdbars=size=$2:rate=1" ;;
	mandelbrot) echo "mandelbrot=size=$2:rate=1:maxiter=1000" ;;
	gradients) echo "gradients=size=$2:rate=1:seed=1" ;;
	cellauto) echo "cellauto=size=$2:rate=1:seed=1" ;;
	life) echo "life=size=$2:rate=1:seed=1" ;;
	noise) echo "color=c=gray:size=$2:rate=1,format=gbrp,geq=r='random(1)*255':g='random(2)*255':b='random(3)*255'" ;;
	esac
}

# Writes distortion $1 of reference $2 (W $4, H $5) to $3, a P6 PPM.
distort() {
	out="-frames:v 1 -update 1 -pix_fmt rgb24"
	case $1 in
	same) cp "$2" "$3" ;;
	jpeg2 | jpeg8 | jpeg24)
		ff -i "$2" -frames:v 1 -update 1 -q:v "${1#jpeg}" "$3.jpg"
		ff -i "$3.jpg" $out "$3"
		rm -f "$3.jpg"
		;;
	blur) ff -i "$2" -vf gblur=sigma=1.5 $out "$3" ;;
	rescale) ff -i "$2" -vf "scale=$(($4 / 2)):$(($5 / 2)):flags=bicubic,scale=$4:$5:flags=bicubic" $out "$3" ;;
	yuv420) ff -i "$2" -vf format=yuv420p,format=rgb24 $out "$3" ;;
	shift) ff -i "$2" -vf "pad=iw+1:ih:1:0,crop=iw-1:ih:0:0" $out "$3" ;;
	esac
}

# Scores every distortion of one reference; a scorer that fails is recorded as `fail`.
pairs() {
	name=$1 size=$2
	ref=ref.ppm
	ff -f lavfi -i "$(source_graph "$name" "$size")" -frames:v 1 -update 1 -pix_fmt rgb24 "$ref"
	# The size the source really made (testsrc2 rounds odd sizes down), from ffmpeg's
	# "P6\nW H\n255\n" header.
	dims=$(head -n 2 "$ref" | tail -n 1)
	w=${dims% *}
	h=${dims#* }
	for d in same jpeg2 jpeg8 jpeg24 blur rescale yuv420 shift; do
		distort "$d" "$ref" dist.ppm "$w" "$h"
		a=$("$oracle" "$ref" dist.ppm 2>/dev/null) || a=fail
		b=$("$score" "$ref" dist.ppm 2>/dev/null) || b=fail
		printf '%s %s %s\n' "${name}_${size}_$d" "$a" "$b" >> results.txt
		rm -f dist.ppm
	done
	rm -f "$ref"
}

for size in 8x8 33x17 641x359 640x360; do
	for name in testsrc2 smptehdbars mandelbrot gradients cellauto life noise; do
		pairs "$name" "$size"
	done
done
for size in 1280x720 1920x1080; do
	for name in testsrc2 mandelbrot noise; do
		pairs "$name" "$size"
	done
done

awk -v tol="$tol" '
BEGIN { printf "%-34s %14s %14s %12s\n", "pair", "libjxl", "vidgate", "abs_diff" }
$2 == "fail" || $3 == "fail" {
	fails++
	printf "%-34s %14s %14s %12s\n", $1, $2, $3, "FAIL"
	next
}
{
	d = $2 - $3
	if (d < 0) d = -d
	n++
	sum += d
	if (d > max) max = d
	if (d == 0) exact++
	printf "%-34s %14s %14s %12.8f\n", $1, $2, $3, d
}
END {
	printf "ssimulacra2 port: pairs=%d max_abs_diff=%.8f mean_abs_diff=%.8f\n", n, max, (n ? sum / n : 0)
	printf "exact pairs: %d of %d; failed pairs: %d; tolerance: %s\n", exact, n, fails, tol
	exit (fails > 0 || n == 0 || max > tol) ? 1 : 0
}' results.txt
