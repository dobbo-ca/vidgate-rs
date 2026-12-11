# SSIMULACRA2 oracle (docs/testing.md): scores synthetic pairs with libjxl's ssimulacra2 tool and
# with the crate's examples/score.rs, prints a table and the summary line, and exits non-zero
# when a pair fails to score or the largest difference passes the tolerance.
#
# CI only: the `oracle` stage of .github/ci/Dockerfile runs
#   sh run.sh SCORE_BIN SSIMULACRA2_BIN WORK_DIR
# on the Debian 12.0 snapshot image with ffmpeg 7:5.1.3-1. The images are ffmpeg lavfi sources
# written as 8-bit binary PPM (P6), and as 16-bit P6 (maxval 65535) for the pairs of 10-bit
# HLG, PQ and SDR frames, so both scorers read the same sRGB samples; nothing is downloaded.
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

# The zscale graph from 10-bit narrow-range Y'CbCr of matrix $1 and transfer $2 (zscale's names)
# to 16-bit sRGB-encoded RGB: the graph of tests/oracle/colour.sh, which holds it to the crate's
# conversion (docs/reference.md, Conversion to the SSIMULACRA2 input).
rgb16() {
	echo "zscale=f=point:cin=center:min=$1:tin=$2:rin=limited:pin=2020:t=$2:p=2020,format=gbrp16le,zscale=agamma=0:npl=1000:tin=$2:pin=2020:t=iec61966-2-1:p=2020"
}

# Writes ref.yuv (10-bit, size $1) through the Y'CbCr graph $2 and the conversion $3 to $4, a P6
# PPM with maxval 65535.
ppm16() {
	ff -filter_threads 1 -f rawvideo -pix_fmt yuv420p10le -video_size "$1" -i ref.yuv \
		-vf "$2,$3" -frames:v 1 -update 1 -pix_fmt rgb48be "$4"
}

# 16-bit pairs: one frame of reference source $2 at size $3 as 10-bit Y'CbCr read with the codes
# of $1 (matrix $4, transfer $5), each distortion made in Y'CbCr, both images converted.
pairs16() {
	conv=$(rgb16 "$4" "$5")
	ff -f lavfi -i "$(source_graph "$2" "$3")" -frames:v 1 -pix_fmt yuv420p10le -f rawvideo ref.yuv
	ppm16 "$3" null "$conv" ref.ppm
	w=${3%x*}
	h=${3#*x}
	for d in same blur rescale bits8 shift; do
		case $d in
		same) g=null ;;
		blur) g=gblur=sigma=1.5 ;;
		rescale) g="scale=$((w / 2)):$((h / 2)):flags=bicubic,scale=$w:$h:flags=bicubic" ;;
		bits8) g=format=yuv420p,format=yuv420p10le ;;
		shift) g="pad=iw+2:ih:2:0,crop=iw-2:ih:0:0" ;;
		esac
		ppm16 "$3" "$g" "$conv" dist.ppm
		a=$("$oracle" ref.ppm dist.ppm 2>/dev/null) || a=fail
		b=$("$score" ref.ppm dist.ppm 2>/dev/null) || b=fail
		printf '%s %s %s\n' "${1}_${2}_${3}_$d" "$a" "$b" >> results.txt
		rm -f dist.ppm
	done
	rm -f ref.yuv ref.ppm
}

# HLG and PQ with the BT.2020 matrix, SDR with BT.709; even sizes, as zimg needs for 4:2:0.
for size in 32x18 640x360; do
	for name in testsrc2 gradients noise; do
		pairs16 hlg "$name" "$size" 2020_ncl arib-std-b67
		pairs16 pq "$name" "$size" 2020_ncl smpte2084
		pairs16 sdr "$name" "$size" 709 709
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
