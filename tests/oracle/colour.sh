# Colour conversion fixtures (docs/testing.md, Colour conversion): raw 4:2:0 frames and ffmpeg
# zscale's conversion of each to the 16-bit sRGB-encoded RGB of docs/reference.md (Conversion to
# the SSIMULACRA2 input), for the `fixture_colour_against_zscale` test of src/colour.rs.
#
# CI only: the `colour-fixtures` stage of .github/ci/Dockerfile runs
#   sh colour.sh OUT_DIR
# on the Debian 12.0 snapshot image (ffmpeg 7:5.1.3-1 with libzimg 3.0.4). It writes
#   NAME.yuv     one frame, planar yuv420p or yuv420p10le, 192x108;
#   CASE.gbr     zscale's RGB of a frame for one case, planar gbrp16le (G, B, R);
#   cases.txt    one line per case: CASE NAME.yuv WIDTH HEIGHT DEPTH MATRIX TRANSFER FULL.
#
# What zimg 3.0.4 does, and why the graph is what it is (read from zimg's colorspace/gamma.cpp,
# operation.cpp, operation_impl.cpp, graph/graphbuilder.cpp and resize/filter.cpp, and from
# ffmpeg 5.1's libavfilter/vf_zscale.c):
# - Chroma: zimg's point filter takes input sample round_halfup(pos - 0.5). With the centre
#   siting (cin=center: no chroma offset) luma sample i of a 4:2:0 plane reads chroma sample
#   i / 2 on both axes, which is the 2x2 replication of the crate. With the left siting it would
#   take round_halfup(i / 2) and shift every odd column.
# - Transfer 1, 6, 14 and 15 are zimg's REC_709. ffmpeg cannot set zimg's scene-referred flag,
#   so its linear value is the BT.1886 EOTF E'^2.4 (rec_1886_eotf), not the inverse BT.709 OETF.
#   Code 2 is passed as 709 explicitly. Transfer 13 is zimg's sRGB curve, whose constants are
#   adjusted for a continuous slope (1.055010718947587 and 0.003041282560128): it differs from
#   the IEC 61966-2-1 curve by less than one 16-bit code.
# - npl is the luminance of linear 1.0. PQ is scaled by 10000 / npl and HLG by 1000 / npl, so
#   npl=1000 gives PQ's Fd / 1000 and HLG's display light of a 1000 cd/m2 display.
# - HLG takes the OOTF with the luminance of the signalled primaries only when the primaries are
#   set and approximate gamma is off; ffmpeg's agamma is on by default, which gives a gamma of 1.2
#   per channel instead and replaces every curve by a table. So agamma=0, and primaries 9, whose
#   luminance is the BT.2020 one (0.2627, 0.678, 0.0593) that the crate always uses.
# - zimg computes in float and clips nowhere until it writes integers: E' below 0 is 0 in each
#   curve, E' above 1 goes on. The curves of SDR, sRGB and PQ act on one channel and rise, so a
#   clip at the end is the clip of the crate. HLG's OOTF mixes the channels: an E' above 1 would
#   change the luminance of the other two. So the graph has two steps, with gbrp16le between
#   them: the first gives R'G'B' and the integer write clips it to [0, 1] (in steps of 1/65535),
#   the second takes it to linear and to sRGB. The other transfers use the same graph.
# - Output primaries equal to the input ones: zimg then adds no gamut step. Every case uses
#   primaries 9; they enter nothing but HLG's luminance.
# - The second step writes integers with lrint after a clip to [0, 65535], the crate's
#   round(65535 * oetf(clamp(L, 0, 1))).
set -eu

out=$1
mkdir -p "$out"
cd "$out"
: > cases.txt
size=192x108

ff() {
	ffmpeg -nostdin -hide_banner -loglevel error -y -filter_threads 1 "$@"
}

# The planar pixel format of depth $1.
fmt() {
	if [ "$1" = 8 ]; then echo yuv420p; else echo yuv420p10le; fi
}

# Writes one frame of the lavfi graph $3 at depth $2 to $1.yuv.
frame() {
	ff -f lavfi -i "$3" -frames:v 1 -pix_fmt "$(fmt "$2")" -f rawvideo "$1.yuv"
}

for d in 8 10; do
	max=$(((1 << d) - 1))
	mid=$((1 << (d - 1)))
	pf=$(fmt $d)
	# Saturated colours, from 8-bit RGB.
	frame bars$d $d "smptehdbars=size=$size:rate=1"
	frame test$d $d "testsrc2=size=$size:rate=1"
	# Luma from 0 to the largest code, left to right, neutral chroma: black to white, and below
	# black and above white in the narrow-range cases.
	frame ramp$d $d "color=c=black:size=$size:rate=1,format=$pf,geq=lum='X*$max/191':cb=$mid:cr=$mid"
	# Every code on every plane: the chroma also takes R'G'B' far outside [0, 1].
	frame noise$d $d "color=c=black:size=$size:rate=1,format=$pf,geq=lum='random(1)*$max':cb='random(2)*$max':cr='random(3)*$max'"
done

# zscale's names of the matrix and transfer codes; 2 is 709 (docs/reference.md).
zm() {
	case $1 in
	1 | 2) echo 709 ;;
	5) echo 470bg ;;
	6) echo 170m ;;
	9) echo 2020_ncl ;;
	esac
}
zt() {
	case $1 in
	1 | 2) echo 709 ;;
	6) echo 601 ;;
	13) echo iec61966-2-1 ;;
	14) echo 2020_10 ;;
	15) echo 2020_12 ;;
	16) echo smpte2084 ;;
	18) echo arib-std-b67 ;;
	esac
}

# Converts every frame of depth $4 with matrix $1, transfer $2, and full range when $3 is 1.
conv() {
	m=$(zm "$1") t=$(zt "$2") r=limited
	[ "$3" = 0 ] || r=full
	step1="zscale=f=point:cin=center:min=$m:tin=$t:rin=$r:pin=2020:t=$t:p=2020"
	step2="zscale=agamma=0:npl=1000:tin=$t:pin=2020:t=iec61966-2-1:p=2020"
	for src in bars test ramp noise; do
		name=$src${4}_m$1_t$2_r$3
		ff -f rawvideo -pix_fmt "$(fmt "$4")" -video_size $size -i "$src$4.yuv" \
			-vf "$step1,format=gbrp16le,$step2" -frames:v 1 -pix_fmt gbrp16le -f rawvideo "$name.gbr"
		echo "$name $src$4.yuv ${size%x*} ${size#*x} $4 $1 $2 $3" >> cases.txt
	done
}

# Every matrix, transfer, range and depth of the table, not their product.
conv 1 1 0 8
conv 2 2 1 8
conv 5 6 0 8
conv 6 6 1 10
conv 1 13 1 8
conv 6 13 0 10
conv 9 14 0 10
conv 2 15 0 10
conv 9 16 0 10
conv 5 16 1 8
conv 9 18 0 10
conv 9 18 1 10
conv 1 18 0 8
cat cases.txt
