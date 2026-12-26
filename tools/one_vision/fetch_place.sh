#!/bin/sh
# One of the 17 clear places of the final score, of the two for its rehearsal, or of
# the second exam of real people, six seconds, without further loss.
# usage: fetch_place.sh NAME FOLDER [smooth]      smooth: without the comb of an interlaced recording
set -eu
line=$(cat "$(dirname "$0")/exam_places.txt" "$(dirname "$0")/rehearsal_places.txt" "$(dirname "$0")/second_places.txt" | grep "^$1 ")
before=; test "${3:-}" != smooth || before="yadif=mode=0:deint=0,"
set -- "$2" $line
mkdir -p "$1"
curl -sSf --retry 3 -o "$1/whole.mp4" "https://storage.googleapis.com/ugc-dataset/original_videos_h264/$3_crf_10_ss_00_t_20.0.mp4"
sha256sum "$1/whole.mp4"
ffmpeg -nostdin -v error -y -ss "$4" -t 6 -i "$1/whole.mp4" -vf "${before}scale=${5:-"'min(1920,iw)':-2"}:flags=lanczos,format=yuv420p" -an -c:v ffv1 -level 3 -slices 16 "$1/$2.mkv"
rm "$1/whole.mp4"
ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=width,height,r_frame_rate,nb_read_packets -of csv=p=0 "$1/$2.mkv"
