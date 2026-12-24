U=https://storage.googleapis.com/ugc-dataset/original_videos_h264
for f in Vlog_2160P-0577 Vlog_1080P-2cda Vlog_720P-11c5; do curl -sS --retry 3 -o ugc/$f.mp4 $U/${f}_crf_10_ss_00_t_20.0.mp4; done
mk(){ ffmpeg -v error -y -ss $2 -t $3 -i $1 -vf "scale=1920:1080:flags=lanczos,format=yuv420p" -an -c:v ffv1 -level 3 -slices 16 truth/$4.mkv; }
mk ugc/Vlog_2160P-0577.mp4 6.5 9.2 forest; mk ugc/Vlog_2160P-0577.mp4 16.1 3.8 houses
ffmpeg -v error -y -ss 11 -t 4 -i ugc/Vlog_1080P-2cda.mp4 -c:v ffv1 -pix_fmt yuv420p truth2/lane.mkv
ffmpeg -v error -y -ss 0.5 -t 4 -i ugc/Vlog_720P-11c5.mp4 -c:v ffv1 -pix_fmt yuv420p truth2/shore.mkv
echo ugc done
N=https://s3.amazonaws.com/download.opencontent.netflix.com/Netflix_test_conditions; FB=$((3840*2160*3)); a=$((300*FB)); b=$((a+240*FB-1))
curl -sS --retry 3 -r $a-$b $N/Chimera-Aerial_3840x2160_2997fps_10bit_420.yuv | ffmpeg -v error -y -f rawvideo -pix_fmt yuv420p10le -s 3840x2160 -r 30000/1001 -i - -vf scale=1920:1080:flags=lanczos -c:v ffv1 -level 3 -slices 16 truth/aerial_b.mkv
ffmpeg -v error -y -i truth/aerial_b.mkv -pix_fmt yuv420p -c:v ffv1 -level 3 -slices 16 truth/ranch.mkv; echo ranch done
