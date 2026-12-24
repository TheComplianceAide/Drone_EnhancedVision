S=WORK; M=REPO; cd $S/rtmp; export PYTHONPATH=$S/rtmp/cvgui
DRONE_NMS_STATE_PATH=$S/rtmp/logs/state.json DRONE_NMS_STREAM_PATH=/live/mavic3 node nms_local_server.js > logs/nms.log 2>&1 & NMS=$!
sleep 2
( ffmpeg -v error -re -i pub.flv -c copy -f flv rtmp://127.0.0.1:1935/live/mavic3 & A=$!; sleep 20; kill -9 $A; echo "publisher killed at 20 s"; sleep 8; echo "publisher back at 28 s"; ffmpeg -v error -re -i pub.flv -c copy -f flv rtmp://127.0.0.1:1935/live/mavic3 ) > logs/pub.log 2>&1 &
Xvfb :77 -screen 0 1720x1080x24 >/dev/null 2>&1 & XV=$!; sleep 2; rm -rf run; cd $M; OMP_NUM_THREADS=3 OMP_WAIT_POLICY=passive DRONE_VISION_NO_RELAUNCH=1 timeout 150 env DISPLAY=:77 .venv/bin/python _ClearAir.py --device cpu --max-width 640 --mode compare --seconds 46 --record $S/rtmp/live.mp4 --record-fps 10 --output-dir $S/rtmp/run --print-receipt > $S/rtmp/logs/app.log 2>&1; echo "app exit $?"; kill $NMS $XV
