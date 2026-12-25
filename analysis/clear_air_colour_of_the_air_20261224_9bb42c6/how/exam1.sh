cd SCRATCH/work; export OMP_WAIT_POLICY=passive DRONE_VISION_NO_RELAUNCH=1 OMP_NUM_THREADS=1
until [ -f seq/done ]; do sleep 3; done
for v in base now; do REPO/.venv/bin/python SCRATCH/$v/clear_air_validation.py --clear clips/pitch.mkv --clear clips/earth.mkv --clear clips/track.mkv --clear clips/palms.mkv --clear clips/reef.mkv --air light,heavy,dim,smoke --metered --methods decoded,clear_air --frames 40 --samples 3 --jobs 4 --device cpu --output-dir held/$v > held/$v.log 2>&1; done; echo finished > held/done
