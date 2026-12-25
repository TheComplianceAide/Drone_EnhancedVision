cd SCRATCH/work; export OMP_WAIT_POLICY=passive DRONE_VISION_NO_RELAUNCH=1 OMP_NUM_THREADS=1
P=REPO/.venv/bin/python; go() { $P SCRATCH/$1/clear_air_validation.py $3 --air light,heavy,dim,smoke --metered --methods decoded,clear_air --frames 40 --samples 3 --jobs 4 --device cpu --output-dir $2/$1 > $2/$1.log 2>&1; }
T="--clear clips/soil.mkv --clear clips/woods.mkv --clear clips/field.mkv --clear clips/infield.mkv --clear clips/rally.mkv"
go v3 exam3 "$T"; go base exam3 "$T"; echo finished > exam3/done
go v3 held "--clear clips/pitch.mkv --clear clips/earth.mkv --clear clips/track.mkv --clear clips/palms.mkv --clear clips/reef.mkv"
go v3 exam2 "--clear clips/football.mkv --clear clips/road.mkv --clear clips/meadow.mkv --clear clips/dryfield.mkv --clear clips/lawn.mkv"
go v3 dark2 "--clear clips/coast.mkv --clear clips/lane_dark.mkv --clear clips/shore_dark.mkv"; echo finished > exam3/done_all
