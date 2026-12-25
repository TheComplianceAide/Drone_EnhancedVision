cd WORK
P="nice -n 5 REPO/.venv/bin/python"; F=SCRATCH/fz5; export OMP_WAIT_POLICY=passive DRONE_VISION_NO_RELAUNCH=1 OMP_NUM_THREADS=1
U="--clear truth2/lane.mkv --clear truth2/shore.mkv"; T="--clear truth/forest.mkv --clear truth/houses.mkv --clear truth/ranch.mkv"; C="--frames 40 --samples 3 --jobs 4 --device cpu"
$P $F/clear_air_validation.py $U $C --metered --output-dir final5/unseen_metered > final5/unseen_metered.log 2>&1
$P $F/clear_air_validation.py $T $C --metered --output-dir final5/tuned_metered > final5/tuned_metered.log 2>&1
$P $F/clear_air_validation.py $U $C --output-dir final5/unseen > final5/unseen.log 2>&1
$P $F/clear_air_validation.py $T $C --output-dir final5/tuned > final5/tuned.log 2>&1
OMP_NUM_THREADS=3 $P $F/clear_air_validation.py --clear truth/forest.mkv --air light --view wide --methods decoded,clear_air --frames 26 --samples 2 --hover real/lake_clean.mkv@6 --hover real/skyline_clean.mkv@16 --hover real/cove_clean.mkv@10 --output-dir final5/hover > final5/hover.log 2>&1
echo finished > final5/done
