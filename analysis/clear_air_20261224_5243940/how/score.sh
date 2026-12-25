cd WORK; export OMP_WAIT_POLICY=passive DRONE_VISION_NO_RELAUNCH=1 OMP_NUM_THREADS=1; P="REPO/.venv/bin/python"; F=SCRATCH/fz6
U="--clear truth2/lane.mkv --clear truth2/shore.mkv"; T="--clear truth/forest.mkv --clear truth/houses.mkv --clear truth/ranch.mkv"; C="--frames 40 --samples 3 --jobs 4 --device cpu --methods decoded,clear_air"
$P $F/clear_air_validation.py $U $C --metered --output-dir final6/unseen_metered > final6/unseen_metered.log 2>&1
$P $F/clear_air_validation.py $T $C --metered --output-dir final6/tuned_metered > final6/tuned_metered.log 2>&1
$P $F/clear_air_validation.py $U $C --output-dir final6/unseen > final6/unseen.log 2>&1
$P $F/clear_air_validation.py $T $C --output-dir final6/tuned > final6/tuned.log 2>&1
echo finished > final6/done
