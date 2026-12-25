cd WORK
export OMP_WAIT_POLICY=passive DRONE_VISION_NO_RELAUNCH=1 OMP_NUM_THREADS=1; mkdir -p before5
P="nice -n 5 REPO/.venv/bin/python"; C="--frames 40 --samples 3 --jobs 4 --device cpu --metered --methods decoded,clear_air"
until [ -f final5/tuned/scores.json ]; do sleep 3; done
$P ../fz3m/clear_air_validation.py --clear truth2/lane.mkv --clear truth2/shore.mkv $C --output-dir before5/unseen_metered > before5/unseen_metered.log 2>&1
$P ../fz3m/clear_air_validation.py --clear truth/forest.mkv --clear truth/houses.mkv --clear truth/ranch.mkv $C --output-dir before5/tuned_metered > before5/tuned_metered.log 2>&1
echo finished > before5/done
