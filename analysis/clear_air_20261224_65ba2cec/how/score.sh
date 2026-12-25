cd WORK
P="nice -n 5 REPO/.venv/bin/python"; F=SCRATCH/fz3; export OMP_WAIT_POLICY=passive DRONE_VISION_NO_RELAUNCH=1
export OMP_NUM_THREADS=1
$P $F/clear_air_validation.py --clear truth2/lane.mkv --clear truth2/shore.mkv --frames 40 --samples 3 --jobs 4 --device cpu --output-dir final3/unseen > final3/unseen.log 2>&1
$P $F/clear_air_validation.py --clear truth/forest.mkv --clear truth/houses.mkv --clear truth/ranch.mkv --frames 40 --samples 3 --jobs 4 --device cpu --output-dir final3/tuned > final3/tuned.log 2>&1
export OMP_NUM_THREADS=3
$P $F/clear_air_validation.py --clear truth/forest.mkv --air light --view wide --methods decoded,clear_air --frames 26 --samples 2 --hover real/lake_clean.mkv@6 --hover real/skyline_clean.mkv@16 --hover real/cove_clean.mkv@10 --output-dir final3/hover > final3/hover.log 2>&1
$P $F/clear_air_evidence.py --clear truth/forest.mkv --clear truth/houses.mkv --clear truth/ranch.mkv --output-dir final3/evidence_fit > final3/evidence_fit.log 2>&1
$P $F/clear_air_evidence.py --clear truth2/lane.mkv --clear truth2/shore.mkv --output-dir final3/evidence_unseen > final3/evidence_unseen.log 2>&1
echo finished > final3/done
