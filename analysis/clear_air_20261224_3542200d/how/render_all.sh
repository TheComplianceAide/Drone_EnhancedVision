cd WORK; export DRONE_VISION_NO_RELAUNCH=1 OMP_WAIT_POLICY=passive; P=REPO/.venv/bin/python
$P seqh.py skyline 0 900 sk10 > seq/sk10.log 2>&1 &
$P seqh.py lake 690 1100 lk10 > seq/lk10.log 2>&1 &
$P seqh.py cove 700 1200 cv10 > seq/cv10.log 2>&1 &
$P demo3.py h_cove a_lake b_zoom c_barn > demo3/one.log 2>&1 &
wait
$P demo3.py d_boats p_pan > demo3/two.log 2>&1 &
$P demo3.py e_clear f_far g_damage z_out > demo3/three.log 2>&1 &
$P proof3.py heavy > demo3/proof_heavy.log 2>&1 &
$P proof3.py patchy > demo3/proof_patchy.log 2>&1 &
wait; echo finished > demo3/done
sh runfinal5.sh
