cd WORK; P=REPO/.venv/bin/python
$P render_sequence.py skyline 0 900 sk10 > seq/sk10.log 2>&1 &
$P render_sequence.py lake 690 1100 lk10 > seq/lk10.log 2>&1 &
$P render_sequence.py cove 700 1200 cv10 > seq/cv10.log 2>&1 &
$P truth_panels_zoomed_smoke.py > demo3/smokezoom.log 2>&1
wait; echo finished > seq/done
