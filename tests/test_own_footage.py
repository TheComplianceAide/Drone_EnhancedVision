"""The tool that takes training pictures from footage on another drive."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools' / 'one_vision' / 'own_footage.py'


@unittest.skipIf(shutil.which('ffmpeg') is None, 'needs ffmpeg')
class OwnFootage(unittest.TestCase):
    def setUp(self):
        self.keep = tempfile.TemporaryDirectory()
        self.addCleanup(self.keep.cleanup)
        self.drive, self.out = Path(self.keep.name) / 'drive', Path(self.keep.name) / 'out'
        self.drive.mkdir()
        for k in range(3):
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i', f'mandelbrot=s=640x360:r=10:start_scale={3 - k}', '-t', '3',
                            '-pix_fmt', 'yuv420p', str(self.drive / f'DJI_2026070{k + 1}_000{k}.MP4')], check=True)
        (self.drive / 'DJI_20260704_0009.MP4').write_bytes(b'broken')
        (self.drive / 'DJI_20260701_0000.LRF').write_bytes(b'small copy')

    def run_it(self, *more, out=None):
        return subprocess.run([sys.executable, str(TOOL), '--footage', str(self.drive), '--out', str(out or self.out), '--leave-gb', '0', *more],
                              capture_output=True, text=True)

    def sums(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.drive.iterdir()}

    def test_reads_only_and_holds_whole_days_back(self):
        before = self.sums()
        r = self.run_it('--every', '1')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.sums(), before)
        self.assertIn('CANNOT BE READ DJI_20260704_0009.MP4', r.stdout)
        told = json.loads((self.out / 'footage.json').read_text())
        self.assertEqual((told['videos'], len(told['rows']), len(told['days_held_back'])), (4, 3, 1))
        notes = [json.loads(v) for v in (self.out / 'pictures.jsonl').read_text().splitlines()]
        self.assertEqual({n['held'] for n in notes if told['days_held_back'][0] in n['file']}, {True})
        self.assertEqual({n['held'] for n in notes if told['days_held_back'][0] not in n['file']}, {False})
        self.assertEqual(self.run_it('--every', '1').returncode, 0)
        self.assertEqual(len((self.out / 'pictures.jsonl').read_text().splitlines()), len(notes))

    def test_stops_at_the_disk_allowance_and_says_so(self):
        r = self.run_it('--every', '1', '--limit-gb', '0.00005')
        self.assertIn('NOT ALL OF THE FOOTAGE IS IN IT', r.stdout)

    def test_refuses_the_drive_and_the_public_repository(self):
        for out in (self.drive / 'pictures', ROOT / 'pictures_of_mine'):
            self.assertNotEqual(self.run_it('--look', out=out).returncode, 0)
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
