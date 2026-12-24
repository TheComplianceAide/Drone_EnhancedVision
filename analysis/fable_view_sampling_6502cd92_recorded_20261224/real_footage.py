"""Original against changed sampler on recorded drone footage, each run
measuring its own camera motion.

    real_footage.py run ROOT VARIANT CASE OUT.pkl      (from the repository root)
    real_footage.py compare DIR OUT.json

VARIANT: original | new | refused (what PyTorch 2.10.0's Apple GPU backend
refuses is refused here too) | noise (original with +-5e-6 added to every
bicubic sample: how far rounding alone moves the engine).
"""
import hashlib, json, os, pickle, sys, time
from pathlib import Path
os.environ['DRONE_VISION_NO_RELAUNCH'] = '1'
CLIPS = Path('analysis/video_review_20260705/highlights/_drone_only_clips')
A, B, C, D = ('%s_drone_only.mp4' % s for s in ('01_mac_screen_20260705_121157_10min', '02_mac_screen_20260705_121157_10min',
                                             '03_mac_screen_20260705_122938_20min', '04_mac_screen_20260705_122938_20min'))
# clip, start PTS, frames, night mode, simulated darkness (None: as recorded), zoom centre in the cropped picture
CASES = {'water_hover': (B, 2.0, 70, 'auto', None, (1165.0, 280.0)),
         'travelling_shore': (C, 4.0, 70, 'auto', None, (960.0, 290.0)),
         'skyline_mast': (A, 6.0, 70, 'auto', None, (1165.0, 110.0)),
         'water_hover_averaged': (B, 2.0, 45, 'max', None, (1165.0, 280.0)),
         'travelling_shore_darkened': (C, 4.0, 45, 'auto', 0.05, (960.0, 290.0)),
         'water_hover_added_objects': (B, 2.0, 70, 'auto', None, (1165.0, 280.0)),
         'skyline_added_objects': (A, 6.0, 70, 'auto', None, (1165.0, 110.0)),
         'lake_added_objects': (D, 6.0, 70, 'auto', None, (1165.0, 280.0))}
# Objects added to the frames of the '*_added_objects' cases: x, y, pixels per frame across
# and down, brightness above the picture (8-bit levels), radius.
OBJECTS = [(700.0, 200.0, 1.6, 0.5, 60.0, 1.6), (900.0, 420.0, -1.2, 0.4, -50.0, 1.8), (1100.0, 150.0, 2.4, 0.8, 45.0, 1.4),
           (800.0, 320.0, 0.9, -0.6, 70.0, 2.2), (1000.0, 480.0, 3.0, -1.0, 80.0, 2.0)]
ROWS = slice(246, 834)          # the picture between the clip's black bars


def run(root, variant, case, out):
    sys.path.insert(0, str(Path(root).resolve()))
    import cv2, numpy as np, torch, torch.nn.functional as F
    import fable_view_gpu as G
    from fable_view_engine import FableConfig, FableEngine
    from fable_view_selftest import low_light
    assert Path(G.__file__).parent == Path(root).resolve(), G.__file__
    torch.set_num_threads(1); cv2.setNumThreads(1)
    native, noise = F.grid_sample, torch.Generator().manual_seed(1)

    def refused(image, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
        if padding_mode == 'border':
            raise RuntimeError('MPS: Unsupported Border padding mode')
        if mode == 'bicubic':
            raise RuntimeError('MPS: Unsupported Bicubic interpolation')
        return native(image, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)

    def noisy(image, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
        result = native(image, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)
        return result + (torch.rand(result.shape, generator=noise) - 0.5) * 1e-5 if mode == 'bicubic' else result

    F.grid_sample = {'refused': refused, 'noise': noisy}.get(variant, native)
    clip, start, count, night, dark, zoom = CASES[case]
    video = cv2.VideoCapture(str(CLIPS / clip))
    rng, engine, rows, begun = np.random.default_rng(5), FableEngine(FableConfig(device='cpu', night=night)), [], time.monotonic()
    while len(rows) < count:
        ok, frame = video.read()
        if not ok:
            raise SystemExit('clip ended after %d frames' % len(rows))
        pts = video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if pts < start:
            continue
        frame = np.ascontiguousarray(frame[ROWS])
        if case.endswith('added_objects'):
            yy, xx = np.mgrid[0:frame.shape[0], 0:frame.shape[1]].astype(np.float32)
            picture, i = frame.astype(np.float32), len(rows)
            for x, y, vx, vy, level, radius in OBJECTS:
                picture += level * np.exp(-((xx - x - vx * i) ** 2 + (yy - y - vy * i) ** 2) / (2 * radius ** 2))[..., None]
            frame = np.clip(picture + 0.5, 0, 255).astype(np.uint8)
        if dark:
            frame, _ = low_light(frame, rng, scale=dark)
        r = engine.process(frame, pts)
        if not rows:
            engine.zoom.roi = 160.0
            engine.zoom.set_point(*zoom, engine.stab.to_canvas)
        z = r.zoom
        rows.append({'pts': pts, 'display': r.display, 'motion': None if r.registration.H is None else np.array(r.registration.H),
                     'ok': r.registration.ok, 'reset': r.reset, 'zoom': None if z is None else z.image,
                     'zoom_frames': None if z is None else float(z.frames), 'n_mean': r.night.n_mean, 'evidence': None if r.evidence is None else np.array(r.evidence),
                     'tracks': [(t.number if hasattr(t, 'number') else t.id, t.fx, t.fy) for t in r.tracks]})
    pickle.dump({'rows': rows, 'rekeys': engine.stab.rekeys, 'seconds': time.monotonic() - begun, 'torch': torch.__version__,
                 'clip': clip, 'sha256': hashlib.sha256((CLIPS / clip).read_bytes()).hexdigest()}, open(out, 'wb'))
    print(case, variant, '%.0f s' % (time.monotonic() - begun), flush=True)


def compare(folder, out):
    import numpy as np
    report = {}
    for case, spec in CASES.items():
        runs = {v: pickle.load(open(Path(folder) / ('%s.%s.pkl' % (case, v)), 'rb')) for v in ('original', 'new', 'refused', 'noise')}
        base, corners = runs['original']['rows'], np.array([[0, 0, 1], [1919, 0, 1], [0, 587, 1], [1919, 587, 1.0]]).T
        entry = report[case] = {'clip': runs['original']['clip'], 'clip_sha256': runs['original']['sha256'], 'torch': runs['original']['torch'],
                                'first_pts': base[0]['pts'], 'last_pts': base[-1]['pts'], 'frames': len(base), 'night': spec[3],
                                'simulated_darkness': spec[4], 'canvas_rekeys': runs['original']['rekeys'],
                                'registered_frames': sum(r['ok'] for r in base), 'mean_frames_averaged_at_end': round(base[-1]['n_mean'], 1),
                                'confirmed_tracks': len({t[0] for r in base for t in r['tracks']}), 'zoom_frames_at_end': base[-1]['zoom_frames'],
                                'against_original': {}}
        for v in ('new', 'refused', 'noise'):
            rows, d, z, shift, psnr, cue, together, either = runs[v]['rows'], [], [], [], [], [], 0, 0
            for a, b in zip(base, rows):
                assert a['pts'] == b['pts']
                e = np.abs(a['display'].astype(np.int16) - b['display'])
                d.append(int(e.max())); psnr.append(99.0 if not e.any() else 10 * np.log10(255 ** 2 / np.mean(e.astype(float) ** 2)))
                if a['zoom'] is not None:
                    z.append(int(np.abs(a['zoom'].astype(np.int16) - b['zoom']).max()))
                if a['evidence'] is not None:
                    cue.append(float(np.mean((a['evidence'] >= 32) != (b['evidence'] >= 32))))
                if a['motion'] is not None and b['motion'] is not None:
                    p, q = a['motion'] @ corners, b['motion'] @ corners
                    shift.append(float(np.abs(p[:2] / p[2] - q[:2] / q[2]).max()))
                left = list(b['tracks'])
                for t in a['tracks']:
                    near = [u for u in left if np.hypot(t[1] - u[1], t[2] - u[2]) < 3.0]
                    if near:
                        left.remove(near[0]); together += 1
                either += max(len(a['tracks']), len(b['tracks']))
            entry['against_original'][v] = {
                'display_max_levels': max(d), 'detector_pixels_changing_side_of_threshold': '%.4f %%' % (100.0 * float(np.mean(cue))), 'display_worst_frame_psnr_db': round(float(min(psnr)), 1), 'zoom_max_levels': max(z),
                'camera_motion_max_px': round(max(shift), 5), 'registered_frames': sum(r['ok'] for r in rows), 'canvas_rekeys': runs[v]['rekeys'],
                'same_resets': [r['reset'] for r in rows] == [r['reset'] for r in base],
                'confirmed_tracks': len({t[0] for r in rows for t in r['tracks']}),
                'track_marks_within_3px': '%d of %d' % (together, either), 'zoom_frames_at_end': rows[-1]['zoom_frames']}
    Path(out).write_text(json.dumps(report, indent=2) + '\n')
    for case, e in report.items():
        print(case, {k: e[k] for k in ('frames', 'registered_frames', 'canvas_rekeys', 'confirmed_tracks', 'mean_frames_averaged_at_end', 'zoom_frames_at_end')})
        for v, r in e['against_original'].items():
            print('   ', v, r)


if __name__ == '__main__':
    run(*sys.argv[2:]) if sys.argv[1] == 'run' else compare(*sys.argv[2:])
