"""One Vision: what is measured of the feed, and what is said about it."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from one_vision_feed import FeedMeter, Server                   # noqa: E402

URL = 'rtmp://127.0.0.1:1935/live/mavic3'


class Feed(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.state = Path(d.name) / 'nms_state.json'

    def server(self, now, sent, session='a', stream='/live/mavic3'):
        self.state.write_text(json.dumps(dict(schema=1, stream_path=stream, updated_at_ms=int(now * 1000),
                                              publisher=dict(session_id=session, in_bytes=int(sent), video_height=1080))))

    def fly(self, shape, mbit, seconds, start=1000.0, meter=None, fps=30.0, gap=None, again=0, session='a', url=URL, sent=0.0, moving=lambda t: True):
        """A feed of ``mbit(t)`` Mbit/s, the bytes as the media server writes them down."""
        meter, arrivals = meter or FeedMeter(url, self.state), []
        for i in range(int(seconds * fps)):
            t = start + i / fps
            sent += mbit(t - start) * 1e6 / 8 / fps
            if i % 8 == 0 and url == URL:
                self.server(t, sent, session)
            if gap and gap[0] <= t - start < gap[1]:
                continue
            arrivals = (arrivals + [(t, t - 7.0, 1 if session == 'a' else 2)])[-120:]
            meter.add(shape, arrivals, t, repeated=bool(again and i % again == 0), moving=moving(t - start))
        return meter

    def test_a_good_feed_is_measured_and_not_mentioned(self):
        m = self.fly((1080, 1920, 3), lambda t: 5.5, 75)
        self.assertAlmostEqual(m.rate(), 5.5, delta=0.3)
        often, wait = m.pictures()
        self.assertAlmostEqual(often, 30.0, delta=0.5)
        self.assertLess(wait, 0.05)
        self.assertEqual(m.advice(), '')
        self.assertEqual(len(m.words()), 1)

    def test_a_small_and_a_thin_feed_get_one_sentence_each(self):
        small = self.fly((720, 1280, 3), lambda t: 3.0, 75).advice()
        self.assertTrue(small.endswith('Set 1080p and the highest rate'))
        thin = self.fly((1080, 1920, 3), lambda t: 3.0, 75, start=2000.0).advice()
        self.assertTrue(thin.endswith('Set the highest rate'))
        for v in (small, thin):
            self.assertLessEqual(v.count('. '), 1)

    def test_a_small_feed_is_told_the_same_whatever_its_rate_does(self):
        said = {self.fly((720, 1280, 3), lambda t, k=k: 4.0 + k, 3 + 9 * n, start=1000.0 * (n + 1)).advice() for n, k in enumerate((-1.0, 1.0, -0.1))}
        self.assertEqual(len(said), 1)

    def test_a_feed_that_stands_on_the_ground_is_not_judged(self):
        m = self.fly((1080, 1920, 3), lambda t: 1.0 if t < 80 else 5.5, 80, moving=lambda t: t >= 80)
        self.assertLess(m.rate(), 1.2)
        self.assertIsNone(m.best())
        self.assertEqual(m.advice(), '')

    def test_a_burst_after_a_stall_is_not_taken_for_a_high_rate(self):
        """3 Mbit/s that stand still for two seconds and then come in one."""
        m, arrivals, sent = FeedMeter(URL, self.state), [], 0.0
        for i in range(2400):
            own = i / 30.0
            late = max(0.0, 2.0 - (own - 12.0) * 2.0 / 3.0) if 12.0 <= own < 15.0 else 0.0
            t = 1000.0 + own + late
            sent += 3e6 / 8 / 30
            if i % 3 == 0:
                self.server(t, sent)
            arrivals = (arrivals + [(t, own, 1)])[-120:]
            m.add((1080, 1920, 3), arrivals, t)
        self.assertAlmostEqual(m.best(), 3.0, delta=0.35)
        self.assertIn('Set the highest rate', m.advice())

    def test_a_picture_in_which_little_happens_is_not_called_a_thin_feed(self):
        m = self.fly((1080, 1920, 3), lambda t: 5.5 if t < 12 else 1.5, 75)
        self.assertLess(m.rate(), 2.0)
        self.assertEqual(m.advice(), '')

    def test_a_low_rate_is_not_judged_before_a_minute_and_taken_back_when_more_comes(self):
        m = self.fly((1080, 1920, 3), lambda t: 3.0, 40)
        self.assertEqual(m.advice(), '')
        m = self.fly((1080, 1920, 3), lambda t: 3.0 if t < 70 else 5.5, 70)
        self.assertIn('Set the highest rate', m.advice())
        m = self.fly((1080, 1920, 3), lambda t: 3.0 if t < 70 else 5.5, 85)
        self.assertEqual(m.advice(), '')

    def test_the_window_may_read_while_the_engine_writes(self):
        import threading
        m, wrong, on = FeedMeter(URL, self.state), [], [True]

        def read():
            while on[0]:
                try:
                    m.words(), m.advice()
                except Exception as error:              # noqa: BLE001
                    wrong.append(error)
        t = threading.Thread(target=read)
        t.start()
        try:
            self.fly((1080, 1920, 3), lambda t: 5.5, 60, meter=m)
        finally:
            on[0] = False
            t.join()
        self.assertEqual(wrong, [])

    def test_a_wait_and_repeated_pictures_are_said_under_more(self):
        m = self.fly((1080, 1920, 3), lambda t: 5.5, 20, gap=(14.0, 16.0), again=5)
        self.assertAlmostEqual(m.pictures()[1], 2.0, delta=0.1)
        self.assertIn('longest wait 2.0 s', m.words()[1])
        self.assertIn('20 % repeated', m.words()[1])

    def test_a_new_connection_starts_the_count_again(self):
        m = self.fly((1080, 1920, 3), lambda t: 6.0, 20)
        self.fly((1080, 1920, 3), lambda t: 6.0, 6, start=1021.0, meter=m, session='b')
        self.assertAlmostEqual(m.rate(), 6.0, delta=0.4)
        self.assertGreater(m.rate(), 0.0)

    def test_without_the_media_server_the_rate_is_not_known_and_not_guessed(self):
        m = self.fly((1080, 1920, 3), lambda t: 1.0, 20, url='rtmp://192.168.1.9/live/x')
        self.assertIsNone(m.rate())
        self.assertIn('rate not known', m.words()[0])
        self.assertEqual(m.advice(), '')
        self.assertIn('Set 1080p', self.fly((720, 1280, 3), lambda t: 1.0, 5, start=1100.0, url='rtmp://192.168.1.9/live/x').advice())

    def test_old_foreign_and_broken_counts_are_not_used(self):
        s = Server(URL, self.state)
        self.assertIsNone(s.read(10.0))                         # no file
        self.server(10.0, 5)
        self.assertEqual(s.read(10.5), ('a', 10.0, 5.0))
        self.assertIsNone(s.read(20.0))                         # the server has stopped
        self.server(10.0, 5, stream='/live/other')
        self.assertIsNone(s.read(10.0))
        for text in ('', '{', '[]', '{"publisher": null, "updated_at_ms": 10000}', '{"publisher": {}, "updated_at_ms": 10000, "stream_path": "/live/mavic3"}'):
            self.state.write_text(text)
            self.assertIsNone(s.read(10.0), text)


class Window(unittest.TestCase):
    """The window with a live feed behind it."""

    def test_the_pilot_is_told_once(self):
        import time
        from types import SimpleNamespace
        from unittest import mock
        import numpy as np
        import one_vision_app as app
        import one_vision_feed as feed
        from one_vision_engine import Vision
        from one_vision_tracks import Seen
        frame = np.zeros((72, 128, 3), np.uint8)
        engine = SimpleNamespace(warning='', device='cpu', target=None, repeated=False, turns=False, close=lambda: None,
                                 clear=SimpleNamespace(max_width=1920))
        engine.process = lambda f, t: Vision(f, f, [Seen(1, 64, 36, 5, 0, 0, 9, False, 1)], None, None, 1.0, True, np.zeros((0, 3)),
                                             stamp=t, motion=np.eye(3))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(app, 'Memory'), mock.patch.object(feed, 'STATE', self_state(d)):
            s = app.Session(engine=engine, captures=Path(d) / 'c', look='natural')
            s.governed = False
            s.source = SimpleNamespace(live=True, name='rtmp://10.0.0.1/live/x', inner=SimpleNamespace(times=[]))
            said = []
            s.notice = lambda word, seconds=0: said.append(word)
            now = time.time()
            for i in range(30):
                s.source.inner.times.append((now - 30 + i, 0.0, 1))
                s.process(frame + i, now - 30 + i)
            self.assertEqual(len(said), 1, said)
            self.assertIn('Set 1080p', said[0])
            s.saver.close()


def self_state(folder):
    return Path(folder) / 'none.json'


if __name__ == '__main__':
    unittest.main()
