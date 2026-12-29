import io
import os
import unittest
from unittest.mock import patch

import app
from counter import LineCounter


class CountingTests(unittest.TestCase):
    def test_two_directions(self):
        self.assertEqual(app.demo()["by_class_direction"], {"bus/up": 1, "car/down": 1})

    def test_jitter_and_return(self):
        c = LineCounter()
        for f, y in enumerate([.1, .54, .56, .54, .56, .7, .1, .7]):
            c.step(f, [(1, "car", y)])
        self.assertEqual(c.summary()["total"], 1)

    def test_first_seen_inside_band(self):
        c = LineCounter()
        for f, y in enumerate([.55, .8, .88]):
            c.step(f, [(1, "truck", y)])
        self.assertEqual(c.summary()["total"], 0)

    def test_ghost_track_expires(self):
        c = LineCounter(ttl=3)
        c.step(1, [(1, "car", .2)])
        self.assertFalse(c.step(6, [(1, "car", .9)]))

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            LineCounter(line=1)
        with self.assertRaises(ValueError):
            LineCounter().step(1, [(1, "car", .2), (1, "car", .3)])

    @unittest.skipUnless(os.getenv("CI_INTEGRATION"), "requires OpenCV")
    def test_video_processing(self):
        import cv2
        import numpy as np
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            video = str(Path(td) / "test.avi")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
            for _ in range(2):
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()
            stream = cv2.VideoCapture(video)
            sink = io.StringIO()
            try:
                with patch("app.detect", side_effect=[[(9, "bus", [3, 1, 15, 10])],
                                                     [(9, "bus", [3, 45, 15, 62])]]):
                    result = app.process(stream, None, LineCounter(), sink=sink)
            finally:
                stream.release()
            self.assertEqual(result["total"], 1)
            self.assertIn("down", sink.getvalue())

    @unittest.skipUnless(os.getenv("CI_INTEGRATION"), "requires Ultralytics")
    def test_yolo_tracking_interface(self):
        import numpy as np
        from ultralytics import YOLO
        # Build the architecture without pretrained weights. No recognition claim.
        model = YOLO("yolov8n.yaml")
        self.assertIsInstance(app.detect(model, np.zeros((96, 96, 3), np.uint8), .99), list)
