import gc
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pytvc.bulk_recording import BulkRecorder
from pytvc.recording import NumericRecorder
from pytvc.telemetry import SimClock


class TestBulkRecorder(unittest.TestCase):
    def test_blocks_views_and_archive_contract(self):
        clock = SimClock()
        recorder = BulkRecorder(clock, ("x", "y"), block_size=2)
        for i in range(5):
            clock.advance(.1)
            row = recorder.begin_sample()
            row[:] = (i, -i)
            recorder.commit_sample()
        times, wall, columns = recorder.arrays()
        np.testing.assert_array_equal(columns["x"], np.arange(5))
        self.assertFalse(columns["x"].flags.writeable)
        self.assertFalse(times.flags.writeable)
        self.assertTrue(np.shares_memory(columns["x"], recorder._data))
        with tempfile.TemporaryDirectory() as temp:
            for compressed in (False, True):
                path = Path(temp) / "data.npz"
                recorder.writeNPZ(path, compressed=compressed)
                t, w, restored = NumericRecorder.readNPZ(path).arrays()
                np.testing.assert_array_equal(t, times)
                np.testing.assert_array_equal(w, wall)
                for name in columns:
                    np.testing.assert_array_equal(restored[name], columns[name])
            recorder.writeCSV(Path(temp) / "data.csv")
        self.assertEqual(recorder.traceNames(), ["x", "y"])
        self.assertEqual(recorder.toDict()["y"]["values"], [0, -1, -2, -3, -4])
        with self.assertRaises(RuntimeError):
            recorder.begin_sample()

    def test_schema_and_transaction_validation(self):
        for schema in ((), ("x", "x"), ("",), (1,)):
            with self.assertRaises(ValueError):
                BulkRecorder(SimClock(), schema)
        recorder = BulkRecorder(SimClock(), ("x",), block_size=1)
        with self.assertRaises(RuntimeError):
            recorder.commit_sample()
        row = recorder.begin_sample()
        self.assertTrue(np.isnan(row[0]))
        with self.assertRaises(RuntimeError):
            recorder.begin_sample()
        with self.assertRaises(ValueError):
            recorder.arrays()
        recorder.commit_sample()
        recorder.arrays()
        empty = BulkRecorder(SimClock(), ("x",))
        self.assertEqual(len(empty.arrays()[0]), 0)


class TestNativeCapture(unittest.TestCase):
    def setUp(self):
        try:
            from pytvc import cpp
            from pytvc._pytvc_cpp import TelemetryCapturePlan
        except ImportError:
            self.skipTest("native capture extension not built")
        self.api, self.plan_class = cpp, TelemetryCapturePlan

    def test_body_capture_lifetime_and_buffer_validation(self):
        a = self.api
        body = a.RigidBody(2, a.Vector3(1, 2, 3), a.Vector3(10, 2, 3),
                           a.Vector3(4, 5, 6), a.Quaternion(), a.Vector3(.1, .2, .3))
        plan = self.plan_class(23)
        plan.add_body(body, 0)
        with self.assertRaises(ValueError):
            plan.add_body(body, 0)
        row, flow = np.empty(23), np.empty(0)
        plan.capture(row, flow)
        np.testing.assert_array_equal(row[:6], [10, 2, 3, 4, 5, 6])
        self.assertEqual(row[19], 2)
        body.position.x = 20
        plan.capture(row, flow)
        self.assertEqual(row[0], 20)
        del body
        gc.collect()
        plan.capture(row, flow)  # The plan keeps registered native owners alive.
        for bad in (np.empty(22), np.empty((1, 23)), np.empty(46)[::2], np.empty(23, dtype=np.float32)):
            with self.assertRaises((TypeError, ValueError)):
                plan.capture(bad, flow)
        row.flags.writeable = False
        with self.assertRaises(ValueError):
            plan.capture(row, flow)
        with self.assertRaises(ValueError):
            plan.capture(np.empty(23), np.empty(2))


if __name__ == "__main__":
    unittest.main()
