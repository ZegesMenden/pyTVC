import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pytvc.recording import NumericRecorder
from pytvc.telemetry import SimClock
from pytvc import get_backend


class TestNumericRecorder(unittest.TestCase):
    def make_recording(self):
        clock = SimClock()
        recorder = NumericRecorder(clock)
        child = recorder.namespace("control")
        for value in (0.0, -1.2345678901234567, float("nan")):
            clock.advance(0.001)
            recorder.begin_sample()
            recorder.logScalar("position_x", value)
            child.logScalar("command", -value)
        return recorder

    def test_binary_roundtrip_and_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            recording = self.make_recording()
            for compressed in (False, True):
                path = Path(temp) / f"{compressed}.npz"
                recording.writeNPZ(path, compressed=compressed)
                restored = NumericRecorder.readNPZ(path)
                t, rt, columns = restored.arrays()
                expected_t, expected_rt, expected = recording.arrays()
                np.testing.assert_array_equal(t, expected_t)
                np.testing.assert_array_equal(rt, expected_rt)
                for name in columns:
                    np.testing.assert_array_equal(columns[name], expected[name])
                    self.assertFalse(columns[name].flags.writeable)
                restored.writeCSV(Path(temp) / "telemetry.csv")
                with (Path(temp) / "telemetry.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 3)
                self.assertEqual(float(rows[1]["position_x"]), expected["position_x"][1])

    def test_schema_and_sample_validation(self):
        recorder = NumericRecorder(SimClock())
        with self.assertRaises(RuntimeError):
            recorder.logScalar("x", 1)
        recorder.begin_sample()
        recorder.logScalar("x", 1)
        with self.assertRaises(ValueError):
            recorder.logScalar("x", 2)
        recorder.begin_sample()
        with self.assertRaises(ValueError):
            recorder.logScalar("new", 2)
        with self.assertRaises(ValueError):
            recorder.arrays()
        recorder.logScalar("x", 2)
        recorder.arrays()
        with self.assertRaises(RuntimeError):
            recorder.begin_sample()

    def test_archive_rejects_misaligned_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.npz"
            self.make_recording().writeNPZ(path)
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            arrays["trace_0"] = arrays["trace_0"][:-1]
            np.savez(path, **arrays)
            with self.assertRaises(ValueError):
                NumericRecorder.readNPZ(path)


class TestOptionalHistory(unittest.TestCase):
    def test_disabled_history_preserves_forces_and_can_be_reenabled(self):
        for name in ("python", "cpp"):
            try:
                api = get_backend(name)
            except ImportError:
                continue
            state = api.RigidBody(1, api.Vector3(1, 1, 1), api.Vector3(10, 0, 0),
                                  api.Vector3(10, 0, 1), api.Quaternion(), api.Vector3())
            fins = [api.Fin(api.Vector3(), lambda *a: .2, lambda *a: .1,
                            lambda *a: 1.225, .01, 0) for _ in range(2)]
            fins[1].setForceHistoryEnabled(False)
            for time in (.01, .02):
                for fin in fins:
                    fin.update(state, time)
                self.assertEqual(tuple(fins[0].getForce()), tuple(fins[1].getForce()))
            self.assertEqual(len(fins[0].liftForces), 2)
            self.assertEqual(len(fins[1].liftForces), 0)
            fins[1].setForceHistoryEnabled(True)
            fins[1].update(state, .03)
            self.assertEqual(len(fins[1].liftForces), 1)


if __name__ == "__main__":
    unittest.main()
