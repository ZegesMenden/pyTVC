"""Synchronous float64 telemetry, with shared timestamps and binary persistence.

The generic Logger remains available for asynchronous and mixed-type records.
Record one value per registered trace between begin_sample() calls. The first
sample establishes the schema; later samples must contain exactly that schema.
"""
from array import array
import csv
import json
from pathlib import Path

import numpy as np

from .telemetry import Logger


class NumericRecorder:
    def __init__(self, clock, name=""):
        self.clock = clock
        self.name = name
        self._times = array("d")
        self._real_times = array("d")
        self._columns = {}
        self._count = 0
        self._sealed = False

    def begin_sample(self):
        if self._sealed:
            raise RuntimeError("recording is sealed")
        self._times.append(self.clock.simTime)
        self._real_times.append(self.clock.realTime)
        self._count += 1

    def logScalar(self, name, value):
        if self._sealed or not self._count:
            raise RuntimeError("begin_sample must precede recording")
        column = self._columns.get(name)
        if column is None:
            if self._count != 1 or not isinstance(name, str) or not name.strip():
                raise ValueError("trace schema must be established in the first sample")
            column = self._columns[name] = array("d")
        if len(column) != self._count - 1:
            raise ValueError(f"trace {name!r} must have exactly one value per sample")
        column.append(float(value))

    logVector = Logger.logVector
    logQuaternion = Logger.logQuaternion
    logEuler = Logger.logEuler

    def namespace(self, prefix):
        return _Namespace(self, prefix)

    def traceNames(self):
        return list(self._columns)

    def arrays(self):
        """Seal recording and return read-only float64 views without copying."""
        if any(len(column) != self._count for column in self._columns.values()):
            raise ValueError("incomplete telemetry sample")
        self._sealed = True
        def view(values):
            result = np.frombuffer(values, dtype=np.float64)
            result.flags.writeable = False
            return result
        return view(self._times), view(self._real_times), {
            name: view(column) for name, column in self._columns.items()}

    def toDict(self):
        times, real_times, columns = self.arrays()
        t, rt = times.tolist(), real_times.tolist()
        return {name: {"format": "NUMBER", "sim_time": t.copy(),
                       "real_time": rt.copy(), "values": values.tolist()}
                for name, values in columns.items()}

    def writeCSV(self, path):
        times, real_times, columns = self.arrays()
        names = sorted(columns)
        with open(path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sim_time", "real_time", *names])
            writer.writerows(zip(times, real_times, *(columns[name] for name in names)))

    def writeNPZ(self, path_or_stream, *, compressed=False):
        times, real_times, columns = self.arrays()
        schema = json.dumps({"version": 1, "names": list(columns)}, ensure_ascii=False).encode("utf-8")
        values = {"schema": np.frombuffer(schema, dtype=np.uint8),
                  "sim_time": times, "real_time": real_times}
        values.update({f"trace_{i}": column for i, column in enumerate(columns.values())})
        save = np.savez_compressed if compressed else np.savez
        # A stream prevents numpy from appending .npz to temporary filenames.
        if isinstance(path_or_stream, (str, Path)):
            with open(path_or_stream, "wb") as stream:
                save(stream, **values)
        else:
            save(path_or_stream, **values)

    @classmethod
    def readNPZ(cls, path):
        """Load only numeric arrays and UTF-8 schema; never deserialize pickle."""
        try:
            with np.load(path, allow_pickle=False) as saved:
                schema_array = saved["schema"]
                if schema_array.dtype != np.uint8 or schema_array.ndim != 1:
                    raise ValueError("invalid telemetry schema")
                schema = json.loads(schema_array.tobytes().decode("utf-8"))
                names = schema["names"]
                if (schema["version"] != 1 or not isinstance(names, list) or not names
                        or any(not isinstance(n, str) or not n.strip() for n in names)
                        or len(names) != len(set(names))):
                    raise ValueError("invalid telemetry schema")
                keys = {"schema", "sim_time", "real_time", *(f"trace_{i}" for i in range(len(names)))}
                if set(saved.files) != keys:
                    raise ValueError("telemetry arrays do not match schema")
                times, real_times = saved["sim_time"], saved["real_time"]
                columns = [saved[f"trace_{i}"] for i in range(len(names))]
                if any(a.dtype != np.float64 or a.ndim != 1 or len(a) != len(times)
                       for a in [times, real_times, *columns]):
                    raise ValueError("telemetry arrays must be aligned float64 vectors")
                if (not np.all(np.isfinite(times)) or not np.all(np.isfinite(real_times))
                        or np.any(np.diff(times) <= 0)):
                    raise ValueError("invalid telemetry timestamps")
                result = cls(None, Path(path).stem)
                result._times = array("d", times)
                result._real_times = array("d", real_times)
                result._columns = {n: array("d", a) for n, a in zip(names, columns)}
                result._count = len(times)
                result._sealed = True
                return result
        except (KeyError, TypeError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("invalid numeric telemetry archive") from error


class _Namespace:
    def __init__(self, recorder, prefix):
        self._recorder = recorder
        self._prefix = prefix + "/"

    def logScalar(self, name, value):
        self._recorder.logScalar(self._prefix + name, value)

    logVector = Logger.logVector
    logQuaternion = Logger.logQuaternion
    logEuler = Logger.logEuler
