"""Fixed-schema float64 recording for producers that fill complete samples."""
import operator

import numpy as np

from .recording import NumericRecorder


class BulkRecorder:
    """Reserve a writable row, fill every channel, then commit the sample.

    Schema validation happens once. Producers own completeness of each row;
    unfilled cells are NaN, never uninitialized memory. Rows must not be retained
    or mutated after commit. Sealing returns read-only column views and prevents
    further recording. Multiple blocks are compacted once on sealing.
    """

    def __init__(self, clock, schema, name="", *, block_size=4096):
        names = tuple(schema)
        if (not names or any(not isinstance(n, str) or not n.strip() for n in names)
                or len(set(names)) != len(names)):
            raise ValueError("schema must contain unique nonempty channel names")
        block_size = operator.index(block_size)
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.clock, self.name = clock, name
        self.schema = names
        self.offsets = {name: i for i, name in enumerate(names)}
        self._block_size = block_size
        self._blocks = []
        self._count = 0
        self._pending = False
        self._sealed = False
        self._data = None

    def begin_sample(self):
        if self._sealed or self._pending:
            raise RuntimeError("recording is sealed or a sample is already pending")
        index = self._count % self._block_size
        if index == 0:
            self._blocks.append(np.full((self._block_size, len(self.schema) + 2),
                                        np.nan, dtype=np.float64))
        row = self._blocks[-1][index]
        row[0], row[1] = self.clock.simTime, self.clock.realTime
        self._pending = True
        return row[2:]

    def commit_sample(self):
        if self._sealed or not self._pending:
            raise RuntimeError("no writable sample is pending")
        self._count += 1
        self._pending = False

    def traceNames(self):
        return list(self.schema)

    def arrays(self):
        if self._pending:
            raise ValueError("cannot seal an uncommitted sample")
        if not self._sealed:
            if not self._blocks:
                self._data = np.empty((0, len(self.schema) + 2), dtype=np.float64)
            elif len(self._blocks) == 1:
                self._data = self._blocks[0][:self._count]
            else:
                remaining = self._count - (len(self._blocks) - 1) * self._block_size
                self._data = np.concatenate([*self._blocks[:-1], self._blocks[-1][:remaining]])
            self._blocks.clear()
            self._data.flags.writeable = False
            self._sealed = True
        return self._data[:, 0], self._data[:, 1], {
            name: self._data[:, index + 2] for index, name in enumerate(self.schema)}

    # Persistence uses the same numeric archive and legacy dictionary contracts.
    toDict = NumericRecorder.toDict
    writeCSV = NumericRecorder.writeCSV
    writeNPZ = NumericRecorder.writeNPZ
    readNPZ = staticmethod(NumericRecorder.readNPZ)
