<h1 align="center">pyTVC</h1>
<h3 align="center">rocket flight simulator written in python</h3>

## Select a simulation backend

```python
from pytvc import get_backend

sim = get_backend("python")  # Use "cpp" for the compiled C++ implementation.
v = sim.Vector3
rocket = sim.Rocket(
    dryMass=1.0,
    inertia=v(0.01, 0.1, 0.1),
    position=v(10, 0, 0),
    velocity=v(),
    rotation=sim.Quaternion(),
    rotVel=v(),
)
rocket.enableLogging()
rocket.update(0.01)
print(rocket.getRigidBody().position, rocket.getAccel())
```

`pytvc.python` and `pytvc.cpp` expose the common `Vector3`, `Quaternion`,
`RigidBody`, `Rocket`, actor, motor, and telemetry APIs. Select a backend once
for each simulation and construct its vectors, quaternions, and actors from
that namespace. Objects from different backends are not interchangeable.
Legacy pure-Python module imports remain available.

The common actor constructors accept Python callbacks, including
`Fin(position, dragFunction, liftFunction, presFunction, area, angle)` and
`RocketBody(position, dragFunction, liftFunction, presFunction, areaFunction)`.
`presFunction(state)` returns air density in kg/m³. Both backends support
`Motor(file)`, `MotorCurve()`, `MotorMount(motors)`, `igniteMotor(index, time)`,
`Rocket.addActor`, `getRigidBody`, `getInertia`, `setInertia`, `getClock`,
`enableLogging`, and `getLog`. C++ also retains its native model-object API.

Build/install the compiled backend as described in [cpp/README.md](cpp/README.md).
Selecting `cpp` without the extension raises an informative import error;
it does not silently switch to Python.

## Shared physics conventions

- World X is vertical. Rocket actor forces, torques, and mounting positions use
  body coordinates. `RocketBody.getLift()` and `getDrag()` report world forces;
  its `getForce()` reports the corresponding body-frame sum.
- Principal inertias are body-axis values. Angular velocity is stored in world
  coordinates. Both backends apply Euler's rigid-body equation, including the
  gyroscopic term, in body coordinates.
- Changing body mass updates inverse mass. `setInertia` updates the simulated
  body. State constructor inputs are copied, and rigid-body state getters expose
  live mutable vectors. `getAccel()` reports the last completed step.
- Motor thrust is zero before ignition; motor mass remains at its initial value
  until ignition and its final sampled value after burnout. Fin density comes
  from the supplied callback. Zero-area fins produce zero force.
- Spin cans calculate airflow from the current relative spin rate and apply
  the equal-and-opposite bearing reaction to the rocket. Each actor object is
  registered only once.
- Invalid mass, principal inertia, time steps, and non-finite actor outputs
  raise errors. Negative airbrake drag coefficients are clamped to zero.

Both implementations retain the existing first-order integration order and
ground acceleration clamp. There is no new collision/contact solver or adaptive
time stepping. Reduce the step size to check convergence for your simulation;
matching two implementations does not establish the accuracy of aerodynamic
coefficients or other supplied models. Small floating-point differences remain.
Python's optional Numba kernels disable fastmath to reduce these differences.

For portable code, provide explicit TVC callbacks and avoid depending on aliasing
of actor constructor vectors: some Python actors retain input references while
C++ copies them. Division by zero and omitted TVC callbacks also still have
backend-specific behavior. The C++ host binding has fixed collection capacities
documented in [cpp/README.md](cpp/README.md).

## Verification

For fixed-schema numeric telemetry, `pytvc.recording.NumericRecorder` avoids
per-value entry objects. Call `begin_sample()` once per step, then `logScalar`,
`logVector`, or `logQuaternion` for each column. `namespace(prefix)` shares the
same buffers. Every sample must contain every established column exactly once.
`arrays()` seals recording and returns read-only float64 views of simulation time,
wall time, and named columns. `toDict()` provides legacy lists on demand.
`writeNPZ(path, compressed=False)` and `readNPZ(path)` support lossless numeric
archives without pickle; `writeCSV(path)` streams rows. Existing `Logger` behavior
is unchanged.

For bulk producers, `pytvc.bulk_recording.BulkRecorder(clock, schema)` registers an
ordered channel schema once and allocates contiguous float64 blocks (4096 rows
by default). `begin_sample()` returns a writable channel row; fill every channel
and call `commit_sample()`. Unfilled cells are NaN. Do not retain or mutate rows
after committing. `arrays()` seals the recorder, compacts multiple blocks once,
and returns read-only column views. These views can be strided. The same NPZ,
CSV, and dictionary export interfaces remain available. Loading an NPZ returns
a sealed `NumericRecorder`; the archive schema is unchanged.

The host C++ API exposes `pytvc.cpp.TelemetryCapturePlan(width)`. Register body,
actor, fin, spin-can, and aerodynamic-body spans once with `add_body`, `add_actor`,
`add_fin`, `add_spin`, and `add_aero_body`. Their widths are 23, 7, 14, 2, and 13
float64 values respectively; `add_fin_angle` writes one value. The plan retains
registered objects. `add_flow(fin, body)` optionally registers two scratch values
(local angle of attack in radians and flow speed). `capture(row, flow)` requires
writable, contiguous float64 vectors of the registered sizes and fills state
directly in native code. Empty flow registration uses an empty float64 vector.
Capture does not advance the simulation. This facility is in the host bindings,
so it adds no allocation or Python dependency to the embedded C++ core.

Rebuild the extension after updating these bindings (`python -m pip install
--no-deps -e .`). Native diagnostic angle calculations can differ from NumPy by
floating-point rounding; physics and coefficient callbacks are unchanged.

Actors support `setForceHistoryEnabled(False)` to skip unused historical force
copies while retaining current forces. Fin/airbrake cans propagate the setting to
their current children. History collection defaults to enabled on both backends;
disabling it preserves previously collected entries.

```sh
python -m pytest pytvc -q -p no:cacheprovider
```

`test_backend_parity.py` compares trajectories, callbacks, live state, motor
timing, aerodynamic forces, and complete telemetry between backends. Analytical
and conservation/convergence checks independently exercise the rigid-body
equations. Native parity tests are skipped when the extension is unavailable.
