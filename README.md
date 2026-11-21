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

```sh
python -m pytest pytvc -q -p no:cacheprovider
```

`test_backend_parity.py` compares trajectories, callbacks, live state, motor
timing, aerodynamic forces, and complete telemetry between backends. Analytical
and conservation/convergence checks independently exercise the rigid-body
equations. Native parity tests are skipped when the extension is unavailable.
