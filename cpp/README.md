# pyTVC C++ Core

This directory contains the embedded-oriented C++ implementation of the pyTVC
simulation kernel. The core design rule is that simulation code must not perform
dynamic allocation. Object ownership is external, collections are fixed-capacity,
and platform features are exposed through replaceable interfaces.

Current constraints:

- no `std::vector`, heap ownership pointers, `std::function`, `new`, or `delete`
  in `cpp/include`
- scalar precision selected with `PYTVC_SCALAR_DOUBLE`
- core output goes through `OutputSink`
- telemetry goes through `TelemetrySink`
- motor data is supplied as fixed-capacity `MotorCurve<N>` tables
- embedded smoke build is checked with `-ffreestanding -fno-exceptions -fno-rtti`

Example embedded compile check:

```sh
arm-none-eabi-g++ -std=c++17 -Icpp/include -DPYTVC_SCALAR_DOUBLE=0 \
  -mcpu=cortex-m33 -mthumb -ffreestanding -fno-exceptions -fno-rtti \
  -c cpp/tests/embedded_compile.cpp -o cpp/build/embedded_compile_float.o
```

The Python bindings should wrap this API from the outside. They should not add
requirements to the simulation core.

## Python Binding Layer

The optional host binding module is `pytvc._pytvc_cpp`, built from
`cpp/bindings/bindings.cpp` through the repository root `setup.py`. The user
facing facade is:

```python
from pytvc.cpp import Vector3, Quaternion, RigidBody, Rocket
```

The binding layer intentionally uses host-side ownership (`shared_ptr`) and
pybind11. Those choices are isolated to `cpp/bindings` and are not part of the
embedded core.

Build from the repository root:

```sh
python -m pip install -e .[bindings]
```

On Windows, Python extension builds require Microsoft C++ Build Tools matching
the running Python installation. The embedded ARM compile checks do not require
MSVC.

For code that can select either implementation, use the shared facade:

```python
from pytvc import get_backend
sim = get_backend("cpp")  # The same constructors work with "python".
fin = sim.Fin(
    position=sim.Vector3(-0.3, 0.04, 0),
    dragFunction=lambda aoa, speed, state: 0.1,
    liftFunction=lambda aoa, speed, state: 2.0 * aoa,
    presFunction=lambda state: 1.225,
    area=0.002,
    angle=0.0,
)
```

The facade adapts Python callbacks and telemetry while all integration and
actor force calculations run in C++. Native coefficient/pressure/area model
constructors and snake-case methods remain available. Custom `Actor` subclasses
may override `getForce`, `getTorque`, and `getMass`, or the older `force`,
`torque`, and `mass` methods; the older names take precedence if both are defined.

The host extension uses double precision and fixed limits of 64 actors per
rocket, 16 fins per can, 16 brakes per can, 8 motors per mount, and 1024 motor
curve points. Embedded applications can choose their own template capacities
and scalar precision. Float builds are checked with precision-appropriate
tolerances, not expected to match Python double precision bit for bit.

See the [root README](../README.md) for shared physics conventions, validation,
remaining API differences, and the Python parity tests. To run the standalone
core checks on a host with GCC:

```sh
g++ -std=c++17 -Icpp/include cpp/tests/core_tests.cpp -o cpp/build/core_tests
cpp/build/core_tests
```

Create `cpp/build` first if it does not exist. Add
`-DPYTVC_SCALAR_DOUBLE=0` to exercise the float core.
