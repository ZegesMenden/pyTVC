"""Differential tests for the Python API and optional double-precision C++ core.

Run after rebuilding the extension: python -m unittest pytvc.test_backend_parity
These checks compare independently constructed states, never shared inputs.
"""

import importlib.util
import math
import unittest
from types import SimpleNamespace

from pytvc import get_backend
from pytvc import actor, rigidBody, rocket
from pytvc.motor import Motor


if importlib.util.find_spec("pytvc._pytvc_cpp") is None:
    cpp = None
else:
    from pytvc import cpp

python = SimpleNamespace(
    Vector3=rigidBody.Vector3,
    Quaternion=rigidBody.Quaternion,
    RigidBody=rigidBody.RigidBody,
    Rocket=rocket.Rocket,
)


def make_state(api, *, rocket_state=False, altitude=100.0, speed=0.0):
    cls = api.Rocket if rocket_state else api.RigidBody
    return cls(
        2.0, api.Vector3(0.2, 1.5, 1.7),
        api.Vector3(altitude, 0.0, 0.0), api.Vector3(speed, 0.0, 0.0),
        api.Quaternion(), api.Vector3(),
    )


@unittest.skipIf(cpp is None, "optional C++ extension is not built")
class TestBackendParity(unittest.TestCase):
    def assert_components_close(self, left, right, tolerance=1e-11):
        left, right = tuple(left), tuple(right)
        self.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            self.assertTrue(math.isfinite(a) and math.isfinite(b), (a, b))
            self.assertTrue(math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance), (a, b))

    def assert_states_close(self, left, right):
        for field in ("position", "velocity", "rotation", "rotVel", "inertia"):
            self.assert_components_close(getattr(left, field), getattr(right, field))
        self.assertAlmostEqual(left.mass, right.mass, places=12)
        self.assert_components_close(left.getAccel(), right.getAccel())

    def test_host_binding_uses_double_precision(self):
        self.assertTrue(cpp.SCALAR_DOUBLE)

    def test_mass_assignment_changes_force_acceleration(self):
        states = [make_state(api) for api in (python, cpp)]
        for api, state in zip((python, cpp), states):
            state.mass = 4.0
            self.assertEqual(state.inv_mass, 0.25)
            state.applyForce(api.Vector3(12, 0, 0), api.Vector3())
            state.update(0.1)
            self.assertAlmostEqual(state.getAccel().x, 3.0)
            self.assertAlmostEqual(state.velocity.x, 0.3)
        self.assert_states_close(*states)

    def test_resting_rocket_stays_on_ground(self):
        rockets = [make_state(api, rocket_state=True, altitude=0.0) for api in (python, cpp)]
        for vehicle in rockets:
            for _ in range(100):
                vehicle.update(0.01)
            self.assert_components_close(vehicle.getRigidBody().position, (0, 0, 0))
            self.assert_components_close(vehicle.getRigidBody().velocity, (0, 0, 0))
            self.assert_components_close(vehicle.getAccel(), (0, 0, 0))
        self.assert_states_close(*(vehicle.getRigidBody() for vehicle in rockets))

    def test_free_fall_and_reported_acceleration(self):
        rockets = [make_state(api, rocket_state=True) for api in (python, cpp)]
        for _ in range(100):
            for vehicle in rockets:
                vehicle.update(0.01)
                self.assert_components_close(vehicle.getAccel(), (-9.806, 0, 0))
            self.assert_states_close(*(vehicle.getRigidBody() for vehicle in rockets))
        self.assertAlmostEqual(rockets[0].getRigidBody().velocity.x, -9.806, places=10)

    def test_python_acceleration_telemetry(self):
        vehicle = make_state(python, rocket_state=True)
        vehicle.enableLogging()
        vehicle.update(0.01)
        trace = vehicle.getLog().toDict()["accel_x"]
        self.assertEqual(trace["values"], [-9.806])

    def test_combined_forces_and_rotations(self):
        states = [make_state(api) for api in (python, cpp)]
        for api, state in zip((python, cpp), states):
            state.rotation = api.Quaternion.fromEulerAngles(api.Vector3(0.2, -0.3, 0.4))
            state.rotVel = api.Vector3(0.3, -0.5, 0.2)
        for step in range(200):
            for api, state in zip((python, cpp), states):
                state.applyForce(api.Vector3(1, -0.4, 0.2), api.Vector3(0.1, 0, 0.2))
                state.applyLocalForce(api.Vector3(2, 0.3, -0.7), api.Vector3(-0.4, 0.1, 0))
                state.applyLocalTorque(api.Vector3(0.01, 0.02, -0.01))
                state.update(0.001)
            with self.subTest(step=step):
                self.assert_states_close(*states)

    def test_motor_interpolation_and_burn_trajectory(self):
        points = [(0.0, 0.0, 200.0), (0.1, 30.0, 180.0), (0.8, 20.0, 20.0), (1.0, 0.0, 0.0)]
        py_motor = Motor.__new__(Motor)
        py_motor._points = [dict(zip(("time", "thrust", "mass"), point)) for point in points]
        cpp_motor = cpp.MotorCurve()
        for point in points:
            cpp_motor.add_point(*point)
        for time in (-0.1, 0.0, 0.05, 0.1, 0.3, 0.8, 1.0, 1.1):
            self.assertAlmostEqual(py_motor.GetThrust(time), cpp_motor.GetThrust(time), places=12)
            self.assertAlmostEqual(py_motor.GetMass(time), cpp_motor.GetMass(time), places=12)

        py_mount = actor.MotorMount(py_motor)
        cpp_mount = cpp.MotorMount()
        cpp_mount.add_motor(cpp_motor)
        rockets = [make_state(api, rocket_state=True, altitude=0.0) for api in (python, cpp)]
        for vehicle, mount in zip(rockets, (py_mount, cpp_mount)):
            mount.igniteMotor(0, 0.0)
            vehicle.addActor(mount)
        for step in range(200):
            for vehicle in rockets:
                vehicle.update(0.01)
            with self.subTest(step=step):
                self.assert_states_close(*(vehicle.getRigidBody() for vehicle in rockets))

    def test_fin_uses_density_callback(self):
        for density in (0.0, 0.4, 1.225, 2.0):
            py_fin = actor.Fin(python.Vector3(), lambda *args: 0.5, lambda *args: 2.0,
                               lambda state: density, 1.0, 0.0)
            cpp_fin = cpp.Fin(cpp.Vector3(), cpp.ConstantAero(2.0, 0.5),
                             cpp.ConstantPressure(density), 1.0, 0.0)
            for api, fin in zip((python, cpp), (py_fin, cpp_fin)):
                fin.update(make_state(api, speed=10.0), 0.0)
                self.assert_components_close(fin.getForce(), (-25 * density, 0, 100 * density))
            self.assert_components_close(py_fin.getForce(), cpp_fin.getForce())

    def test_body_drag_has_correct_frame_on_tilted_rocket(self):
        py_aero = actor.RocketBody(python.Vector3(), lambda *args: 0.5,
                                  lambda *args: 0.0, lambda state: 1.2, lambda *args: 0.1)
        cpp_aero = cpp.RocketBody(cpp.Vector3(), cpp.ConstantAero(0.0, 0.5),
                                 cpp.ConstantPressure(1.2), cpp.ConstantArea(0.1))
        rockets = [make_state(api, rocket_state=True, speed=10.0) for api in (python, cpp)]
        for api, vehicle, aero in zip((python, cpp), rockets, (py_aero, cpp_aero)):
            state = vehicle.getRigidBody()
            state.rotation = api.Quaternion.fromEulerAngles(api.Vector3(0.2, 0.4, 0.7))
            vehicle.addActor(aero)
            vehicle.update(0.01)
            self.assert_components_close(aero.getDrag(), (-3.0, 0, 0))
            self.assert_components_close(state.rotation.rotate(aero.getForce()), (-3.0, 0, 0))
            self.assert_components_close(vehicle.getAccel(), (-11.306, 0, 0))
        self.assert_states_close(*(vehicle.getRigidBody() for vehicle in rockets))

    def test_custom_actor_camel_case_callbacks(self):
        vehicles = []
        for api, base in ((python, actor.Actor), (cpp, cpp.Actor)):
            class CustomActor(base):
                def getForce(self):
                    return api.Vector3(12.0, 0.0, 0.0)

                def getTorque(self):
                    return api.Vector3(0.2, 0.0, 0.0)

                def getMass(self):
                    return 2.0

            vehicle = make_state(api, rocket_state=True)
            vehicle.addActor(CustomActor())
            vehicle.update(0.1)
            self.assertEqual(vehicle.getRigidBody().mass, 4.0)
            self.assert_components_close(vehicle.getAccel(), (-6.806, 0, 0))
            self.assert_components_close(vehicle.getRigidBody().rotVel, (0.1, 0, 0))
            vehicles.append(vehicle)
        self.assert_states_close(*(vehicle.getRigidBody() for vehicle in vehicles))

    def test_cpp_legacy_actor_callbacks_remain_supported(self):
        class CustomActor(cpp.Actor):
            def force(self):
                return cpp.Vector3(12.0, 0.0, 0.0)

            def torque(self):
                return cpp.Vector3(0.2, 0.0, 0.0)

            def mass(self):
                return 2.0

        vehicle = make_state(cpp, rocket_state=True)
        vehicle.addActor(CustomActor())
        vehicle.update(0.1)
        self.assert_components_close(vehicle.getAccel(), (-6.806, 0, 0))
        self.assert_components_close(vehicle.getRigidBody().rotVel, (0.1, 0, 0))

    def test_tilted_body_uses_body_principal_inertia(self):
        for api in (python, cpp):
            state = make_state(api)
            state.inertia = api.Vector3(2, 3, 4)
            state.rotation = api.Quaternion.fromEulerAngles(api.Vector3(0, 0, math.pi / 2))
            state.applyLocalTorque(api.Vector3(4, 0, 0))
            state.update(0.1)
            self.assert_components_close(state.rotVel, (0, 0.2, 0))

    def test_torque_free_asymmetric_body_has_gyroscopic_acceleration(self):
        states = []
        for api in (python, cpp):
            state = make_state(api)
            state.inertia = api.Vector3(2, 3, 4)
            state.rotVel = api.Vector3(1, 2, 3)
            state.update(0.001)
            # Euler's equations give alpha = (-3, 2, -0.5) at t=0.
            self.assert_components_close(state.rotVel, (0.997, 2.002, 2.9995))
            states.append(state)
        self.assert_states_close(*states)

    def test_set_inertia_updates_simulated_body(self):
        for api in (python, cpp):
            vehicle = make_state(api, rocket_state=True)
            vehicle.setInertia(api.Vector3(2, 3, 4))
            self.assert_components_close(vehicle.getInertia(), (2, 3, 4))
            vehicle.getRigidBody().applyTorque(api.Vector3(4, 0, 0))
            vehicle.update(0.1)
            self.assert_components_close(vehicle.getRigidBody().rotVel, (0.2, 0, 0))

    def test_negative_airbrake_drag_is_zero(self):
        py_brake = actor.Airbrake(python.Vector3(), 0.0, 1.0, lambda *args: -0.5)
        cpp_brake = cpp.Airbrake(cpp.Vector3(), 0.0, 1.0, cpp.ConstantAero(0, -0.5))
        for api, brake in zip((python, cpp), (py_brake, cpp_brake)):
            brake.setAngle(0.3)
            brake.update(make_state(api, speed=10.0), 0.0)
            self.assert_components_close(brake.getForce(), (0, 0, 0))

    def test_state_copies_inputs_and_exposes_live_vectors(self):
        for api in (python, cpp):
            original = api.Vector3(1, 2, 3)
            state = api.RigidBody(1, api.Vector3(1, 2, 3), original, original,
                                  api.Quaternion(), original)
            original.x = 9
            self.assertEqual(state.position.x, 1)
            live = state.position
            state.position = api.Vector3(4, 5, 6)
            self.assertEqual(live.x, 4)
            state.position += api.Vector3(1, 0, 0)
            self.assertEqual(live.x, 5)
            state.inertia.x = 2
            state.rotVel.zero()
            state.applyTorque(api.Vector3(2, 0, 0))
            state.update(0.1)
            self.assert_components_close(state.rotVel, (0.1, 0, 0))

    def test_duplicate_actor_is_applied_once(self):
        for name in ("python", "cpp"):
            api = get_backend(name)
            class Force(api.Actor):
                def getForce(self):
                    return api.Vector3(10, 0, 0)
            vehicle = make_state(api, rocket_state=True)
            force = Force()
            vehicle.addActor(force)
            vehicle.addActor(force)
            vehicle.update(0.01)
            self.assert_components_close(vehicle.getAccel(), (-4.806, 0, 0))

    def test_invalid_mass_inertia_and_time_steps(self):
        for api in (python, cpp):
            for value in (0.0, -1.0, math.nan, math.inf):
                with self.subTest(backend=api, value=value):
                    state = make_state(api)
                    with self.assertRaises(ValueError):
                        state.mass = value
                    with self.assertRaises(ValueError):
                        state.inertia = api.Vector3(value, 1, 1)
                    with self.assertRaises(ValueError):
                        state.update(value)
                    vehicle = make_state(api, rocket_state=True)
                    with self.assertRaises(ValueError):
                        vehicle.update(value)
                    self.assertEqual(vehicle.time(), 0.0)
                    state.inertia.x = value
                    with self.assertRaises(ValueError):
                        state.update(0.01)

    def test_invalid_actor_outputs_stop_simulation(self):
        for name in ("python", "cpp"):
            api = get_backend(name)
            for field in ("force", "torque", "mass"):
                class InvalidActor(api.Actor):
                    def getForce(self):
                        return api.Vector3(math.nan if field == "force" else 0, 0, 0)

                    def getTorque(self):
                        return api.Vector3(math.inf if field == "torque" else 0, 0, 0)

                    def getMass(self):
                        return math.nan if field == "mass" else 0
                vehicle = make_state(api, rocket_state=True)
                vehicle.addActor(InvalidActor())
                with self.assertRaises(ValueError):
                    vehicle.update(0.01)

    def test_motor_initial_mass_scheduled_ignition_and_burnout(self):
        for name in ("python", "cpp"):
            api = get_backend(name)
            motor = api.MotorCurve()
            motor.add_point(0, 10, 200)
            motor.add_point(1, 0, 50)
            mount = api.MotorMount(motor)
            self.assertEqual(mount.getMass(), 0.2)
            self.assert_components_close(mount.getForce(), (0, 0, 0))
            state = make_state(api)
            mount.update(state, 0.1)
            self.assert_components_close(mount.getForce(), (0, 0, 0))
            mount.igniteMotor(motor, 1.0)
            for time, thrust, mass in ((0.5, 0, 0.2), (1, 10, 0.2), (1.5, 5, 0.125), (3, 0, 0.05)):
                mount.update(state, time)
                self.assert_components_close(mount.getForce(), (thrust, 0, 0))
                self.assertAlmostEqual(mount.getMass(), mass)

    def test_fin_history_resets_current_force_at_zero_flow(self):
        for name in ("python", "cpp"):
            api = get_backend(name)
            fin = api.Fin(api.Vector3(), lambda *args: 0.5, lambda *args: 1,
                          lambda state: 1.2, area=0.1, angle=0)
            state = make_state(api, speed=10)
            fin.update(state, 0.1)
            first = tuple(fin.liftForces[-1])
            state.velocity.zero()
            fin.update(state, 0.2)
            self.assertEqual(len(fin.liftForces), 2)
            self.assertEqual(tuple(fin.liftForces[0]), first)
            self.assert_components_close(fin.liftForces[-1], (0, 0, 0))
            self.assert_components_close(fin.last_drag_body(), (0, 0, 0))

    def test_spin_can_relative_flow_and_bearing_reaction(self):
        for name in ("python", "cpp"):
            api = get_backend(name)
            can = api.SpinCan(api.Vector3(), lambda *args: 1, lambda *args: 0,
                              lambda state: 1.2, area=0.1, radialDistance=0.1,
                              finCount=4, rotationDampingCoefficient=0.5,
                              rotationalInertia=0.1, initialAbsoluteRate=0)
            state = make_state(api)
            state.rotVel.x = 2
            can.update(state, 0.01)
            # Initially stationary fins have no rotational airflow even though
            # the body is rolling. Bearing torques on can and body oppose.
            self.assertAlmostEqual(can.getAerodynamicTorque(), 0.0, places=12)
            self.assertAlmostEqual(can.getBearingTorque(), 1.0, places=12)
            self.assertAlmostEqual(can.getTorque().x, -1.0, places=12)

    def test_same_public_constructors_and_full_telemetry(self):
        vehicles = []
        for name in ("python", "cpp"):
            api = get_backend(name)
            v = api.Vector3
            vehicle = make_state(api, rocket_state=True, speed=10)
            vehicle.getRigidBody().rotation = api.Quaternion.fromEulerAngles(v(0.1, 0.2, -0.1))
            drag = lambda aoa, speed, state: 0.04 + 0.02 * aoa * aoa
            lift = lambda aoa, speed, state: 0.1 * aoa
            density = lambda state: 1.1
            motor = api.MotorCurve()
            motor.add_point(0, 20, 200)
            motor.add_point(0.5, 20, 100)
            motor.add_point(1, 0, 50)
            mount = api.TVCMount(motor, lambda body, time, target, thrust, mass: target,
                                 lambda body, time, output: api.Quaternion.fromEulerAngles(output))
            mount.setTargetAngles(v(0, 0.03, 0.02))
            mount.igniteMotor(0, 0.02)
            # Bind the API into the linkage callback, since both rockets will
            # be stepped after this construction loop finishes.
            mount.linkageFunction(lambda body, time, output, quat=api.Quaternion: quat.fromEulerAngles(output))
            actors = {
                "motor": mount,
                "damping": api.RollDampener(dampingCoefficient=v(-0.01, -0.01, -0.01)),
                "fin": api.Fin(v(-0.2, 0.1, 0), drag, lift, density, 0.001, 0.2),
                "fins": api.FinCan(v(-0.2, 0, 0), drag, lift, density, 0.001, 0.1, 3),
                "spin": api.SpinCan(v(-0.1, 0, 0), drag, lift, density, 0.001, 0.1, 3,
                                    rotationDampingCoefficient=0.001, rotationalInertia=0.1),
                "brakes": api.AirbrakeCan(v(), drag, 0.001, 0.1, 3, lambda: 0.2),
                "body": api.RocketBody(v(), drag, lift, density, lambda *args: 0.01),
            }
            for key, value in actors.items():
                vehicle.addActor(value, name=key)
            vehicle.enableLogging()
            vehicles.append(vehicle)
        for step in range(300):
            for vehicle in vehicles:
                vehicle.update(0.002)
                self.assertEqual(vehicle.time(), vehicle.getClock().simTime)
            with self.subTest(step=step):
                self.assert_states_close(*(vehicle.getRigidBody() for vehicle in vehicles))
        logs = [vehicle.getLog().toDict() for vehicle in vehicles]
        self.assertEqual(set(logs[0]), set(logs[1]))
        for key in logs[0]:
            with self.subTest(trace=key):
                self.assertEqual(logs[0][key]["sim_time"], logs[1][key]["sim_time"])
                self.assertEqual(logs[0][key]["format"], logs[1][key]["format"])
                self.assert_components_close(logs[0][key]["values"], logs[1][key]["values"], tolerance=1e-9)

    def test_each_fin_callback_can_be_replaced_independently(self):
        for name in ("python", "cpp"):
            api = get_backend(name)
            can = api.FinCan(api.Vector3(), lambda *args: 0.5, lambda *args: 0,
                             lambda state: 1.2, 1.0, 0.1, 2)
            first, second = can.getFins()
            first.dragFunction = lambda *args: 1.0
            can.update(make_state(api, speed=10), 0.1)
            self.assertAlmostEqual(first.getForce().x, 2 * second.getForce().x)

    def test_torque_free_energy_and_momentum_errors_converge(self):
        # Conservation laws provide a check independent of matching two copies
        # of the same equations. The retained first-order integrator should
        # converge toward constant energy and world angular momentum.
        for api in (python, cpp):
            errors = []
            for dt in (0.002, 0.001):
                state = make_state(api)
                state.inertia = api.Vector3(2, 3, 4)
                state.rotVel = api.Vector3(1, 2, 3)
                initial_momentum = api.Vector3(2, 6, 12)
                initial_energy = 25.0
                for _ in range(round(0.2 / dt)):
                    state.update(dt)
                body_omega = state.rotation.conjugate().rotate(state.rotVel)
                body_momentum = state.inertia * body_omega
                energy = 0.5 * body_omega.dot(body_momentum)
                world_momentum = state.rotation.rotate(body_momentum)
                errors.append((abs(energy - initial_energy), abs(world_momentum - initial_momentum)))
                self.assertAlmostEqual(abs(state.rotation), 1.0, places=12)
            for coarse, fine in zip(errors[0], errors[1]):
                self.assertLess(fine, coarse * 0.6)
                self.assertLess(fine, 0.05)

    def test_geometry_validation_and_zero_area_fin(self):
        for name in ("python", "cpp"):
            api = get_backend(name)
            for area in (-1, math.nan, math.inf):
                with self.assertRaises(ValueError):
                    api.Fin(api.Vector3(), lambda *args: 1, lambda *args: 1,
                            lambda body: 1, area, 0)
            for area in (0, -1, math.nan, math.inf):
                with self.assertRaises(ValueError):
                    api.Airbrake(api.Vector3(), 0, area, lambda *args: 1)
            for count in (0, -1):
                with self.assertRaises((ValueError, TypeError)):
                    api.FinCan(api.Vector3(), lambda *args: 1, lambda *args: 1,
                               lambda body: 1, 1, 1, count)
            def unused(*args):
                raise AssertionError("disabled fins must not evaluate coefficient callbacks")
            fin = api.Fin(api.Vector3(), unused, unused, unused, 0, 0)
            fin.update(make_state(api, speed=10), 0.1)
            self.assert_components_close(fin.getForce(), (0, 0, 0))

    def test_native_telemetry_samples_are_owned_snapshots(self):
        samples = []
        vehicle = make_state(cpp, rocket_state=True)
        sink = cpp.PythonTelemetrySink(samples.append)
        vehicle.step(0.1, sink)
        initial_position = tuple(samples[0].position)
        for _ in range(10):
            vehicle.step(0.1, sink)
        self.assertEqual(tuple(samples[0].position), initial_position)
        self.assertEqual(samples[0].time, 0.1)
        self.assertNotEqual(tuple(samples[-1].position), initial_position)


if __name__ == "__main__":
    unittest.main()
