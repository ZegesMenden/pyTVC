"""Host-side adapters for the callback-based Python API.

Physics stays in the native core. Adapters own callbacks, motor tables and
telemetry, and keep the original model-object constructors available.
"""

import math

from . import _pytvc_cpp as native
from .motor import Motor as PythonMotor
from ._rocket_logging import RocketLogging
from .telemetry import Logger, SimClock


class _Aero(native.AeroCoefficientModel):
    def __init__(self, drag, lift):
        super().__init__()
        if not callable(drag) or not callable(lift):
            raise TypeError("dragFunction and liftFunction must be callable")
        self.drag = drag
        self.lift = lift

    def drag_coefficient(self, aoa, speed, state):
        return self.drag(aoa, speed, state)

    def lift_coefficient(self, aoa, speed, state):
        return self.lift(aoa, speed, state)


class _Pressure(native.PressureModel):
    def __init__(self, callback):
        super().__init__()
        if not callable(callback):
            raise TypeError("presFunction must be callable and return density in kg/m^3")
        self.callback = callback

    def pressure(self, state):
        return self.callback(state)


class _Area(native.AreaModel):
    def __init__(self, callback):
        super().__init__()
        if not callable(callback):
            raise TypeError("areaFunction must be callable")
        self.callback = callback

    def area(self, aoa, speed, state):
        return self.callback(aoa, speed, state)


class _Servo(native.ServoModel):
    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def transfer(self, body, time, target, thrust, mass):
        return self.callback(body, time, target, thrust, mass)


class _Linkage(native.LinkageModel):
    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def linkage(self, body, time, output):
        return self.callback(body, time, output)


class MotorCurve(native.MotorCurve):
    def __init__(self, file=None):
        super().__init__()
        if file is not None:
            source = file if isinstance(file, PythonMotor) else PythonMotor(str(file))
            for point in source.getAllPoints():
                self.add_point(point["time"], point["thrust"], point["mass"])


class Motor(MotorCurve):
    """Read the same RSE/RASP files as the pure-Python Motor."""


class _MotorMixin:
    def _init_motors(self, motors):
        self._motors = []
        self._original_motors = []
        self._ignitionTimes = []
        if motors is None:
            return
        if isinstance(motors, (PythonMotor, native.MotorCurve)):
            motors = [motors]
        for motor in motors:
            self.add_motor(motor)

    def add_motor(self, motor):
        original = motor
        if isinstance(motor, PythonMotor):
            motor = MotorCurve(motor)
        if not isinstance(motor, native.MotorCurve):
            raise TypeError("motors must be Motor or MotorCurve objects")
        super().add_motor(motor)
        self._motors.append(motor)
        self._original_motors.append(original)
        self._ignitionTimes.append(-1.0)

    def igniteMotor(self, motor, time):
        if not isinstance(motor, int):
            matches = [i for i, value in enumerate(self._original_motors) if value is motor]
            if not matches:
                raise ValueError("Motor not found in the mount")
            motor = matches[0]
        if motor < 0 or motor >= len(self._motors):
            raise IndexError("Motor index out of range")
        super().igniteMotor(motor, time)
        self._ignitionTimes[motor] = time

    ignite = igniteMotor


class MotorMount(_MotorMixin, native.MotorMount):
    def __init__(self, motors=None):
        super().__init__()
        self._init_motors(motors)


class TVCMount(_MotorMixin, native.TVCMount):
    def __init__(self, motors=None, servoTransferFunction=None, linkageFunction=None, *, servo=None, linkage=None):
        # Preserve TVCMount(servo_model, linkage_model) and named native models.
        if isinstance(motors, native.ServoModel):
            servo, linkage, motors = motors, servoTransferFunction, None
        if servo is not None or linkage is not None:
            super().__init__(servo, linkage)
        else:
            super().__init__()
            if servoTransferFunction is not None:
                self.transferFunction(servoTransferFunction)
            if linkageFunction is not None:
                self.linkageFunction(linkageFunction)
        self._init_motors(motors)

    def transferFunction(self, fn):
        if not callable(fn):
            raise TypeError("servoTransferFunction must be callable")
        self._servo = _Servo(fn)
        self.set_servo_model(self._servo)
        return fn

    def linkageFunction(self, fn):
        if not callable(fn):
            raise TypeError("linkageFunction must be callable")
        self._linkage = _Linkage(fn)
        self.set_linkage_model(self._linkage)
        return fn


def _fin_args(position, dragFunction, liftFunction, presFunction, area, angle):
    return position, _Aero(dragFunction, liftFunction), _Pressure(presFunction), area, angle


class Fin(native.Fin):
    def __init__(self, *args, **kwargs):
        if "coefficients" in kwargs or (len(args) > 1 and isinstance(args[1], native.AeroCoefficientModel)):
            super().__init__(*args, **kwargs)
        else:
            super().__init__(*_fin_args(*args, **kwargs))


def _can_args(position, dragFunction, liftFunction, presFunction, area, radialDistance, finCount,
              offsetInitializer=lambda: 0.0):
    return (position, _Aero(dragFunction, liftFunction), _Pressure(presFunction),
            area, radialDistance, finCount), offsetInitializer


class _FinCanMixin:
    def configure(self, *args, **kwargs):
        super().configure(*args, **kwargs)
        self._fins = super().getFins()

    def getFins(self):
        if not hasattr(self, "_fins"):
            self._fins = super().getFins()
        return self._fins

    def _configure_callbacks(self, *args, **kwargs):
        parameters, initializer = _can_args(*args, **kwargs)
        self.configure(*parameters)
        for fin in self.getFins():
            fin.setAngle(initializer())


class FinCan(_FinCanMixin, native.FinCan):
    def __init__(self, *args, **kwargs):
        super().__init__()
        if args or kwargs:
            self._configure_callbacks(*args, **kwargs)


class SpinCan(_FinCanMixin, native.SpinCan):
    def __init__(self, *args, **kwargs):
        super().__init__()
        if args or kwargs:
            self._initialize(*args, **kwargs)

    def _initialize(self, position, dragFunction, liftFunction, presFunction, area, radialDistance,
                    finCount, offsetInitializer=lambda: 0.0, rollCoefficient=0.0,
                    rotationDampingCoefficient=0.0, rotationalInertia=1.0, initialAbsoluteRate=0.0):
        self._configure_callbacks(position, dragFunction, liftFunction, presFunction, area,
                                  radialDistance, finCount, offsetInitializer)
        self.configure_rotation(rotationDampingCoefficient, rotationalInertia, initialAbsoluteRate)
        self.set_roll_coefficient(rollCoefficient)


class Airbrake(native.Airbrake):
    def __init__(self, position, bodyAngle, area, dragFunction=None, maxAngle=math.pi / 3, *, coefficients=None):
        model = coefficients if coefficients is not None else dragFunction
        if not isinstance(model, native.AeroCoefficientModel):
            model = _Aero(model, lambda *args: 0.0)
        super().__init__(position, bodyAngle, area, model, maxAngle)


class AirbrakeCan(native.AirbrakeCan):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self._brakes = []
        if args or kwargs:
            self._initialize(*args, **kwargs)

    def _initialize(self, position, dragFunction, area, radialDistance, brakeCount,
                    offsetInitializer=lambda: 0.0, maxAngle=math.pi / 3):
        self.configure(position, _Aero(dragFunction, lambda *args: 0.0), area,
                       radialDistance, brakeCount, max_angle=maxAngle)
        for brake in self.getAirbrakes():
            brake.setAngle(offsetInitializer())

    def configure(self, *args, **kwargs):
        super().configure(*args, **kwargs)
        self._brakes = super().getAirbrakes()

    def getAirbrakes(self):
        return self._brakes


def _body_args(position, dragFunction, liftFunction, presFunction, areaFunction):
    return position, _Aero(dragFunction, liftFunction), _Pressure(presFunction), _Area(areaFunction)


class RocketBody(native.RocketBody):
    def __init__(self, *args, **kwargs):
        if "coefficients" in kwargs or (len(args) > 1 and isinstance(args[1], native.AeroCoefficientModel)):
            super().__init__(*args, **kwargs)
        else:
            super().__init__(*_body_args(*args, **kwargs))


def _log_actor(self, logger, prefix=""):
    logger.logVector(prefix + "force", self.getForce())
    logger.logVector(prefix + "torque", self.getTorque())
    logger.logScalar(prefix + "mass", self.getMass())
    if isinstance(self, native.RollDampener):
        logger.logVector(prefix + "damping_torque", self.getTorque())
    if isinstance(self, (native.MotorMount, native.TVCMount)):
        logger.logScalar(prefix + "thrust", abs(self.getForce()))
        logger.logScalar(prefix + "motor_mass_g", self.getMass() * 1000)
        for i, time in enumerate(getattr(self, "_ignitionTimes", ())):
            logger.logScalar(prefix + f"motor{i}_ignition_time", time)
            logger.logAuto(prefix + f"motor{i}_ignited", time != -1.0)
    if isinstance(self, native.TVCMount):
        logger.logVector(prefix + "setpoint", self.getSetpoint())
        logger.logQuaternion(prefix + "gimbal", self.getAngles())
        logger.logEuler(prefix + "gimbal", self.getAngles())
    if isinstance(self, native.Fin):
        logger.logScalar(prefix + "angle", self.getAngle())
        logger.logScalar(prefix + "body_angle", self.getBodyAngle())
        logger.logVector(prefix + "lift", self.last_lift_body())
        logger.logVector(prefix + "drag", self.last_drag_body())
    if isinstance(self, native.FinCan):
        for i, fin in enumerate(self.getFins()):
            fin.logState(logger, prefix=f"{prefix}fin{i}_")
    if isinstance(self, native.SpinCan):
        for name in ("relative_angle", "relative_rate", "absolute_rate", "aerodynamic_torque", "bearing_torque"):
            logger.logScalar(prefix + name, getattr(self, name)())
    if isinstance(self, native.Airbrake):
        logger.logScalar(prefix + "angle", self.getAngle())
        logger.logScalar(prefix + "body_angle", self.getBodyAngle())
        logger.logVector(prefix + "last_drag", self.getLastDrag())
    if isinstance(self, native.AirbrakeCan):
        for i, brake in enumerate(self.getAirbrakes()):
            brake.logState(logger, prefix=f"{prefix}brake{i}_")
    if isinstance(self, native.RocketBody):
        logger.logVector(prefix + "lift", self.getLift())
        logger.logVector(prefix + "drag", self.getDrag())


native.Actor.logState = _log_actor


def _drag_function(self):
    model = self._get_coefficients()
    return model.drag if isinstance(model, _Aero) else model.drag_coefficient


def _lift_function(self):
    model = self._get_coefficients()
    return model.lift if isinstance(model, _Aero) else model.lift_coefficient


def _set_drag_function(self, callback):
    self._set_coefficients(_Aero(callback, _lift_function(self)))


def _set_lift_function(self, callback):
    self._set_coefficients(_Aero(_drag_function(self), callback))


for _type in (native.Fin, native.RocketBody):
    _type.dragFunction = property(_drag_function, _set_drag_function)
    _type.liftFunction = property(_lift_function, _set_lift_function)

native.Fin.liftForces = property(lambda self: self.__dict__.setdefault("_lift_history", []))
native.Fin.dragForces = property(lambda self: self.__dict__.setdefault("_drag_history", []))
native.Airbrake.dragForces = property(lambda self: self.__dict__.setdefault("_drag_history", []))


def _set_force_history(self, enabled):
    self._capture_force_history = bool(enabled)
    if isinstance(self, native.FinCan):
        for fin in self.getFins():
            fin.setForceHistoryEnabled(enabled)
    elif isinstance(self, native.AirbrakeCan):
        for brake in self.getAirbrakes():
            brake.setForceHistoryEnabled(enabled)


native.Actor._capture_force_history = True
native.Actor.setForceHistoryEnabled = _set_force_history


def _capture_history(actor):
    if not actor._capture_force_history:
        return
    if isinstance(actor, native.Fin):
        actor.liftForces.append(actor.last_lift_body().copy())
        actor.dragForces.append(actor.last_drag_body().copy())
    elif isinstance(actor, native.FinCan):
        for fin in actor.getFins():
            _capture_history(fin)
    elif isinstance(actor, native.Airbrake):
        if actor._has_aero_sample():
            actor.dragForces.append(actor.getLastDrag().copy())
    elif isinstance(actor, native.AirbrakeCan):
        for brake in actor.getAirbrakes():
            _capture_history(brake)


def _update_with_history(self, body, time):
    native.Actor.update(self, body, time)
    _capture_history(self)


for _type in (native.Fin, native.FinCan, native.Airbrake, native.AirbrakeCan):
    _type.update = _update_with_history


class _RocketClock(SimClock):
    def __init__(self, rocket):
        super().__init__()
        self._rocket = rocket

    @property
    def simTime(self):
        return self._rocket.time()

    def advance(self, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and greater than 0")
        self._rocket._set_time(self.simTime + dt)

    def reset(self):
        super().reset()
        self._rocket._set_time(0.0)


class Rocket(native.Rocket):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._clock = _RocketClock(self)
        self._logger = Logger(self._clock, "rocket")
        self._actors = []
        self._actorLoggers = {}
        self._actorNames = {}
        self._logging = False
        self._rigidBody = self.getRigidBody()
        self._accel = self.getAccel()

    getClock = RocketLogging.getClock
    enableLogging = RocketLogging.enableLogging
    isLogging = RocketLogging.isLogging
    getLog = RocketLogging.getLog
    _recordState = RocketLogging._recordState

    def addActor(self, actor, position=None, name=None):
        if not isinstance(actor, native.Actor):
            raise TypeError("actor must be an instance of Actor")
        if any(existing is actor for existing in self._actors):
            return
        resolved = name if name is not None else f"{type(actor).__name__}{len(self._actors)}"
        if resolved in self._actorNames.values():
            raise ValueError(f"actor name <{resolved}> must be unique!")
        super().addActor(actor, native.Vector3() if position is None else position)
        self._actors.append(actor)
        self._actorNames[actor] = resolved
        self._actorLoggers[actor] = Logger(self._clock, resolved)

    add_actor = addActor

    def actor(self, actor):
        self.addActor(actor)
        return actor

    def step(self, dt, telemetry=None):
        super().step(dt, telemetry)
        self._accel = self.getAccel()
        for actor in self._actors:
            _capture_history(actor)
        if self._logging:
            self._recordState()

    def update(self, dt):
        self.step(dt)


def _from_rotation_matrix(matrix):
    from .rigidBody import Quaternion as PythonQuaternion

    return native.Quaternion(*PythonQuaternion.fromRotationMatrix(matrix))


def _to_axis_angle(self):
    from .rigidBody import Quaternion as PythonQuaternion

    axis, angle = PythonQuaternion(*self).toAxisAngle()
    return native.Vector3(*axis), angle


native.Quaternion.fromRotationMatrix = staticmethod(_from_rotation_matrix)
native.Quaternion.toAxisAngle = _to_axis_angle
