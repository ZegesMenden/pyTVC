"""Pure-Python backend with the same public import surface as pytvc.cpp.

Use ``from pytvc import python as sim`` or ``from pytvc import cpp as sim``.
The shared actor constructors accept Python coefficient/servo callbacks.
"""

from .actor import Actor, AeroComponent, Airbrake, AirbrakeCan, Fin, FinCan, MotorMount, RocketBody, RollDampener, SpinCan, TVCMount
from .motor import Motor, MotorCurve
from .rigidBody import Quaternion, RigidBody, Vector3
from .rocket import Rocket
from .telemetry import Logger, SimClock, LogEntry, LogFormat, LogTrace

Vec3 = Vector3
SCALAR_DOUBLE = True

__all__ = [
    "Actor", "AeroComponent", "Airbrake", "AirbrakeCan", "Fin", "FinCan",
    "Motor", "MotorCurve", "MotorMount", "RocketBody", "RollDampener", "SpinCan", "TVCMount",
    "Quaternion", "RigidBody", "Vector3", "Vec3", "Rocket", "Logger",
    "SimClock", "LogEntry", "LogFormat", "LogTrace", "SCALAR_DOUBLE",
]
