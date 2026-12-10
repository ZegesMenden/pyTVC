"""Backend-independent rocket telemetry methods."""
from __future__ import annotations

from .telemetry import Logger, SimClock


class RocketLogging:
    def getClock(self) -> SimClock:
        """Gets the simulation clock driving this rocket.

        Returns:
            SimClock: The authoritative source of simulation time.
        """

        return self._clock

    def enableLogging(self, on: bool = True) -> None:
        """Enables or disables automatic per-step telemetry recording.

        When enabled, ``update`` records the rocket's and every actor's state
        into their loggers each step. When disabled, logging is zero cost.

        Args:
            on (bool): Whether logging should be active.
        """

        self._logging = bool(on)

    def isLogging(self) -> bool:
        """Returns whether automatic telemetry recording is active."""

        return self._logging

    def _recordState(self) -> None:
        """Records the rocket body and every actor's state for this step.

        The rocket's kinematic state goes into ``self._logger`` and each actor
        records into its own logger. Called automatically by ``update`` when
        logging is enabled.
        """

        body = self._rigidBody
        self._logger.logScalar("time", self._clock.simTime)
        self._logger.logVector("position", body.position)
        self._logger.logVector("velocity", body.velocity)
        self._logger.logVector("accel", self._accel)
        self._logger.logQuaternion("rotation", body.rotation)
        self._logger.logEuler("rotation", body.rotation)
        self._logger.logVector("rot_vel", body.rotVel)
        self._logger.logScalar("mass", body.mass)

        for actor in self._actors:
            actor.logState(self._actorLoggers[actor])

    def getLog(self) -> Logger:
        """Builds and returns a single merged logger of all telemetry.

        The rocket body's traces appear at the top level (e.g. ``position_x``)
        and each actor's traces are namespaced under its name (e.g.
        ``TVCMount0/gimbal_pitch``). Call ``toDict()`` or ``writeCSV(path)`` on
        the result to retrieve the data.

        Returns:
            Logger: A new logger containing the merged rocket and actor logs.
        """

        merged = Logger(self._clock, "merged")
        merged.merge(self._logger)
        for actor in self._actors:
            merged.merge(self._actorLoggers[actor], prefix=self._actorNames[actor])
        return merged
