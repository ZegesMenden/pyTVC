from ._rocket_logging import RocketLogging
import math
from .rigidBody import Vector3, Quaternion, RigidBody
from .actor import Actor
from .telemetry import SimClock, Logger

class Rocket(RocketLogging):

    def __init__(
        self,
        dryMass: float,
        inertia: Vector3,
        position: Vector3,
        velocity: Vector3,
        rotation: Quaternion,
        rotVel: Vector3,
    ):
        """Initializes a new instance of the Rocket class.

        Args:
            dryMass (float): Dry mass of the rocket
            inertia (Vector3): Inertia tensor of the rocket
            position (Vector3): Initial position of the rocket
            velocity (Vector3): Initial velocity of the rocket
            rotation (Quaternion): Initial rotation of the rocket
            rotVel (Vector3): Initial rotational velocity of the rocket
        """

        self._dryMass: float = dryMass
        self._inertia: Vector3 = inertia
        self._rigidBody: RigidBody = RigidBody(
            dryMass, inertia, position, velocity, rotation, rotVel
        )

        self._actors: list[Actor] = []
        self._actorPositions: list[Vector3] = []

        self._accel: Vector3 = Vector3(0, 0, 0)

        # The single, authoritative source of simulation time. It is shared by
        # reference with every logger so all telemetry is stamped consistently.
        self._clock: SimClock = SimClock()

        # Telemetry: one logger for the rocket body and one per actor. They are
        # only written to when logging is enabled.
        self._logger: Logger = Logger(self._clock, "rocket")
        self._actorLoggers: dict[Actor, Logger] = {}
        self._actorNames: dict[Actor, str] = {}
        self._logging: bool = False

    def time(self) -> float:
        return self._clock.simTime

    def getAccel(self) -> Vector3:
        """Gets the acceleration of the rocket.
        Returns:
            Vector3: The acceleration of the rocket
        """

        return self._accel

    def getDryMass(self) -> float:
        """Gets the dry mass of the rocket.

        Returns:
            float: The dry mass of the rocket
        """

        return self._dryMass
    
    def setDryMass(self, dryMass: float):
        """Sets the dry mass of the rocket.

        Args:
            dryMass (float): The new dry mass of the rocket
        """

        if not math.isfinite(dryMass) or dryMass <= 0:
            raise ValueError("dryMass must be finite and greater than 0")

        self._dryMass = dryMass

    def getInertia(self) -> Vector3:
        """Gets the inertia tensor of the rocket.

        Returns:
            Vector3: The inertia tensor of the rocket
        """

        return self._rigidBody.inertia
    
    def setInertia(self, inertia: Vector3):
        """Sets the inertia tensor of the rocket.

        Args:
            inertia (Vector3): The new inertia tensor of the rocket
        """

        if not isinstance(inertia, Vector3):
            raise TypeError("inertia must be an instance of Vector3")

        self._rigidBody.inertia = inertia
        self._inertia = self._rigidBody.inertia

    def getRigidBody(self) -> RigidBody:
        """Gets the rigid body of the rocket.

        Returns:
            RigidBody: The rigid body of the rocket
        """

        return self._rigidBody

    def addActor(self, actor: Actor, position: Vector3 = Vector3(0, 0, 0), name: str | None = None):
        """Adds an actor to the rocket.

        A dedicated telemetry logger is created for the actor. Its ``name`` (or a
        generated ``<ClassName><index>`` if omitted) is used as the namespace
        prefix when the actor's log is merged into the rocket's via ``getLog``.

        Args:
            actor (Actor): The actor to add
            position (Vector3): Mounting position of the actor in the body frame
            name (str | None): Optional unique name for telemetry namespacing
        """

        if not isinstance(actor, Actor):
            raise TypeError("actor must be an instance of Actor")

        if not any(existing is actor for existing in self._actors):
            resolvedName = name if name is not None else f"{type(actor).__name__}{len(self._actors)}"
            if resolvedName in self._actorNames.values():
                raise ValueError(f"actor name <{resolvedName}> must be unique!")

            self._actors.append(actor)
            self._actorPositions.append(position.copy())
            self._actorNames[actor] = resolvedName
            self._actorLoggers[actor] = Logger(self._clock, resolvedName)

    def actor(self, actor: Actor):
        """Gets an actor from the rocket.

        Args:
            actor (Actor): The actor to get

        Returns:
            Actor: The actor from the rocket
        """

        if not isinstance(actor, Actor):
            raise TypeError("actor must be an instance of Actor")

        if not any(existing is actor for existing in self._actors):
            self.addActor(actor)

        return actor

    def update(self, dt: float):
        """Updates the rocket and its actors.

        Args:
            dt (float): The time step for the update
        """

        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and greater than 0")
        self._rigidBody.validate()

        self._clock.advance(dt)
        currentTime = self._clock.simTime

        actorMass = 0.0

        for actor in self._actors:
            actor.update(self._rigidBody, currentTime)
            mass = actor.getMass()
            if not math.isfinite(mass):
                raise ValueError("actor mass must be finite")
            actorMass += mass

        self._rigidBody.mass = self._dryMass + actorMass

        for actor, position in zip(self._actors, self._actorPositions):
            force = actor.getForce()
            torque = actor.getTorque()
            if any(not math.isfinite(x) for x in (*force, *torque)):
                raise ValueError("actor force and torque must be finite")
            self._rigidBody.applyLocalForce(force, position)
            self._rigidBody.applyLocalTorque(torque)

        self._rigidBody.applyForce(Vector3(-9.806 * self._rigidBody.mass, 0, 0), Vector3(0, 0, 0))

        if self._rigidBody.position.x <= 0:
            self._rigidBody.position = Vector3(0, self._rigidBody.position.y, self._rigidBody.position.z)
            self._rigidBody.velocity = Vector3(0, 0, 0)
            self._rigidBody._accel.x = max(self._rigidBody._accel.x, 0)

        self._rigidBody.update(dt)
        self._accel = self._rigidBody.getAccel()

        if self._logging:
            self._recordState()

