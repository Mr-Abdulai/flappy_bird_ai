"""
Physics and Rigid Body Dynamics for Autonomous Flying Agents.
Implements 2D aerodynamics, thrust, gravity, drag, and rotational mechanics.
"""

from __future__ import annotations
import math
from typing import Tuple, Optional
from src.core.vector import Vec2
from src.config import (
    DEFAULT_GRAVITY,
    DEFAULT_THRUST_POWER,
    DEFAULT_PITCH_SPEED,
    DEFAULT_LINEAR_DRAG,
    DEFAULT_ANGULAR_DRAG,
    MAX_VELOCITY,
    AGENT_RADIUS,
    CEILING_Y,
    FLOOR_Y,
)


class AircraftPhysics:
    """Rigid body physics model for an individual aircraft."""

    def __init__(
        self,
        x: float = 100.0,
        y: float = 360.0,
        radius: float = AGENT_RADIUS,
        gravity: float = DEFAULT_GRAVITY,
        thrust_power: float = DEFAULT_THRUST_POWER,
        pitch_speed: float = DEFAULT_PITCH_SPEED,
    ) -> None:
        self.pos: Vec2 = Vec2(x, y)
        self.vel: Vec2 = Vec2(160.0, 0.0)  # Initial forward cruise
        self.acc: Vec2 = Vec2(0.0, 0.0)
        self.angle: float = 0.0            # Radians: 0 = straight right, <0 = up, >0 = down
        self.angular_vel: float = 0.0      # Rad/sec
        self.radius: float = radius

        # Physics tuning parameters
        self.gravity: float = gravity
        self.thrust_power: float = thrust_power
        self.pitch_speed: float = pitch_speed
        self.linear_drag: float = DEFAULT_LINEAR_DRAG
        self.angular_drag: float = DEFAULT_ANGULAR_DRAG

        # Max pitch angle limit (+/- 70 degrees)
        self.max_pitch: float = math.radians(70.0)

        # State tracking
        self.is_alive: bool = True
        self.distance_travelled: float = 0.0
        self.survival_time: float = 0.0
        self.obstacles_passed: int = 0
        self.death_reason: Optional[str] = None
        self.thrust_active: bool = False
        self.start_x: float = x

    def reset(self, x: float = 100.0, y: float = 360.0) -> None:
        """Reset agent state for a new generation or run."""
        self.pos = Vec2(x, y)
        self.vel = Vec2(160.0, 0.0)
        self.acc = Vec2(0.0, 0.0)
        self.angle = 0.0
        self.angular_vel = 0.0
        self.is_alive = True
        self.distance_travelled = 0.0
        self.survival_time = 0.0
        self.obstacles_passed = 0
        self.death_reason = None
        self.thrust_active = False
        self.start_x = x

    @property
    def heading_vector(self) -> Vec2:
        """Normalized 2D direction vector the aircraft is facing."""
        return Vec2(math.cos(self.angle), math.sin(self.angle))

    def apply_actions(self, thrust: float, turn_up: float, turn_down: float) -> None:
        """
        Apply control inputs from neural network or human player.
        - thrust: [0.0 to 1.0] (or boolean > 0.5)
        - turn_up: [0.0 to 1.0] (pitches nose upward / counter-clockwise)
        - turn_down: [0.0 to 1.0] (pitches nose downward / clockwise)
        """
        if not self.is_alive:
            return

        self.acc = Vec2(0.0, 0.0)

        # Thrust along heading vector
        self.thrust_active = thrust > 0.5
        if self.thrust_active:
            thrust_magnitude = self.thrust_power
            self.acc = self.acc + self.heading_vector * thrust_magnitude

        # Pitch control: smoothly command angular velocity
        target_angular_vel = 0.0
        if turn_up > 0.5 and turn_down <= 0.5:
            target_angular_vel = -self.pitch_speed
        elif turn_down > 0.5 and turn_up <= 0.5:
            target_angular_vel = self.pitch_speed

        # Aerodynamic pitch response
        self.angular_vel += (target_angular_vel - self.angular_vel) * 0.4

    def update(self, dt: float) -> None:
        """Step physics forward by dt seconds."""
        if not self.is_alive:
            return

        self.survival_time += dt

        # 1. Apply gravity (downward acceleration in screen space)
        self.acc.y += self.gravity

        # 2. Update velocity
        self.vel = self.vel + self.acc * dt

        # 3. Apply aerodynamic drag
        drag_factor = max(0.0, 1.0 - self.linear_drag * dt)
        self.vel = self.vel * drag_factor

        # 4. Enforce forward cruise propulsion & speed clamp
        if self.vel.x < 80.0:
            self.vel.x += 180.0 * dt

        speed = self.vel.length()
        if speed > MAX_VELOCITY:
            self.vel = (self.vel / speed) * MAX_VELOCITY

        # 5. Update rotation and angular damping
        self.angle += self.angular_vel * dt
        self.angular_vel *= max(0.0, 1.0 - self.angular_drag * dt)

        # Clamp pitch angle
        if self.angle > self.max_pitch:
            self.angle = self.max_pitch
            self.angular_vel = min(0.0, self.angular_vel)
        elif self.angle < -self.max_pitch:
            self.angle = -self.max_pitch
            self.angular_vel = max(0.0, self.angular_vel)

        # 6. Update position
        self.pos = self.pos + self.vel * dt

        # Update distance travelled
        self.distance_travelled = max(self.distance_travelled, self.pos.x - self.start_x)

        # 7. Check boundary collisions (Ceiling & Floor)
        if self.pos.y - self.radius <= CEILING_Y:
            self.kill("CEILING_COLLISION")
        elif self.pos.y + self.radius >= FLOOR_Y:
            self.kill("FLOOR_COLLISION")

    def kill(self, reason: str = "COLLISION") -> None:
        """Mark agent as dead and store death category."""
        if self.is_alive:
            self.is_alive = False
            self.death_reason = reason
            self.thrust_active = False
