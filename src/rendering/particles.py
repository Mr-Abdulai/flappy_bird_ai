"""
Advanced Multi-Layer Particle & Visual FX System.
Renders afterburners, motion streaks, debris shards, shockwave rings, smoke, and warp transitions.
"""

from __future__ import annotations
import math
import random
from typing import List, Tuple, Optional
import pygame
from src.core.vector import Vec2
from src.rendering.camera import Camera


class Particle:
    """Standard velocity-based point particle."""
    __slots__ = ('pos', 'vel', 'color', 'size', 'life', 'max_life', 'drag')

    def __init__(
        self,
        pos: Vec2,
        vel: Vec2,
        color: Tuple[int, int, int],
        size: float,
        life: float,
        drag: float = 0.96,
    ) -> None:
        self.pos = pos
        self.vel = vel
        self.color = color
        self.size = size
        self.life = life
        self.max_life = life
        self.drag = drag

    def update(self, dt: float) -> bool:
        self.life -= dt
        if self.life <= 0.0:
            return False
        self.pos = self.pos + self.vel * dt
        self.vel = self.vel * (self.drag ** (dt * 60.0))
        return True


class DebrisShard:
    """Kinetic hull fragment produced during aircraft crashes."""
    __slots__ = ('pos', 'vel', 'angle', 'rot_speed', 'color', 'size', 'life', 'max_life')

    def __init__(
        self,
        pos: Vec2,
        vel: Vec2,
        angle: float,
        rot_speed: float,
        color: Tuple[int, int, int],
        size: float,
        life: float,
    ) -> None:
        self.pos = pos
        self.vel = vel
        self.angle = angle
        self.rot_speed = rot_speed
        self.color = color
        self.size = size
        self.life = life
        self.max_life = life

    def update(self, dt: float) -> bool:
        self.life -= dt
        if self.life <= 0.0:
            return False
        # Apply slight gravity and drag
        self.vel.y += 280.0 * dt
        self.pos = self.pos + self.vel * dt
        self.angle += self.rot_speed * dt
        return True

    def draw(self, surface: pygame.Surface, camera: Camera) -> None:
        if not camera.is_visible(self.pos.x, self.pos.y, margin=30.0):
            return
        sx, sy = camera.world_to_screen(self.pos.x, self.pos.y)
        fraction = max(0.0, min(1.0, self.life / self.max_life))
        s = max(2.0, self.size * fraction)

        # Draw a spinning triangular/trapezoid shard
        cos_a = math.cos(self.angle)
        sin_a = math.sin(self.angle)
        p1 = (sx + cos_a * s, sy + sin_a * s)
        p2 = (sx - sin_a * (s * 0.7), sy + cos_a * (s * 0.7))
        p3 = (sx - cos_a * (s * 0.8), sy - sin_a * (s * 0.8))

        pygame.draw.polygon(surface, self.color, [p1, p2, p3])


class ShockwaveRing:
    """Expanding shockwave blast ring created on impact."""
    __slots__ = ('pos', 'radius', 'max_radius', 'color', 'life', 'max_life', 'expand_speed')

    def __init__(
        self,
        pos: Vec2,
        max_radius: float = 48.0,
        color: Tuple[int, int, int] = (255, 60, 110),
        life: float = 0.45,
    ) -> None:
        self.pos = pos
        self.radius = 4.0
        self.max_radius = max_radius
        self.color = color
        self.life = life
        self.max_life = life
        self.expand_speed = max_radius / life

    def update(self, dt: float) -> bool:
        self.life -= dt
        if self.life <= 0.0:
            return False
        self.radius += self.expand_speed * dt
        return True

    def draw(self, surface: pygame.Surface, camera: Camera) -> None:
        if not camera.is_visible(self.pos.x, self.pos.y, margin=self.max_radius):
            return
        sx, sy = camera.world_to_screen(self.pos.x, self.pos.y)
        fraction = max(0.0, min(1.0, self.life / self.max_life))
        thickness = max(1, int(3 * fraction))
        pygame.draw.circle(surface, self.color, (sx, sy), int(self.radius), thickness)


class SmokePuff:
    """Drifting smoke cloud puff."""
    __slots__ = ('pos', 'vel', 'color', 'size', 'max_size', 'life', 'max_life')

    def __init__(
        self,
        pos: Vec2,
        vel: Vec2,
        color: Tuple[int, int, int] = (60, 70, 85),
        max_size: float = 18.0,
        life: float = 0.8,
    ) -> None:
        self.pos = pos
        self.vel = vel
        self.color = color
        self.size = 3.0
        self.max_size = max_size
        self.life = life
        self.max_life = life

    def update(self, dt: float) -> bool:
        self.life -= dt
        if self.life <= 0.0:
            return False
        self.pos = self.pos + self.vel * dt
        self.vel.y -= 15.0 * dt  # Buoyancy upward
        progress = 1.0 - (self.life / self.max_life)
        self.size = 3.0 + progress * (self.max_size - 3.0)
        return True

    def draw(self, surface: pygame.Surface, camera: Camera) -> None:
        if not camera.is_visible(self.pos.x, self.pos.y, margin=self.max_size):
            return
        sx, sy = camera.world_to_screen(self.pos.x, self.pos.y)
        fraction = max(0.0, min(1.0, self.life / self.max_life))
        # Fade color
        faded_color = (
            int(self.color[0] * fraction),
            int(self.color[1] * fraction),
            int(self.color[2] * fraction),
        )
        pygame.draw.circle(surface, faded_color, (sx, sy), int(self.size))


class ParticleSystem:
    """High-performance coordinator for all visual particle effects and shockwaves."""

    def __init__(self, max_particles: int = 1000) -> None:
        self.particles: List[Particle] = []
        self.debris: List[DebrisShard] = []
        self.shockwaves: List[ShockwaveRing] = []
        self.smoke: List[SmokePuff] = []
        self.max_particles: int = max_particles

    def emit_thrust(
        self,
        pos: Vec2,
        heading: Vec2,
        count: int = 3,
        is_leader: bool = False,
    ) -> None:
        """Emit high-velocity jet exhaust fire."""
        if len(self.particles) >= self.max_particles:
            return

        opp_heading = -heading
        for _ in range(count):
            spread = random.uniform(-0.35, 0.35)
            speed = random.uniform(100.0, 240.0) if not is_leader else random.uniform(140.0, 300.0)
            p_vel = opp_heading.rotated(spread) * speed
            offset = Vec2(random.uniform(-2, 2), random.uniform(-2, 2))

            if is_leader:
                color = random.choice([
                    (255, 230, 80),   # Bright golden flare
                    (0, 240, 255),    # Cyan plasma
                    (255, 255, 255),  # White core
                ])
                size = random.uniform(3.0, 5.5)
                life = random.uniform(0.18, 0.38)
            else:
                color = random.choice([
                    (0, 220, 255),    # Cyan
                    (255, 120, 30),   # Orange flame
                    (255, 200, 40),   # Yellow
                ])
                size = random.uniform(2.2, 4.2)
                life = random.uniform(0.12, 0.28)

            self.particles.append(Particle(pos + offset, p_vel, color, size, life, drag=0.92))

    def emit_explosion(self, pos: Vec2, count: int = 35) -> None:
        """Trigger dramatic impact explosion with shockwave, debris, sparks, and smoke."""
        # 1. Shockwave ring
        self.shockwaves.append(ShockwaveRing(pos=Vec2(pos.x, pos.y), max_radius=52.0))

        # 2. Kinetic Debris shards
        for _ in range(5):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(80.0, 260.0)
            d_vel = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)
            shard_color = random.choice([
                (0, 240, 255),
                (255, 42, 109),
                (180, 210, 255),
            ])
            self.debris.append(
                DebrisShard(
                    pos=Vec2(pos.x, pos.y),
                    vel=d_vel,
                    angle=random.uniform(0, 6.28),
                    rot_speed=random.uniform(-15.0, 15.0),
                    color=shard_color,
                    size=random.uniform(4.0, 7.5),
                    life=random.uniform(0.6, 1.2),
                )
            )

        # 3. Drifting Smoke puffs
        for _ in range(4):
            s_angle = random.uniform(0, 2 * math.pi)
            s_vel = Vec2(math.cos(s_angle) * random.uniform(10, 40), math.sin(s_angle) * random.uniform(10, 40))
            self.smoke.append(SmokePuff(pos=Vec2(pos.x, pos.y), vel=s_vel))

        # 4. Fiery Sparks
        for _ in range(min(count, self.max_particles - len(self.particles))):
            angle = random.uniform(0, 2.0 * math.pi)
            speed = random.uniform(60.0, 340.0)
            p_vel = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)
            color = random.choice([
                (255, 255, 255),  # Flash white
                (255, 200, 40),   # Golden yellow
                (255, 42, 109),   # Neon magenta
                (255, 100, 20),   # Intense orange
            ])
            size = random.uniform(2.0, 4.5)
            life = random.uniform(0.25, 0.65)
            self.particles.append(Particle(Vec2(pos.x, pos.y), p_vel, color, size, life, drag=0.94))

    def emit_gate_sparkle(self, pos: Vec2, count: int = 15) -> None:
        """Emit celebration sparkles when clearing an obstacle gate."""
        for _ in range(min(count, self.max_particles - len(self.particles))):
            angle = random.uniform(-math.pi * 0.6, math.pi * 0.6)
            speed = random.uniform(50.0, 180.0)
            p_vel = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)
            color = random.choice([(0, 255, 180), (0, 240, 255), (255, 255, 255)])
            size = random.uniform(1.8, 3.8)
            life = random.uniform(0.3, 0.6)
            self.particles.append(Particle(Vec2(pos.x, pos.y), p_vel, color, size, life, drag=0.95))

    def update(self, dt: float) -> None:
        """Step all visual particle entities."""
        self.particles = [p for p in self.particles if p.update(dt)]
        self.debris = [d for d in self.debris if d.update(dt)]
        self.shockwaves = [s for s in self.shockwaves if s.update(dt)]
        self.smoke = [sm for sm in self.smoke if sm.update(dt)]

    def draw(self, surface: pygame.Surface, camera: Camera) -> None:
        """Render all particle layers in sorted visual depth order."""
        # 1. Smoke (background layer)
        for sm in self.smoke:
            sm.draw(surface, camera)

        # 2. Shockwaves
        for s in self.shockwaves:
            s.draw(surface, camera)

        # 3. Particles / Sparks
        for p in self.particles:
            if not camera.is_visible(p.pos.x, p.pos.y, margin=20.0):
                continue
            sx, sy = camera.world_to_screen(p.pos.x, p.pos.y)
            fraction = max(0.0, min(1.0, p.life / p.max_life))
            cur_size = max(1.0, p.size * fraction)
            pygame.draw.circle(surface, p.color, (sx, sy), int(cur_size))

        # 4. Debris Shards (foreground layer)
        for d in self.debris:
            d.draw(surface, camera)

    def clear(self) -> None:
        """Reset all active particle effects."""
        self.particles.clear()
        self.debris.clear()
        self.shockwaves.clear()
        self.smoke.clear()
