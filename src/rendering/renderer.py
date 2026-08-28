"""
Unified Scene Compositor and High-Performance Renderer with Advanced Animations.
Features motion trails, aerodynamic banking, dynamic thruster plumes, shockwave explosions,
debris shards, smoke, and quantum warp reset transitions.
"""

from __future__ import annotations
import math
from collections import deque
from typing import List, Optional, Dict, Deque, Tuple
import pygame

from src.core.vector import Vec2
from src.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    CEILING_Y,
    FLOOR_Y,
    COLOR_AGENT_BODY,
    COLOR_AGENT_BEST,
    COLOR_AGENT_FLOCK,
    COLOR_OBSTACLE_FILL,
    COLOR_OBSTACLE_BORDER,
    COLOR_OBSTACLE_LIP,
    COLOR_RAY_CLEAR,
    COLOR_RAY_HIT,
    COLOR_CYAN_PRIMARY,
    COLOR_MAGENTA_ACCENT,
    COLOR_AMBER_WARNING,
    COLOR_GREEN_SUCCESS,
    COLOR_TEXT_WHITE,
    COLOR_TEXT_MUTED,
)
from src.rendering.camera import Camera, CameraMode
from src.rendering.background import Background
from src.rendering.particles import ParticleSystem
from src.environment.obstacle import BaseObstacle, PipeGate, MovingPipeGate, RotatingBarrier
from src.evolution.population import Population, Agent
from src.ui.hud import HUD
from src.ui.nn_visualizer import NeuralNetworkVisualizer
from src.ui.graphs import MetricGraph
from src.ui.death_chart import DeathAnalysisChart
from src.ui.dialogs import ToastNotification
from src.ui.theme import FontManager, draw_panel


class SceneRenderer:
    """Orchestrates 2D graphics rendering and advanced visual effects."""

    def __init__(self, screen_w: int = SCREEN_WIDTH, screen_h: int = SCREEN_HEIGHT) -> None:
        self.width = screen_w
        self.height = screen_h
        self.camera = Camera(screen_w, screen_h)
        self.background = Background(screen_w, screen_h)
        self.particles = ParticleSystem()
        self.hud = HUD()
        self.fm = FontManager.get()

        # UI Visualizer Widgets Layout
        self.nn_viz = NeuralNetworkVisualizer(pygame.Rect(12, screen_h - 225, 380, 215))
        self.metric_graph = MetricGraph(pygame.Rect(400, screen_h - 225, 460, 215))
        self.death_chart = DeathAnalysisChart(pygame.Rect(870, screen_h - 225, 395, 215))

        self.show_nn_panel: bool = False
        self.show_rays: bool = True

        # Wingtip motion trails {agent_id: deque of (pos_x, pos_y)}
        self.motion_trails: Dict[int, Deque[Tuple[float, float]]] = {}

        # Generation Transition Warp Animation state
        self.warp_timer: float = 0.0
        self.warp_duration: float = 1.2
        self.current_banner_gen: int = 1

    def trigger_generation_transition(self, generation: int) -> None:
        """Initiate the cyber-warp scanner wave and generation deploy banner."""
        self.warp_timer = self.warp_duration
        self.current_banner_gen = generation
        self.motion_trails.clear()

    def update_motion_trails(self, world) -> None:
        """Record spatial history for top leading aircraft to render wingtip ribbons without memory overhead."""
        alive_agents = [a for a in world.population.agents if a.physics.is_alive]
        if not alive_agents:
            self.motion_trails.clear()
            return

        # Restrict motion trails to top 6 leaders to eliminate thousands of allocations in 1000+ pop runs
        top_agents = sorted(alive_agents, key=lambda a: a.physics.pos.x, reverse=True)[:6]
        active_ids = {a.agent_id for a in top_agents}

        for a in top_agents:
            if a.agent_id not in self.motion_trails:
                self.motion_trails[a.agent_id] = deque(maxlen=10)
            self.motion_trails[a.agent_id].append((a.physics.pos.x, a.physics.pos.y))

        # Purge inactive trails
        dead_keys = [aid for aid in self.motion_trails if aid not in active_ids]
        for aid in dead_keys:
            del self.motion_trails[aid]

    def draw_motion_trails(self, surface: pygame.Surface) -> None:
        """Render glowing aerodynamic ribbon trails behind flying aircraft."""
        for aid, trail in self.motion_trails.items():
            if len(trail) < 2:
                continue

            pts = []
            for wx, wy in trail:
                pts.append(self.camera.world_to_screen(wx, wy))

            # Draw fading line
            is_leader = (aid == 0)
            trail_color = (0, 200, 255) if not is_leader else (255, 215, 0)
            pygame.draw.lines(surface, trail_color, False, pts, 2 if is_leader else 1)

    def draw_flock_aircraft(
        self,
        surface: pygame.Surface,
        pos: Vec2,
        angle: float,
        color=COLOR_AGENT_FLOCK,
    ) -> None:
        """Fast streamlined single-polygon renderer for background flock agents."""
        if not self.camera.is_visible(pos.x, pos.y, margin=20.0):
            return
        sx, sy = self.camera.world_to_screen(pos.x, pos.y)
        size = 11.0
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        nose = (sx + cos_a * size, sy + sin_a * size)
        left_wing = (sx + math.cos(angle + 2.4) * (size * 0.8), sy + math.sin(angle + 2.4) * (size * 0.8))
        right_wing = (sx + math.cos(angle - 2.4) * (size * 0.8), sy + math.sin(angle - 2.4) * (size * 0.8))
        engine = (sx - cos_a * (size * 0.4), sy - sin_a * (size * 0.4))

        pygame.draw.polygon(surface, color, [nose, left_wing, engine, right_wing])

    def draw_advanced_aircraft(
        self,
        surface: pygame.Surface,
        pos: Vec2,
        angle: float,
        angular_vel: float,
        is_best: bool = False,
        thrust_active: bool = False,
        custom_color=None,
    ) -> None:
        """
        Draw high-detail aerodynamic jet/interceptor sprite with cockpit visor,
        navigation beacons, banking perspective tilt, and dynamic thruster flame plume.
        """
        if not self.camera.is_visible(pos.x, pos.y, margin=30.0):
            return
        sx, sy = self.camera.world_to_screen(pos.x, pos.y)
        size = 15.0 if is_best else 12.0

        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        # Aerodynamic banking: adjust wing spread based on angular velocity
        bank_tilt = max(-0.4, min(0.4, angular_vel * 0.08))

        # 1. Jet Geometry Vertices
        nose = (sx + cos_a * size, sy + sin_a * size)
        left_angle = angle + 2.4 + bank_tilt
        right_angle = angle - 2.4 + bank_tilt
        left_wing = (sx + math.cos(left_angle) * (size * 0.85), sy + math.sin(left_angle) * (size * 0.85))
        right_wing = (sx + math.cos(right_angle) * (size * 0.85), sy + math.sin(right_angle) * (size * 0.85))

        engine_mid = (sx - cos_a * (size * 0.45), sy - sin_a * (size * 0.45))
        engine_left = (sx - cos_a * (size * 0.4) - sin_a * 3, sy - sin_a * (size * 0.4) + cos_a * 3)
        engine_right = (sx - cos_a * (size * 0.4) + sin_a * 3, sy - sin_a * (size * 0.4) - cos_a * 3)
        cockpit = (sx + cos_a * (size * 0.35), sy + sin_a * (size * 0.35))

        body_color = custom_color or (COLOR_AGENT_BEST if is_best else COLOR_AGENT_BODY)

        # 2. Dynamic Thruster Flame Plume
        if thrust_active:
            engine_world = pos - Vec2(cos_a, sin_a) * (size * 0.5)
            self.particles.emit_thrust(engine_world, Vec2(cos_a, sin_a), count=2, is_leader=is_best)

            flame_len = size * (1.2 + (0.3 * math.sin(pygame.time.get_ticks() * 0.05)))
            flame_tip = (sx - cos_a * flame_len, sy - sin_a * flame_len)
            flame_color = (255, 140, 20) if not is_best else (0, 240, 255)
            pygame.draw.polygon(surface, flame_color, [engine_left, engine_right, flame_tip])

            core_len = flame_len * 0.6
            core_tip = (sx - cos_a * core_len, sy - sin_a * core_len)
            pygame.draw.polygon(surface, (255, 255, 255), [engine_left, engine_right, core_tip])

        # 3. Main Hull Polygon & Outline
        pygame.draw.polygon(surface, body_color, [nose, left_wing, engine_mid, right_wing])
        pygame.draw.polygon(surface, (255, 255, 255) if is_best else (200, 240, 255), [nose, left_wing, engine_mid, right_wing], 1)

        # 4. Cockpit Canopy Glass Visor
        visor_color = (255, 255, 255) if is_best else (180, 255, 255)
        pygame.draw.circle(surface, visor_color, (int(cockpit[0]), int(cockpit[1])), 2)

        # 5. Wingtip Navigation Beacons
        pygame.draw.circle(surface, (255, 40, 60), (int(left_wing[0]), int(left_wing[1])), 2)
        pygame.draw.circle(surface, (0, 255, 120), (int(right_wing[0]), int(right_wing[1])), 2)

        # Leader Aura Halo
        if is_best:
            halo_r = int(size + 5 + 2 * math.sin(pygame.time.get_ticks() * 0.008))
            pygame.draw.circle(surface, (255, 215, 0), (sx, sy), halo_r, 1)

    def draw_obstacles(self, surface: pygame.Surface, obstacles: List[BaseObstacle]) -> None:
        """Render glowing obstacle geometries."""
        for obs in obstacles:
            if not self.camera.is_visible(obs.x, 360, margin=obs.width + 100):
                continue

            if isinstance(obs, PipeGate):
                top_sx, top_sy = self.camera.world_to_screen(obs.x, 0.0)
                _, top_bottom_sy = self.camera.world_to_screen(obs.x, obs.top_edge)
                pipe_w = int(obs.width * self.camera.zoom)
                top_h = top_bottom_sy - top_sy

                # Top Pipe
                top_rect = pygame.Rect(top_sx, top_sy, pipe_w, top_h)
                pygame.draw.rect(surface, COLOR_OBSTACLE_FILL, top_rect)
                pygame.draw.rect(surface, COLOR_OBSTACLE_BORDER, top_rect, 2)
                lip_rect_top = pygame.Rect(top_sx - 3, top_bottom_sy - 10, pipe_w + 6, 10)
                pygame.draw.rect(surface, COLOR_OBSTACLE_LIP, lip_rect_top)

                # Bottom Pipe
                bot_sx, bot_top_sy = self.camera.world_to_screen(obs.x, obs.bottom_edge)
                _, bot_bottom_sy = self.camera.world_to_screen(obs.x, FLOOR_Y)
                bot_h = bot_bottom_sy - bot_top_sy

                bot_rect = pygame.Rect(bot_sx, bot_top_sy, pipe_w, bot_h)
                pygame.draw.rect(surface, COLOR_OBSTACLE_FILL, bot_rect)
                pygame.draw.rect(surface, COLOR_OBSTACLE_BORDER, bot_rect, 2)
                lip_rect_bot = pygame.Rect(bot_sx - 3, bot_top_sy, pipe_w + 6, 10)
                pygame.draw.rect(surface, COLOR_OBSTACLE_LIP, lip_rect_bot)

                if isinstance(obs, MovingPipeGate):
                    mid_y = (top_bottom_sy + bot_top_sy) // 2
                    pygame.draw.circle(surface, COLOR_AMBER_WARNING, (top_sx + pipe_w // 2, mid_y), 5)
                    pygame.draw.circle(surface, (255, 255, 255), (top_sx + pipe_w // 2, mid_y), 2)

            elif isinstance(obs, RotatingBarrier):
                cx, cy = self.camera.world_to_screen(obs.center.x, obs.center.y)
                p1, p2 = obs._get_endpoints()
                s_p1 = self.camera.world_to_screen(p1.x, p1.y)
                s_p2 = self.camera.world_to_screen(p2.x, p2.y)
                pygame.draw.line(surface, COLOR_MAGENTA_ACCENT, s_p1, s_p2, int(obs.thickness * self.camera.zoom))
                pygame.draw.circle(surface, COLOR_TEXT_WHITE, (cx, cy), 6)

    def draw_sensor_rays(self, surface: pygame.Surface, agent: Agent, obstacles: List[BaseObstacle]) -> None:
        """Render active sensor rangefinder rays for inspected agent."""
        if not self.show_rays or not agent.physics.is_alive:
            return

        # Populate raycast lines on-demand for inspected target only
        agent.sensors.get_observation(agent.physics, obstacles, record_rays=True)

        for origin, hit_pt, fraction in agent.sensors.last_rays:
            s_orig = self.camera.world_to_screen(origin.x, origin.y)
            s_hit = self.camera.world_to_screen(hit_pt.x, hit_pt.y)

            color = COLOR_RAY_HIT if fraction < 0.95 else COLOR_RAY_CLEAR
            pygame.draw.line(surface, color, s_orig, s_hit, 1)
            if fraction < 0.95:
                pygame.draw.circle(surface, (255, 60, 90), s_hit, 3)

    def draw_warp_and_generation_banner(self, surface: pygame.Surface, dt: float) -> None:
        """Draw cyber scanner warp line and central generation initialized title card."""
        if self.warp_timer <= 0.0:
            return

        self.warp_timer -= dt
        progress = 1.0 - (self.warp_timer / self.warp_duration)

        # 1. Sweeping Vertical Laser Scanner Wavefront
        scan_x = int(progress * self.width)
        # Laser beam
        pygame.draw.line(surface, COLOR_CYAN_PRIMARY, (scan_x, 0), (scan_x, self.height), 3)
        # Glow haze behind beam
        haze_rect = pygame.Rect(max(0, scan_x - 30), 0, 30, self.height)
        haze_surf = pygame.Surface((30, self.height), pygame.SRCALPHA)
        haze_surf.fill((0, 240, 255, int(40 * (1.0 - progress))))
        surface.blit(haze_surf, (max(0, scan_x - 30), 0))

        # 2. Grand Sci-Fi Banner: >>> GENERATION N INITIALIZED <<<
        alpha_factor = math.sin(progress * math.pi)  # Smooth bell curve
        if alpha_factor > 0.05:
            banner_w = 420
            banner_h = 58
            bx = (self.width - banner_w) // 2
            by = 180

            panel_rect = pygame.Rect(bx, by, banner_w, banner_h)
            draw_panel(surface, panel_rect, border_color=COLOR_CYAN_PRIMARY, bg_color=(12, 16, 28), border_width=2, border_radius=8)

            txt = f"GENERATION {self.current_banner_gen} DEPLOYED"
            txt_surf = self.fm.font_title.render(txt, True, COLOR_CYAN_PRIMARY)
            sub_txt = "NEURAL CONTROLLERS INITIALIZED"
            sub_surf = self.fm.font_small.render(sub_txt, True, COLOR_TEXT_MUTED)

            surface.blit(txt_surf, (bx + (banner_w - txt_surf.get_width()) // 2, by + 8))
            surface.blit(sub_surf, (bx + (banner_w - sub_surf.get_width()) // 2, by + 34))

    def render(
        self,
        surface: pygame.Surface,
        world,
        fps: float,
        speed_mult: int,
        active_mode_name: str,
        inspected_agent: Optional[Agent] = None,
        manual_player_agent: Optional[Agent] = None,
        ghost_ai_agent: Optional[Agent] = None,
        toast: Optional[ToastNotification] = None,
        dt: float = 0.016,
    ) -> None:
        """Complete frame composition."""
        # 0. Check for generation reset event to trigger transition wave
        if getattr(world, 'just_evolved', False):
            self.trigger_generation_transition(world.population.generation)

        # Trigger explosion FX for newly dead agents (budgeted for high FPS)
        crash_events = getattr(world, 'newly_dead_events', [])
        max_explosions = 4 if speed_mult >= 10 else 12
        for crash_pos in crash_events[:max_explosions]:
            spark_count = 12 if speed_mult >= 10 else 35
            self.particles.emit_explosion(crash_pos, count=spark_count)

        # 1. Update Motion Trails
        self.update_motion_trails(world)

        # 2. Draw Background
        self.background.draw(surface, self.camera)

        # 3. Draw Obstacles
        self.draw_obstacles(surface, world.obstacles)

        # 4. Draw Motion Trails (under aircraft)
        self.draw_motion_trails(surface)

        # 5. Draw Particles (Debris, Shockwaves, Sparks, Smoke)
        self.particles.update(dt)
        self.particles.draw(surface, self.camera)

        # 6. Draw Living Population Aircraft
        alive_agents = [a for a in world.population.agents if a.physics.is_alive]
        leader = world.population.get_leader()

        # Frustum & density culling for large populations (e.g. 1,000 agents)
        step_stride = max(1, len(alive_agents) // 100) if len(alive_agents) > 120 else 1
        for i in range(0, len(alive_agents), step_stride):
            a = alive_agents[i]
            if a != leader:
                self.draw_flock_aircraft(
                    surface,
                    a.physics.pos,
                    a.physics.angle,
                    color=COLOR_AGENT_FLOCK,
                )

        if leader and leader.physics.is_alive:
            self.draw_advanced_aircraft(
                surface,
                leader.physics.pos,
                leader.physics.angle,
                leader.physics.angular_vel,
                is_best=True,
                thrust_active=leader.physics.thrust_active,
            )

        # Draw Manual / Ghost Aircraft
        if manual_player_agent and manual_player_agent.physics.is_alive:
            self.draw_advanced_aircraft(
                surface,
                manual_player_agent.physics.pos,
                manual_player_agent.physics.angle,
                manual_player_agent.physics.angular_vel,
                is_best=False,
                thrust_active=manual_player_agent.physics.thrust_active,
                custom_color=(50, 255, 120),  # Neon Green for human pilot
            )

        if ghost_ai_agent and ghost_ai_agent.physics.is_alive:
            self.draw_advanced_aircraft(
                surface,
                ghost_ai_agent.physics.pos,
                ghost_ai_agent.physics.angle,
                ghost_ai_agent.physics.angular_vel,
                is_best=True,
                thrust_active=ghost_ai_agent.physics.thrust_active,
                custom_color=(255, 215, 0),  # Gold for AI Ghost
            )

        # 7. Draw Sensor Rangefinder Rays
        target_agent = inspected_agent or leader
        if target_agent:
            self.draw_sensor_rays(surface, target_agent, world.obstacles)

        # 8. Draw Generation Transition Wave & Banner
        self.draw_warp_and_generation_banner(surface, dt)

        # 9. Draw HUD
        self.hud.draw(surface, world, self.camera, fps, speed_mult, active_mode_name)

        # 10. Draw Bottom Analytics Panels (Toggleable via V or Top Button)
        if self.show_nn_panel:
            self.nn_viz.draw(surface, target_agent)
            self.metric_graph.draw(surface, world.history_metrics)
            self.death_chart.draw(surface, world.death_statistics)
        else:
            # Minimalist unobtrusive tab in corner
            pill_w = 200
            pill_h = 22
            px = self.width - pill_w - 12
            py = self.height - pill_h - 8
            pill_rect = pygame.Rect(px, py, pill_w, pill_h)
            draw_panel(surface, pill_rect, border_color=(45, 60, 90), bg_color=(12, 16, 26, 160), border_width=1, border_radius=4)
            pill_surf = self.fm.font_small.render("📊 Press V for Brain & Stats", True, COLOR_TEXT_MUTED)
            surface.blit(pill_surf, (px + (pill_w - pill_surf.get_width()) // 2, py + 3))

        # 11. Draw Toast Notification
        if toast:
            toast.draw(surface)
