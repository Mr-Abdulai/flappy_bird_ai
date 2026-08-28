"""
Main Application Controller and Event Dispatcher.
Coordinates Pygame-ce rendering, UI widgets, input handling, and simulation sub-stepping.
"""

from __future__ import annotations
import os
import sys
import glob
import random
import pygame
from typing import List, Optional

from src.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    DEFAULT_POPULATION_SIZE,
    COLOR_CYAN_PRIMARY,
    COLOR_MAGENTA_ACCENT,
    COLOR_AMBER_WARNING,
    COLOR_GREEN_SUCCESS,
)
from src.simulation.world import SimulationWorld
from src.rendering.renderer import SceneRenderer
from src.rendering.camera import CameraMode
from src.game.modes import ModeManager, GameModeType
from src.environment.generator import Difficulty
from src.ui.controls import Button, Slider
from src.ui.dialogs import ToastNotification
from src.neural.genome import Genome


class Application:
    """Top-level simulation and game application."""

    def __init__(
        self,
        population_size: int = DEFAULT_POPULATION_SIZE,
        seed: int = 42,
        difficulty: Difficulty = Difficulty.NORMAL,
        headless: bool = False,
    ) -> None:
        self.headless = headless
        self.world = SimulationWorld(population_size=population_size, seed=seed, difficulty=difficulty)
        self.mode_mgr = ModeManager(self.world)
        self.speed_mult: int = 1
        self.speed_options: List[int] = [1, 2, 5, 10, 25, 50, 100]
        self.toast = ToastNotification()

        if not self.headless:
            pygame.init()
            pygame.display.set_caption("Neural Flight AI — Autonomous Neuroevolution Simulation")
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            self.clock = pygame.time.Clock()
            self.renderer = SceneRenderer(SCREEN_WIDTH, SCREEN_HEIGHT)
            self._setup_ui_widgets()

    def _setup_ui_widgets(self) -> None:
        """Create interactive buttons and sliders."""
        self.buttons: List[Button] = []
        self.sliders: List[Slider] = []

        # Row 1: Action Buttons (Top-Left / Under HUD bar)
        btn_y = 52
        btn_h = 26

        self.btn_pause = Button(pygame.Rect(12, btn_y, 75, btn_h), "Pause", self.toggle_pause, shortcut="SPC")
        self.btn_speed = Button(pygame.Rect(92, btn_y, 80, btn_h), "Speed", self.cycle_speed, shortcut="1-7")
        self.btn_next = Button(pygame.Rect(177, btn_y, 85, btn_h), "Next Gen", self.force_next_gen, shortcut="N")
        self.btn_reset = Button(pygame.Rect(267, btn_y, 75, btn_h), "Reset", self.reset_population, color=COLOR_MAGENTA_ACCENT, shortcut="R")
        self.btn_cam = Button(pygame.Rect(347, btn_y, 90, btn_h), "Camera", self.cycle_camera, shortcut="C")
        self.btn_mode = Button(pygame.Rect(442, btn_y, 105, btn_h), "Mode Switch", self.cycle_game_mode, color=COLOR_AMBER_WARNING, shortcut="M")
        self.btn_track = Button(pygame.Rect(552, btn_y, 95, btn_h), "New Track", self.randomize_track, shortcut="T")
        self.btn_save = Button(pygame.Rect(652, btn_y, 85, btn_h), "Save AI", self.save_best_model, color=COLOR_GREEN_SUCCESS, shortcut="S")
        self.btn_load = Button(pygame.Rect(742, btn_y, 85, btn_h), "Load AI", self.load_latest_model, shortcut="L")
        self.btn_panels = Button(pygame.Rect(832, btn_y, 85, btn_h), "Panels", self.toggle_panels, shortcut="V")

        self.buttons.extend([
            self.btn_pause, self.btn_speed, self.btn_next, self.btn_reset,
            self.btn_cam, self.btn_mode, self.btn_track, self.btn_save, self.btn_load, self.btn_panels,
        ])

        # Top-Right Sliders
        slider_y = 66
        slider_w = 110
        slider_h = 8
        rx = SCREEN_WIDTH - 480

        # Mutation Rate Slider
        s1 = Slider(
            pygame.Rect(rx, slider_y, slider_w, slider_h),
            "Mut Rate", 0.01, 0.30, self.world.population.mutation_rate,
            lambda v: setattr(self.world.population, 'mutation_rate', v),
            val_format="{:.2f}"
        )
        rx += 120

        # Mutation Strength Slider
        s2 = Slider(
            pygame.Rect(rx, slider_y, slider_w, slider_h),
            "Mut Str", 0.05, 0.60, self.world.population.mutation_strength,
            lambda v: setattr(self.world.population, 'mutation_strength', v),
            val_format="{:.2f}"
        )
        rx += 120

        # Gravity Slider
        s3 = Slider(
            pygame.Rect(rx, slider_y, slider_w, slider_h),
            "Gravity", 200.0, 800.0, 450.0,
            self._update_gravity,
            val_format="{:.0f}"
        )
        rx += 120

        # Thrust Slider
        s4 = Slider(
            pygame.Rect(rx, slider_y, slider_w, slider_h),
            "Thrust", 400.0, 1400.0, 850.0,
            self._update_thrust,
            val_format="{:.0f}"
        )

        self.sliders.extend([s1, s2, s3, s4])

    def _update_gravity(self, val: float) -> None:
        for a in self.world.population.agents:
            a.physics.gravity = val
        self.mode_mgr.manual_agent.physics.gravity = val

    def _update_thrust(self, val: float) -> None:
        for a in self.world.population.agents:
            a.physics.thrust_power = val
        self.mode_mgr.manual_agent.physics.thrust_power = val

    def toggle_pause(self) -> None:
        self.world.is_paused = not self.world.is_paused
        self.btn_pause.text = "Play" if self.world.is_paused else "Pause"
        self.toast.show("Simulation Paused" if self.world.is_paused else "Simulation Resumed", duration=1.5)

    def cycle_speed(self) -> None:
        cur_idx = self.speed_options.index(self.speed_mult) if self.speed_mult in self.speed_options else 0
        self.speed_mult = self.speed_options[(cur_idx + 1) % len(self.speed_options)]
        self.toast.show(f"Speed: {self.speed_mult}x", duration=1.5)

    def force_next_gen(self) -> None:
        stats = self.world.force_next_generation()
        self.toast.show(f"Advancing to Gen {stats['generation']}!", duration=2.0)

    def reset_population(self) -> None:
        self.world = SimulationWorld(population_size=self.world.population.size, seed=self.world.seed, difficulty=self.world.difficulty)
        self.mode_mgr.world = self.world
        self.toast.show("Population Reset to Gen 1!", color=COLOR_MAGENTA_ACCENT)

    def cycle_camera(self) -> None:
        modes = [CameraMode.FLOCK, CameraMode.BEST_AGENT, CameraMode.FREE_PAN]
        cur_idx = modes.index(self.renderer.camera.mode) if self.renderer.camera.mode in modes else 0
        new_mode = modes[(cur_idx + 1) % len(modes)]
        self.renderer.camera.set_mode(new_mode)
        self.toast.show(f"Camera: {new_mode.value}")

    def cycle_game_mode(self) -> None:
        modes = [GameModeType.EVOLUTION, GameModeType.MANUAL_PILOT, GameModeType.HUMAN_VS_AI]
        cur_idx = modes.index(self.mode_mgr.active_mode)
        new_mode = modes[(cur_idx + 1) % len(modes)]
        self.mode_mgr.set_mode(new_mode)
        self.toast.show(f"Game Mode: {new_mode.value}", color=COLOR_AMBER_WARNING)

    def randomize_track(self) -> None:
        new_seed = random.randint(100, 99999)
        self.world.set_seed(new_seed)
        self.toast.show(f"New Track Seed: #{new_seed}")

    def save_best_model(self) -> None:
        best_genome = self.world.population.all_time_best_genome or self.world.population.best_agent.genome
        os.makedirs("models", exist_ok=True)
        filename = f"best_model_gen{self.world.population.generation}.json"
        filepath = os.path.join("models", filename)
        best_genome.save(filepath, extra_metadata={
            "generation": self.world.population.generation,
            "best_fitness": self.world.population.all_time_best_fitness,
            "seed": self.world.seed,
            "difficulty": self.world.difficulty.value,
        })
        self.toast.show(f"Saved: {filename}", color=COLOR_GREEN_SUCCESS)

    def load_latest_model(self) -> None:
        model_files = glob.glob("models/*.json")
        if not model_files:
            self.toast.show("No saved models found in models/", color=COLOR_AMBER_WARNING)
            return

        latest_file = max(model_files, key=os.path.getctime)
        genome, meta = Genome.load(latest_file)

        # Inject into best agent and top proportion of population
        for i in range(min(20, len(self.world.population.agents))):
            self.world.population.agents[i].set_genome(genome.clone())
            if i > 0:
                self.world.population.agents[i].genome.mutate(0.05, 0.1)
                self.world.population.agents[i]._unpack_weights()

        self.toast.show(f"Loaded {os.path.basename(latest_file)}!", color=COLOR_GREEN_SUCCESS)

    def toggle_panels(self) -> None:
        self.renderer.show_nn_panel = not self.renderer.show_nn_panel
        state = "Visible" if self.renderer.show_nn_panel else "Hidden (Clean Flight View)"
        self.toast.show(f"Dashboard Panels: {state}", duration=1.5)

    def handle_events(self) -> bool:
        """Handle keyboard shortcuts and mouse clicks. Returns False on QUIT."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_SPACE:
                    if self.mode_mgr.active_mode == GameModeType.EVOLUTION:
                        self.toggle_pause()
                elif event.key == pygame.K_n:
                    self.force_next_gen()
                elif event.key == pygame.K_r:
                    self.reset_population()
                elif event.key == pygame.K_c:
                    self.cycle_camera()
                elif event.key == pygame.K_m:
                    self.cycle_game_mode()
                elif event.key == pygame.K_t:
                    self.randomize_track()
                elif event.key == pygame.K_s:
                    self.save_best_model()
                elif event.key == pygame.K_l:
                    self.load_latest_model()
                elif event.key == pygame.K_v:
                    self.toggle_panels()
                elif event.key in [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6, pygame.K_7]:
                    key_map = {
                        pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 5,
                        pygame.K_4: 10, pygame.K_5: 25, pygame.K_6: 50, pygame.K_7: 100
                    }
                    self.speed_mult = key_map[event.key]
                    self.toast.show(f"Speed: {self.speed_mult}x", duration=1.5)

            # Pass to buttons and sliders
            for btn in self.buttons:
                btn.handle_event(event)
            for slider in self.sliders:
                slider.handle_event(event)

        return True

    def run(self) -> None:
        """Main game and simulation loop."""
        running = True
        base_dt = 1.0 / 60.0

        while running:
            # 1. Event handling
            running = self.handle_events()
            if not running:
                break

            # 2. Optimized Physics & Simulation Sub-stepping Budget
            # Cap sub-steps to max 7 per frame and scale sub_dt proportionally to guarantee locked 60 FPS
            if self.speed_mult <= 3:
                sub_steps = self.speed_mult
                sub_dt = base_dt
            elif self.speed_mult <= 10:
                sub_steps = 4
                sub_dt = (self.speed_mult * base_dt) / sub_steps
            elif self.speed_mult <= 25:
                sub_steps = 5
                sub_dt = (self.speed_mult * base_dt) / sub_steps
            elif self.speed_mult <= 50:
                sub_steps = 6
                sub_dt = (self.speed_mult * base_dt) / sub_steps
            else:  # 100x
                sub_steps = 7
                sub_dt = (self.speed_mult * base_dt) / sub_steps

            for _ in range(sub_steps):
                self.mode_mgr.step(sub_dt)

            # 3. Update Camera Target
            if self.mode_mgr.active_mode == GameModeType.EVOLUTION:
                target_agent = self.world.population.get_leader()
                target_x = target_agent.physics.pos.x if target_agent else 0.0
            else:
                target_x = self.mode_mgr.manual_agent.physics.pos.x

            self.renderer.camera.update(target_x, base_dt)
            self.toast.update(base_dt)

            # 4. Render Scene with dynamic frame-skipping at extreme speeds (50x/100x)
            self.frame_counter = getattr(self, 'frame_counter', 0) + 1
            render_skip = 1
            if self.speed_mult == 50:
                render_skip = 2
            elif self.speed_mult == 100:
                render_skip = 3

            should_render = (self.frame_counter % render_skip == 0)

            if should_render:
                fps = self.clock.get_fps()
                inspected = self.world.population.get_leader()

                self.renderer.render(
                    surface=self.screen,
                    world=self.world,
                    fps=fps,
                    speed_mult=self.speed_mult,
                    active_mode_name=self.mode_mgr.active_mode.value,
                    inspected_agent=inspected,
                    manual_player_agent=self.mode_mgr.manual_agent if self.mode_mgr.active_mode != GameModeType.EVOLUTION else None,
                    ghost_ai_agent=self.mode_mgr.ghost_ai_agent if self.mode_mgr.active_mode == GameModeType.HUMAN_VS_AI else None,
                    toast=self.toast,
                    dt=base_dt * render_skip,
                )

                # Draw buttons and sliders overlay
                for btn in self.buttons:
                    btn.draw(self.screen)
                for slider in self.sliders:
                    slider.draw(self.screen)

                # 5. Flip Display & Clock Tick
                pygame.display.flip()

            self.clock.tick(60)

        pygame.quit()
