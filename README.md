# Autonomous Neural Network Flight Simulation & Neuroevolution Game

An advanced 2D neuroevolution simulation and interactive game where hundreds of autonomous aircraft learn to navigate through procedurally generated obstacle courses using artificial neural networks.

---

## Key Features

- **Genuine Neuroevolution (No Scripted Flight)**: Aircraft start with randomized neural network weights and learn aerodynamic flight, pitch control, and obstacle navigation purely through evolutionary pressure.
- **Realistic 2D Flight Dynamics**: Gravity, aerodynamic thrust, linear/quadratic drag, torque, and rotational damping.
- **Directional Raycast Sensor Array**: 7 directional rangefinders ($-60^\circ$ to $+60^\circ$) + kinematic telemetry (velocity, pitch angle, target gap offset).
- **PyTorch & Vectorized NumPy Engine**: Fast feed-forward neural networks evaluated in sub-millisecond batches supporting hundreds of concurrent agents at 60 FPS.
- **Live Brain Inspector & UI Telemetry**:
  - Live neural network visualizer showing glowing neuron activations and color-coded positive/negative weight connections.
  - Real-time evolutionary progress graphs (Best Fitness, Average Fitness, Maximum Distance).
  - Death cause classification chart (Ceiling, Floor, Pipe Face, Lip Corner, Moving Obstacle).
  - Telemetry HUD with generation count, alive ratio, speed multipliers, and camera tracking.
- **Dynamic Procedural Obstacle Courses**:
  - Seeded reproducible tracks with customizable difficulties (`EASY`, `NORMAL`, `HARD`, `INSANE`, `ADAPTIVE`).
  - Obstacle types: Static Pipe Gates, Vertically Oscillating Gates, and Rotating Paddle Crossbars.
- **Multiple Game Modes**:
  1. **Evolution Mode**: Watch population evolve, inspect leader, tweak hyperparameters on the fly.
  2. **Manual Pilot Mode**: Fly an aircraft yourself (`W`/`Space` for Thrust, `A`/`D` for Pitch Up/Down) and challenge the AI.
  3. **Human vs AI Ghost Race**: Simultaneous head-to-head race between the player and the best evolved neural network on the same track.
- **Model Persistence & Checkpoints**: Save and load trained genome checkpoints (`.json`) and deploy them onto brand new track seeds.
- **Automated Headless Benchmarking**: Run multi-trial hyperparameter comparison suites (e.g. mutation rate comparison) without GUI overhead.

---

## Architecture Overview

```
NN_flappy_bird/
├── src/
│   ├── config.py            # Global constants, physics tuning, UI themes
│   ├── core/
│   │   └── vector.py        # 2D Vector math & geometric ray/AABB intersections
│   ├── physics/
│   │   ├── rigid_body.py    # Aircraft physical state & aerodynamic forces
│   │   └── collision.py     # Bounding circle-to-AABB collisions & death taxonomy
│   ├── sensors/
│   │   └── raycast.py       # 7-Ray sensor array & 12-dim observation encoder
│   ├── neural/
│   │   ├── network.py       # PyTorch FlightBrain architecture
│   │   └── genome.py        # Genetic encoding, mutation, crossover, serialization
│   ├── evolution/
│   │   ├── population.py    # Elitism, Tournament selection, reproduction
│   │   └── fitness.py       # Anti-exploit multi-factor fitness function
│   ├── environment/
│   │   ├── obstacle.py      # Static gates, moving hazards, rotating barriers
│   │   └── generator.py     # Seeded procedural track generator
│   ├── simulation/
│   │   └── world.py         # World coordinator & generation lifecycle
│   ├── analytics/
│   │   ├── tracker.py       # Telemetry logging & CSV export
│   │   └── experiment.py    # Automated headless hyperparameter benchmark
│   ├── ui/
│   │   ├── theme.py         # Fonts, colors, and panel primitives
│   │   ├── hud.py           # Top telemetry banner
│   │   ├── nn_visualizer.py # Live neural network node & weight diagram
│   │   ├── graphs.py        # Real-time fitness/distance line curves
│   │   ├── death_chart.py   # Failure taxonomy breakdown chart
│   │   ├── controls.py      # Interactive buttons and sliders
│   │   └── dialogs.py       # Toast notification system
│   ├── rendering/
│   │   ├── camera.py        # Smooth lerp camera tracking (Flock/Best/Free)
│   │   ├── particles.py     # Thrust exhaust, crash explosions, sparkles
│   │   ├── background.py    # Parallax multi-layer scrolling backdrop
│   │   └── renderer.py      # Unified scene compositor
│   └── game/
│       ├── modes.py         # Mode manager (Evolution, Manual, Human vs AI)
│       └── app.py           # Application game loop & event dispatcher
├── tests/
│   ├── test_physics.py      # Physics & collision math verification
│   ├── test_sensors.py      # Raycasting & neural tensor tests
│   └── test_learning_loop.py# 20-Generation neuroevolution verification test
├── models/                  # Saved neural network checkpoints
├── experiments/             # Experiment logs and benchmark summaries
├── main.py                  # Launcher CLI & GUI entrypoint
└── requirements.txt         # Dependencies
```

---

## Installation & Setup

Ensure Python 3.12+ is installed.

```powershell
pip install -r requirements.txt
```

---

## Running the Simulation

### 1. Interactive Graphical GUI
```powershell
python main.py
```

### 2. Custom Difficulty & Population Size
```powershell
python main.py --difficulty HARD --pop-size 200 --seed 999
```

### 3. High-Speed Headless Benchmark
```powershell
python main.py --headless --generations 50 --pop-size 200
```

### 4. Automated Hyperparameter Comparison Suite
```powershell
python main.py --experiment --generations 25
```

---

## Interactive Controls & Hotkeys

| Key / Control | Action |
|---|---|
| `Space` | Pause / Resume simulation |
| `1` – `7` | Set speed multiplier (`1x`, `2x`, `5x`, `10x`, `25x`, `50x`, `100x`) |
| `N` | Force advance to Next Generation |
| `R` | Reset Population to Generation 1 |
| `C` | Cycle Camera Mode (`Flock View` / `Best Agent Lock-On` / `Free Pan`) |
| `M` | Cycle Game Mode (`Evolution` / `Manual Pilot` / `Human vs AI Race`) |
| `T` | Generate New Track with random seed |
| `S` | Save All-Time Best AI Model checkpoint to `models/` |
| `L` | Load latest AI model checkpoint into current population |
| `V` | Toggle Neural Network & Dashboard Panels |
| `W` / `Space` | [Manual Mode] Engine Thruster |
| `A` / `Left Arrow` | [Manual Mode] Pitch Nose Up |
| `D` / `Right Arrow` | [Manual Mode] Pitch Nose Down |
| `Esc` | Quit Application |
| **Sliders** | Real-time adjustments for Mutation Rate, Mutation Strength, Gravity, and Thrust |

---

## Running Automated Tests

```powershell
python -m pytest tests/ -v
```
