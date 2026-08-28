"""
Global Configuration for Autonomous Neural Network Flight Simulation.
"""

from typing import Tuple, List

# World & Screen Dimensions
SCREEN_WIDTH: int = 1280
SCREEN_HEIGHT: int = 720
WORLD_HEIGHT: float = 720.0
FLOOR_Y: float = 680.0
CEILING_Y: float = 40.0

# Physics Parameters
DEFAULT_GRAVITY: float = 450.0        # Pixels/sec^2
DEFAULT_THRUST_POWER: float = 850.0   # Pixels/sec^2
DEFAULT_PITCH_SPEED: float = 5.0      # Rad/sec
DEFAULT_LINEAR_DRAG: float = 0.35     # Linear drag coeff
DEFAULT_ANGULAR_DRAG: float = 4.0     # Angular damping
MAX_VELOCITY: float = 800.0           # Clamp max speed
AGENT_RADIUS: float = 12.0            # Collision hitbox radius

# Sensor Parameters
SENSOR_RAY_COUNT: int = 7
SENSOR_ANGLES_DEG: List[float] = [-60.0, -35.0, -15.0, 0.0, 15.0, 35.0, 60.0]
SENSOR_MAX_RANGE: float = 380.0       # Pixels

# Advanced Neural Network Topology (20 Inputs -> 32 Hidden -> 16 Hidden -> 3 Outputs)
# Inputs: 7 Rays + 7 Delta-Rays + Vy + Vx + Sin(Angle) + GapDx + GapDy + GapVy
NN_INPUT_SIZE: int = 20
NN_HIDDEN_1_SIZE: int = 32
NN_HIDDEN_2_SIZE: int = 16
NN_OUTPUT_SIZE: int = 3  # [Thrust, Turn Left / Pitch Up, Turn Right / Pitch Down]

# Advanced Evolution & Speciation Parameters
DEFAULT_POPULATION_SIZE: int = 1000
DEFAULT_ELITISM_COUNT: int = 8          # Top performers preserved verbatim
DEFAULT_MUTATION_RATE: float = 0.08     # Probability of mutating a given weight
DEFAULT_MUTATION_STRENGTH: float = 0.20 # Std dev of Gaussian noise
DEFAULT_CROSSOVER_RATE: float = 0.75    # Probability of crossover vs cloning
BLX_ALPHA: float = 0.30                 # Blend crossover expansion factor
DEFAULT_DIVERSITY_RATE: float = 0.03    # Fresh random genomes per gen
TOURNAMENT_SIZE: int = 4
SPECIES_DISTANCE_THRESHOLD: float = 4.5 # Genome distance threshold for speciation
STAGNATION_BURST_THRESHOLD: int = 4     # Generations without improvement before thermal burst

# Obstacle & Environment Settings
DEFAULT_OBSTACLE_SPACING: float = 320.0 # Pixels between obstacles
DEFAULT_GAP_SIZE: float = 190.0         # Vertical passage clearance
DEFAULT_OBSTACLE_WIDTH: float = 65.0    # Pipe width
INITIAL_OBSTACLE_OFFSET: float = 450.0  # X distance before first obstacle
GENERATION_TIMEOUT_SECONDS: float = 45.0 # Max time per generation

# UI & Color Theme (Cyberpunk / Clean Sci-Fi Aesthetic)
COLOR_BG_DARK: Tuple[int, int, int] = (14, 18, 28)
COLOR_BG_GRID: Tuple[int, int, int] = (24, 30, 46)
COLOR_SURFACE: Tuple[int, int, int] = (22, 28, 42)
COLOR_SURFACE_BORDER: Tuple[int, int, int] = (45, 58, 86)
COLOR_CYAN_PRIMARY: Tuple[int, int, int] = (0, 240, 255)
COLOR_CYAN_DIM: Tuple[int, int, int] = (0, 140, 160)
COLOR_MAGENTA_ACCENT: Tuple[int, int, int] = (255, 42, 109)
COLOR_AMBER_WARNING: Tuple[int, int, int] = (255, 170, 0)
COLOR_GREEN_SUCCESS: Tuple[int, int, int] = (5, 223, 114)
COLOR_TEXT_WHITE: Tuple[int, int, int] = (240, 244, 250)
COLOR_TEXT_MUTED: Tuple[int, int, int] = (130, 145, 170)
COLOR_OBSTACLE_FILL: Tuple[int, int, int] = (30, 40, 60)
COLOR_OBSTACLE_BORDER: Tuple[int, int, int] = (0, 200, 230)
COLOR_OBSTACLE_LIP: Tuple[int, int, int] = (0, 240, 255)
COLOR_RAY_CLEAR: Tuple[int, int, int] = (0, 220, 130)
COLOR_RAY_HIT: Tuple[int, int, int] = (255, 60, 90)
COLOR_AGENT_BODY: Tuple[int, int, int] = (0, 240, 255)
COLOR_AGENT_BEST: Tuple[int, int, int] = (255, 215, 0) # Gold
COLOR_AGENT_FLOCK: Tuple[int, int, int] = (80, 160, 240)
COLOR_EXHAUST_PARTICLE: Tuple[int, int, int] = (255, 130, 40)
