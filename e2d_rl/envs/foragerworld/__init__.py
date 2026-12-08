"""ForagerWorld: side-on 2D Jax2D world where an agent learns to move and forage (D-007)."""
from .world import (
    BODY_LAYOUT,
    GROUND_SLOT,
    LEFT_WALL_SLOT,
    NUM_ACTIONS,
    NUM_WORLD_POLYGONS,
    RIGHT_WALL_SLOT,
    BodyParams,
    ForagerWorldConfig,
    ForagerWorldState,
    make_engine,
    observe,
    reset,
    step,
)
