"""How does Jax2D step cost scale with the number of shape slots (all-pairs collision)?"""
import time, sys
import jax, jax.numpy as jnp
from jax2d.engine import PhysicsEngine, create_empty_sim
from jax2d.sim_state import SimParams, StaticSimParams
from jax2d.scene import add_circle_to_scene, add_rectangle_to_scene

params = SimParams()
for n_poly, n_circ, n_joint in [(8, 8, 4), (16, 16, 8), (24, 24, 12), (40, 30, 20)]:
    static = StaticSimParams(num_polygons=n_poly, num_circles=n_circ, num_joints=n_joint, num_thrusters=1,
                             max_polygon_vertices=4, num_static_fixated_polys=4)
    engine = PhysicsEngine(static)
    act = jnp.zeros(n_joint + 1)
    s = create_empty_sim(static, add_floor=True, add_walls_and_ceiling=False)
    for i in range(n_circ // 2):  # half the circle slots active
        s, _ = add_circle_to_scene(s, static, jnp.array([0.5 + 0.4 * i, 1.0]), 0.15)
    batch = jax.tree.map(lambda x: jnp.stack([x] * 64), s)
    vstep = jax.jit(jax.vmap(lambda st: engine.step(st, params, act)[0]))
    b = vstep(batch); jax.block_until_ready(b)
    t = time.time(); T = 30
    for _ in range(T):
        b = vstep(b)
    jax.block_until_ready(b)
    print(f"slots={n_poly+n_circ:3d}: {64*T/(time.time()-t):7.0f} world-steps/s (64 worlds, {jax.default_backend()})", flush=True)
