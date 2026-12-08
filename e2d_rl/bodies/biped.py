"""A side-on, shorebird-like biped built from Jax2D shapes (block 002).

Body plan (A-012, A-015 for leg density): a torso, a head (circle) on a neck joint, and two legs of thigh + shank,
each ending in a flat foot fixed to the shank. Five motorised joints (neck, two hips, two
knees) are the agent's actuators; the ankles are fixed, so the feet give a support base and
the body can stand without active balance.

Control (A-013): each action value in [-1, 1] sets a TARGET ANGLE for one joint. A simple
proportional controller turns that into a Jax2D motor command at every physics step.
Action 0 means "hold the neutral (as-built) posture". This matters because in Jax2D a motor
command of exactly 0 switches the motor off and the joint goes limp.

Body dimensions are arrays in `BodyParams`, so they can later be inherited, mutated and
vmapped across a population (the manuscript's body-noise design). Units: body lengths.
The body only assumes its ground surface is at y = 0; it knows nothing else about the world.
"""
from dataclasses import dataclass

import jax.numpy as jnp
from flax import struct
from jax2d.scene import add_circle_to_scene, add_fixed_joint_to_scene, add_rectangle_to_scene
from jax2d.scene import add_revolute_joint_to_scene

# Slots one body takes in a Jax2D scene: torso + 2 x (thigh, shank, foot) polygons, the head
# circle, and 2 x (hip, knee, ankle) + neck joints. A world must reserve at least this many.
NUM_POLYGONS, NUM_CIRCLES, NUM_JOINTS = 7, 1, 7

# Motorised joints, in action order. Angle 0 is the as-built standing posture.
JOINT_NAMES = ("neck", "hip_back", "knee_back", "hip_front", "knee_front")
NUM_ACTIONS = len(JOINT_NAMES)
# Joint ranges in radians (A-012: plover-inspired, not measured). The knee mostly bends one way.
JOINT_MIN = jnp.array([-0.8, -1.2, -1.5, -1.2, -1.5])
JOINT_MAX = jnp.array([0.8, 1.2, 0.3, 1.2, 0.3])


@struct.dataclass
class BodyParams:
    """Body dimensions (body lengths) and actuation. Arrays, so they can be traced and vmapped."""

    torso_length: jnp.ndarray = 1.0
    torso_height: jnp.ndarray = 0.4
    head_radius: jnp.ndarray = 0.15
    neck_length: jnp.ndarray = 0.2
    thigh_length: jnp.ndarray = 0.3
    shank_length: jnp.ndarray = 0.3
    leg_width: jnp.ndarray = 0.08
    foot_length: jnp.ndarray = 0.3
    # A-015: legs and feet are this many times denser than the torso and head. Jax2D limits a
    # motor's strength by the rotational inertia of the lighter part it joins; with uniform
    # density the thin legs make every motor too weak to hold the body up.
    leg_density: jnp.ndarray = 10.0
    motor_power: jnp.ndarray = 1.0  # multiplies Jax2D's base motor power
    stiffness: jnp.ndarray = 20.0  # posture-controller gain: angle error (rad) -> motor command


@dataclass(frozen=True)
class BodyLayout:
    """Which Jax2D slots hold which body part. Static Python ints, so usable under `jit`."""

    torso: int  # polygon slots, in build order:
    legs: tuple  # ((thigh, shank, foot) back leg, (thigh, shank, foot) front leg)
    head: int  # circle slot
    motor_joints: tuple  # joint slots, in JOINT_NAMES order
    ankle_joints: tuple  # fixed joint slots (back, front)


def make_layout(first_polygon: int, first_circle: int, first_joint: int) -> BodyLayout:
    """Slots used by one body, starting from the first free slot of each kind.

    Jax2D always fills the lowest free slot, so this matches `add_body` only if every slot
    below `first_*` is already taken. Starting from an offset (not fixed slots) keeps D-006
    open: a second body in the same world would simply start further on.
    """
    p, j = first_polygon, first_joint
    return BodyLayout(
        torso=p,
        legs=((p + 1, p + 2, p + 3), (p + 4, p + 5, p + 6)),
        head=first_circle,
        # Build order per leg: hip, knee, ankle; the neck is added last.
        motor_joints=(j + 6, j, j + 1, j + 3, j + 4),
        ankle_joints=(j + 2, j + 5),
    )


def add_body(sim, static_params, layout: BodyLayout, params: BodyParams, x):
    """Build the body standing on the ground (y = 0), torso centred at horizontal position `x`.

    Every part is built at rotation 0, so all joint angles start at 0 (the neutral posture).
    Each `add_*_joint_to_scene` call recomputes the collision matrix. Jax2D joins the collision
    groups of jointed shapes, so after the last joint the whole body is one group: its parts
    (including the two overlapping legs) never collide with each other, but they do collide
    with the ground, walls and other objects.
    """
    b = params
    n_poly = static_params.num_polygons
    ankle_y = b.leg_width  # the foot is a flat bar leg_width thick lying on the ground
    knee_y = ankle_y + b.shank_length
    hip_y = knee_y + b.thigh_length
    torso_c = jnp.array([x, hip_y + b.torso_height / 2])
    # Both legs hang from one hip point under the torso centre (side-on, they overlap).
    # Feet stick out forward, toes ahead of the ankle, to balance the head's weight.
    foot_dx = b.foot_length * 0.2

    def rect(sim, centre, w, h, density=1.0):
        sim, _ = add_rectangle_to_scene(sim, static_params, centre, jnp.stack([w, h]), density=density)
        return sim

    sim = rect(sim, torso_c, b.torso_length, b.torso_height)
    for _ in range(2):
        sim = rect(sim, jnp.array([x, (knee_y + hip_y) / 2]), b.leg_width, b.thigh_length, b.leg_density)
        sim = rect(sim, jnp.array([x, (ankle_y + knee_y) / 2]), b.leg_width, b.shank_length, b.leg_density)
        sim = rect(sim, jnp.array([x + foot_dx, b.leg_width / 2]), b.foot_length, b.leg_width, b.leg_density)
    neck_base = torso_c + jnp.stack([b.torso_length / 2, b.torso_height / 2])
    head_c = neck_base + jnp.stack([0.0, b.neck_length])
    sim, _ = add_circle_to_scene(sim, static_params, head_c, b.head_radius)

    centres = {layout.torso: torso_c}
    for thigh, shank, foot in layout.legs:
        centres[thigh] = jnp.array([x, (knee_y + hip_y) / 2])
        centres[shank] = jnp.array([x, (ankle_y + knee_y) / 2])
        centres[foot] = jnp.array([x + foot_dx, b.leg_width / 2])

    def joint(sim, a, b_, anchor, a_centre, b_centre, limits=None):
        """Join global shapes a and b at world point `anchor` (positions are relative to centres)."""
        if limits is None:
            sim, _ = add_fixed_joint_to_scene(sim, static_params, a, b_, anchor - a_centre, anchor - b_centre)
            return sim
        sim, _ = add_revolute_joint_to_scene(
            sim, static_params, a, b_, anchor - a_centre, anchor - b_centre, motor_on=True,
            motor_power=params.motor_power, has_joint_limits=True, min_rotation=limits[0], max_rotation=limits[1])
        return sim

    t = layout.torso
    for leg, (thigh, shank, foot) in enumerate(layout.legs):
        hip_i, knee_i = 1 + 2 * leg, 2 + 2 * leg  # positions in JOINT_NAMES
        c = centres
        sim = joint(sim, t, thigh, jnp.array([x, hip_y]), c[t], c[thigh], (JOINT_MIN[hip_i], JOINT_MAX[hip_i]))
        sim = joint(sim, thigh, shank, jnp.array([x, knee_y]), c[thigh], c[shank], (JOINT_MIN[knee_i], JOINT_MAX[knee_i]))
        sim = joint(sim, shank, foot, jnp.array([x, ankle_y]), c[shank], c[foot])  # fixed ankle
    head_global = n_poly + layout.head
    sim = joint(sim, t, head_global, neck_base, torso_c, head_c, (JOINT_MIN[0], JOINT_MAX[0]))
    return sim


def joint_angles(sim, layout: BodyLayout) -> jnp.ndarray:
    """Relative angle (rad) of each motorised joint, in JOINT_NAMES order. Proprioception for 005."""
    rotation = jnp.concatenate([sim.polygon.rotation, sim.circle.rotation])  # global shape index
    j = jnp.array(layout.motor_joints)
    return rotation[sim.joint.b_index[j]] - rotation[sim.joint.a_index[j]] - sim.joint.rotation[j]


def target_angles(action: jnp.ndarray) -> jnp.ndarray:
    """Action in [-1, 1] -> target angle: 0 is neutral, +1 the upper limit, -1 the lower limit."""
    a = jnp.clip(action, -1.0, 1.0)
    return jnp.where(a >= 0, a * JOINT_MAX, -a * JOINT_MIN)


def to_controls(action, sim, layout: BodyLayout, params: BodyParams, num_controls: int) -> jnp.ndarray:
    """The agent's action (NUM_ACTIONS,) -> Jax2D control vector (num_joints + num_thrusters,).

    Posture control (A-013): each motor is driven toward its target angle in proportion to the
    error, clipped to Jax2D's [-1, 1] motor range. Fixed joints and thrusters get 0.
    """
    error = target_angles(action) - joint_angles(sim, layout)
    motor = jnp.clip(params.stiffness * error, -1.0, 1.0)
    return jnp.zeros(num_controls).at[jnp.array(layout.motor_joints)].set(motor)
