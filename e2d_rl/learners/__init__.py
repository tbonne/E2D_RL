"""Learners: the rule by which one agent changes its own policy within its lifetime.

Each learner works on ONE agent with ONE stream of experience. A population is a `jax.vmap`
over independent learners, so no parameters or experience are shared (E2D: each agent learns
independently). Learners never compute a reward: it arrives through the step function.
"""
