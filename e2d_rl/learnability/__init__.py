"""TEMPORARY learnability checks. NEVER use this package in evolution runs.

This package holds hand-coded rewards, senses and episode resets that let a plain RL learner
test whether a world (or a body) can be learned at all, before the evolved reward network
exists (A-008). In E2D the reward must be grown from the genome, so nothing outside this
package may import it (a test checks this), and the whole package is deleted once the M1
learnability checks are done.
"""
