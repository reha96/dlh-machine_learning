#!/usr/bin/env python3
"""Initialize the Q-table for a discrete FrozenLake environment.

The module exposes q_init(), which builds the zero-valued Q-table used
by the Q-learning algorithm.
"""
import numpy as np


def q_init(env):
    """Initialize the Q-table.

    Args:
        env (gymnasium.Env): frozen lake environment whose observation
            and action spaces are discrete.

    Returns:
        numpy.ndarray: Q-table of zeros with shape
        (env.observation_space.n, env.action_space.n).
    """
    # one row per state, one column per action
    return np.zeros((env.observation_space.n, env.action_space.n))
