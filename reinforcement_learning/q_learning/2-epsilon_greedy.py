#!/usr/bin/env python3
"""Epsilon-greedy action selection for a Q-table.

The module exposes epsilon_greedy(), which balances exploration and
exploitation when choosing an action in a given state.
"""
import numpy as np


def epsilon_greedy(Q, state, epsilon):
    """Choose an action using the epsilon-greedy policy.

    With probability epsilon a random action is explored, otherwise the
    action with the highest Q-value for the state is exploited.

    Args:
        Q (numpy.ndarray): Q-table of shape (states, actions).
        state (int): current state of the environment.
        epsilon (float): probability of exploring a random action.

    Returns:
        int: index of the chosen action.
    """
    # draw the exploration coin from the global numpy RNG
    p = np.random.uniform(0, 1)
    if p < epsilon:
        # explore: uniform random action over all actions
        action = np.random.randint(Q.shape[1])
    else:
        # exploit: greedy action with respect to the Q-table
        action = np.argmax(Q[state])
    return action
