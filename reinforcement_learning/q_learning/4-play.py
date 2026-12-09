#!/usr/bin/env python3
"""Play one episode of FrozenLake with a fully greedy policy.

The module exposes play(), which exploits a Q-table to cross the frozen
lake once, returning the reward collected and the rendered boards
captured along the way.
"""
import numpy as np


def play(env, Q, max_steps=100):
    """Play one episode always choosing the greedy action.

    The environment is expected to have been reset already and to have
    been created with render_mode="ansi".  The board is rendered before
    every step, so the first snapshot shows the initial state, and one
    final snapshot is captured once the episode has ended.

    Args:
        env (gymnasium.Env): frozen lake environment already reset.
        Q (numpy.ndarray): Q-table of shape (states, actions).
        max_steps (int): maximum number of steps in the episode.

    Returns:
        (float, list): total reward of the episode and the list of
        rendered board strings with the agent cell in quotes.
    """
    total_rewards = 0
    rendered_outputs = []
    state = env.unwrapped.s

    for _ in range(max_steps):
        # snapshot the board before acting: the first render shows the
        # initial state and carries a blank action line
        rendered_outputs.append(format_render(env.render()).rstrip())
        action = int(np.argmax(Q[state]))
        state, reward, terminated, truncated, _ = env.step(action)
        total_rewards += reward
        if terminated or truncated:
            break

    # final snapshot of the terminal board keeps its trailing newline
    rendered_outputs.append(format_render(env.render()))
    return total_rewards, rendered_outputs


def format_render(rendered):
    """Replace the ANSI highlight of the agent cell with quotes.

    Args:
        rendered (str): raw string returned by env.render().

    Returns:
        str: the same board with the agent cell wrapped in double
        quotes.
    """
    return rendered.replace('\x1b[41m', '"').replace('\x1b[0m', '"')
