#!/usr/bin/env python3
"""Load the FrozenLake environment from gymnasium.

The module exposes load_frozen_lake(), a thin wrapper around the
pre-made FrozenLake-v1 environment rendered as ansi text.
"""
import gymnasium


def load_frozen_lake(desc=None, map_name=None, is_slippery=False):
    """Load the pre-made FrozenLakeEnv environment.

    Args:
        desc (list): list of lists of strings describing a custom map,
            or None.
        map_name (str): name of a pre-made map ("4x4" or "8x8"), or
            None.  When both desc and map_name are None a random 8x8
            map is generated.
        is_slippery (bool): whether the ice is slippery, i.e. whether
            actions are stochastic.

    Returns:
        gymnasium.Env: the frozen lake environment, rendered as ansi.
    """
    # render_mode="ansi" makes env.render() return the board as text
    env = gymnasium.make('FrozenLake-v1', desc=desc, map_name=map_name,
                         is_slippery=is_slippery, render_mode='ansi')
    return env
