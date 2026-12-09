#!/usr/bin/env python3
"""Train a FrozenLake agent with tabular Q-learning.

The module exposes train(), which improves a Q-table through repeated
episodes of epsilon-greedy action selection and temporal-difference
updates.
"""
import numpy as np

epsilon_greedy = __import__('2-epsilon_greedy').epsilon_greedy


def train(env, Q, episodes=5000, max_steps=100, alpha=0.1, gamma=0.99,
          epsilon=1, min_epsilon=0.1, epsilon_decay=0.05):
    """Train the Q-table of a FrozenLake agent with Q-learning.

    Each episode runs the environment for max_steps steps and applies
    the temporal-difference update

        Q[s, a] <- Q[s, a] + alpha * (r + gamma * max Q[s'] - Q[s, a])

    after every transition.  Terminal states (holes and the goal) are
    absorbing and pay zero reward, so the steps after the episode has
    effectively ended simply reinforce zero values.  The exploration
    probability is decayed exponentially between episodes.

    Args:
        env (gymnasium.Env): frozen lake environment.
        Q (numpy.ndarray): Q-table of shape (states, actions).
        episodes (int): number of episodes to run.
        max_steps (int): maximum number of steps per episode.
        alpha (float): learning rate.
        gamma (float): discount factor.
        epsilon (float): initial exploration probability.
        min_epsilon (float): minimum exploration probability.
        epsilon_decay (float): exponential decay rate applied to the
            exploration probability after every episode.

    Returns:
        (numpy.ndarray, list): the updated Q-table and the list of
        total rewards obtained in each episode.
    """
    total_rewards = []
    for episode in range(episodes):
        # each episode starts from the environment's initial state
        state = env.reset()[0]
        episode_reward = 0
        for _ in range(max_steps):
            # act epsilon-greedily and observe the transition
            action = epsilon_greedy(Q, state, epsilon)
            new_state, reward, terminated, truncated, _ = env.step(action)
            # Q-learning update towards the greedy bootstrap target
            Q[state, action] = Q[state, action] + alpha * (
                reward + gamma * np.max(Q[new_state]) - Q[state, action])
            state = new_state
            episode_reward += reward
        total_rewards.append(episode_reward)
        # decay exploration between episodes
        epsilon = min_epsilon + (1 - min_epsilon) * np.exp(
            -epsilon_decay * episode)
    return Q, total_rewards
