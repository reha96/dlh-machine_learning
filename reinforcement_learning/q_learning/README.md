# Q-learning

Reinforcement learning fundamentals and the Q-learning algorithm — the
value-based, model-free, off-policy method — built up through the core
concepts (MDPs, policies, value functions, exploration), implemented on
FrozenLake, and validated by the project quiz.

> **Scope note:** this project includes the concept quiz (all 7 questions
> validated) and the five `#advanced` coding tasks 0–4, all completed.

---

## Learning Objectives

| # | Concept |
|---|---------|
| 1 | What is a Markov Decision Process? |
| 2 | What is an environment? |
| 3 | What is an agent? |
| 4 | What is a state? |
| 5 | What is a policy function? |
| 6 | What is a value function? a state-value function? an action-value function? |
| 7 | What is a discount factor? |
| 8 | What is the Bellman equation? |
| 9 | What is epsilon greedy? |
| 10 | What is Q-learning? |

---

## Task-by-Task Reference

### Task 0 — Load the Environment (`0-load_env.py`)

**Challenge:** Get a FrozenLake environment whose transitions and layout
can be inspected directly — with optional custom maps and slippery ice.

**Approach:** Thin wrapper over `gymnasium.make('FrozenLake-v1', ...)`,
forwarding `desc`, `map_name` and `is_slippery`, and pinning
`render_mode='ansi'` so later tasks can render the board as text. With
both `desc` and `map_name` None, gymnasium generates a random 8x8 map.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| `gymnasium.make('FrozenLake-v1')` | Pre-made environment with an inspectable transition dict `env.unwrapped.P` |
| `render_mode='ansi'` | Makes `env.render()` return the board as printable text |

> **Key takeaway:** In gymnasium, `env.unwrapped.P[s][a]` is the full
> transition model — [(probability, next state, reward, done)] — which
> is what makes tabular Q-learning possible.

### Task 1 — Initialize Q-table (`1-q_init.py`)

**Challenge:** Give the agent a value table sized to any environment.

**Approach:** Zeros array of shape `(observation_space.n,
action_space.n)` — "everything is unknown, everything is worth 0".

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| `np.zeros((n_states, n_actions))` | Optimistic-neutral initialization for value iteration |

> **Key takeaway:** The Q-table *is* the action-value function: rows are
> states, columns are actions.

### Task 2 — Epsilon Greedy (`2-epsilon_greedy.py`)

**Challenge:** Balance exploration and exploitation with a single
reproducible random draw.

**Approach:** Draw `p = np.random.uniform(0, 1)`; if `p < epsilon` pick
`np.random.randint(Q.shape[1])`, else `np.argmax(Q[state])`. Seeded
streams make the choice reproducible — the checker pins exact draws.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| `np.random.uniform` coin flip | One draw decides explore vs exploit |
| `np.random.randint` exploration | Uniform over all actions, including suboptimal ones |

> **Key takeaway:** Epsilon-greedy is exploration as a *probability*,
> not a schedule — decay happens outside, in `train`.

### Task 3 — Q-learning (`3-q_learning.py`)

**Challenge:** Improve the Q-table through 5000 episodes so that values
propagate backward from the goal — deterministically, draw-for-draw.

**Approach:** Each episode resets the environment and runs `max_steps`
temporal-difference updates — `Q[s,a] += alpha * (r + gamma * max
Q[s'] - Q[s,a])` — using `epsilon_greedy` for action selection. Hole
and goal states are absorbing with reward 0, so steps past termination
reinforce zeros; exploration decays between episodes as `min_epsilon +
(1 - min_epsilon) * exp(-epsilon_decay * episode)`.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| TD(0) / Bellman update | Bootstraps the value of a state off the best next-state value |
| Exponential epsilon decay | `min + (1-min)·e^(-decay·episode)` floors exploration at `min_epsilon` |
| Absorbing terminals | FrozenLake terminal states self-loop with reward 0 — updates stay consistent |

> **Key takeaway:** Q-learning is off-policy: the epsilon-greedy behavior
> policy explores, but the update always targets the *greedy* value —
> that mismatch is what makes it converge to the optimal Q-table.

### Task 4 — Play (`4-play.py`)

**Challenge:** Watch the trained agent cross the lake — rendering every
board state, including the final one.

**Approach:** From the already-reset environment, loop: render the
current board, take `np.argmax(Q[state])` (always exploit), step, and
break on termination. One extra render after the loop captures the
final state. The ANSI highlight of the agent cell is converted to
backticks to match the expected transcript.

**New techniques introduced:**

| Technique | Purpose |
|-----------|---------|
| Render-before-step snapshots | First board shows the initial state with a blank action line |
| ANSI → backtick cleanup | `env.render()` highlights the agent with escape codes; the expected format wraps the cell in backticks |

> **Key takeaway:** With a converged Q-table the greedy policy is the
> optimal policy — "learning" was in the values, not the policy.

---

## Concept Reference

### The RL loop

An **agent** acts inside an **environment**: it perceives the current
state, picks an action, and receives a reward plus a new state. This
cycle repeats and the goal is to maximize cumulative (discounted) reward.
Unlike supervised learning there are no labeled examples — the reward
signal is the only feedback, and the agent generates its own training
data through trial and error.

### Markov Decision Processes

An MDP formalizes the loop as a tuple (S, A, P, R, γ): states, actions,
transition probabilities, reward function, discount factor. The Markov
property says the next state depends only on the current state and
action — not on history. The **expected return** is the discounted sum
of future rewards; γ close to 0 makes the agent myopic, γ close to 1
far-sighted. The **Bellman equation** relates a state's value to its
successors' values and is the foundation of the update rule.

### Policy function

A policy π maps states to actions — it is *how the agent should behave*.
It can be deterministic (one action per state) or stochastic (a
probability distribution over actions). In RL the policy is a **learned**
function: it starts useless and improves with experience.

### Value function

A value function estimates *how good it is* to be in a state (or to take
an action in a state): the reward the agent **could expect to receive in
the future** from there. A state-value function V(s) scores states; an
action-value function Q(s, a) scores state-action pairs — the Q-table
is the latter. Like the policy, it is **learned**.

### Epsilon-greedy

Epsilon-greedy is the standard way to **balance exploration and
exploitation**: with probability ε take a random action (explore), with
probability 1-ε take the best known action (exploit). ε typically starts
high and decays as the Q-table improves.

### Q-learning

Q-learning is a **reinforcement learning algorithm** — specifically a
**value-based**, model-free, off-policy method. It learns an
action-value function Q(s, a) ("quality") and updates it with the Bellman
temporal-difference rule:

```
Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))
```

Once Q converges, the optimal policy follows for free: pick the action
with the highest Q-value.

---

## Quiz Summary (validated, 0 errors)

| # | Question | Answer(s) |
|---|----------|-----------|
| 0 | What is reinforcement learning? | Its own subcategory of machine learning |
| 1 | What is an environment? | The place in which actions can be performed |
| 2 | An agent chooses its action based on: | All of the above — the current state, the value function, the policy function, and the previous reward |
| 3 | What is a policy function? | A description of how the agent should behave; a function that is learned |
| 4 | What is a value function? | A description of how the agent could be rewarded in the future; a function that is learned |
| 5 | What is epsilon-greedy? | A balance of exploration and exploitation |
| 6 | What is Q-learning? | A reinforcement learning algorithm; a value-based learning algorithm |

---

## Resources

- [MIT 6.S191: Reinforcement Learning](https://intranet-dlh.hbtn.io/rltoken/saQI8BvlKV60MENEf_43MA)
- [An introduction to Reinforcement Learning](https://intranet-dlh.hbtn.io/rltoken/gOyUyOcWBr5QnuXhgJuVlw)
- [An Introduction to Q-Learning: A Tutorial For Beginners](https://intranet-dlh.hbtn.io/rltoken/c9NpSay4kyBNipR9cwPouw)
- [Q-Learning (GeeksforGeeks)](https://intranet-dlh.hbtn.io/rltoken/EYIHlSinClcDSXQ9TnuXLg)
- [MDPs - Structuring a Reinforcement Learning Problem](https://intranet-dlh.hbtn.io/rltoken/YUp-gcE1R9mC1cjjfvFh2w)
- [Expected Return - What Drives an RL Agent](https://intranet-dlh.hbtn.io/rltoken/BKs-9m9ep0sTz8V-EjoGrQ)
- [Policies and Value Functions](https://intranet-dlh.hbtn.io/rltoken/i3LsCe2sGI5kM1Qzr0d6Rg)
- [What do RL Algorithms Learn - Optimal Policies](https://intranet-dlh.hbtn.io/rltoken/3nofOjrYYD1ghpMOEkG02g)
- [Q-Learning Explained](https://intranet-dlh.hbtn.io/rltoken/v3Bnyaow4gRx6K0os1GsSA)
- [Exploration vs. Exploitation](https://intranet-dlh.hbtn.io/rltoken/igctuWgpbqhykidsjEwZxQ)
- [Q-Learning Tutorial: FrozenLake-v1](https://intranet-dlh.hbtn.io/rltoken/U-tHCRc7pwL9rQNcfcJNag)
- [Q-Learning: Implementation](https://intranet-dlh.hbtn.io/rltoken/Z42tZf3ntSP9nXsoX7PfXg)
- [Markov Decision Processes](https://intranet-dlh.hbtn.io/rltoken/IRn9ww1sX2MQSCsqwgUhSA)
- [Reinforcement Learning (Wikipedia)](https://intranet-dlh.hbtn.io/rltoken/5UL4o3rRKzaKgdn_KZbk4g)
- [Markov Decision Process (Wikipedia)](https://intranet-dlh.hbtn.io/rltoken/qdx8Ngc-KwHS4tEqYFhgcw)
- [Q-learning (Wikipedia)](https://intranet-dlh.hbtn.io/rltoken/6PTuLv2ydxZMNSoHo2H__A)
- [Gymnasium](https://intranet-dlh.hbtn.io/rltoken/SsIl9ONmw0QdnKM3JCrJEw)
- [Gymnasium: Frozen Lake env](https://intranet-dlh.hbtn.io/rltoken/JV_5-FJjBJWz86dKtlkeSg)
- [Gymnasium: Q-Learning with FrozenLake](https://intranet-dlh.hbtn.io/rltoken/RoH_yN8UOWnfH8NwrYQ_cw)
- [Gymnasium: Env API](https://intranet-dlh.hbtn.io/rltoken/lI4cmpbu0UYJGH7G4moxew)
