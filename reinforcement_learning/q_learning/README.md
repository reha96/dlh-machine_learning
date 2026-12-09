# Q-learning

Reinforcement learning fundamentals and the Q-learning algorithm — the
value-based, model-free, off-policy method — built up through the core
concepts (MDPs, policies, value functions, exploration) and validated by
the project quiz. The five coding tasks are `#advanced` (optional) and
deliberately left out of scope.

> **Scope note:** the mandatory work in this project is the concept quiz
> (all 7 questions validated). Tasks 0–4 (`0-load_env.py` … `4-play.py`)
> carry the `#advanced` badge and are skipped on purpose.

---

## Learning Objectives

| # | Concept |
|---|---------|
| 1 | What reinforcement learning is, and how it differs from supervised/unsupervised learning |
| 2 | What an environment is in the agent–environment loop |
| 3 | What a Markov Decision Process (states, actions, transitions, rewards, discount) is |
| 4 | What a policy function is and how it drives action selection |
| 5 | What a value function is and why it predicts future reward |
| 6 | What the expected return / discounted return is |
| 7 | What epsilon-greedy is and how it balances exploration vs exploitation |
| 8 | What Q-learning is and how the Q-table is updated |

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
far-sighted.

### Policy function

A policy π maps states to actions — it is *how the agent should behave*.
It can be deterministic (one action per state) or stochastic (a
probability distribution over actions). In RL the policy is a **learned**
function: it starts useless and improves with experience.

### Value function

A value function estimates *how good it is* to be in a state (or to take
an action in a state): the reward the agent **could expect to receive in
the future** from there. Like the policy, it is **learned** — in
Q-learning the Q-table is the value function, initialized to zeros and
updated by experience.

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

It is *off-policy* because the action policy (epsilon-greedy) differs
from the update policy (greedy w.r.t. Q). Once Q converges, the optimal
policy follows for free: pick the action with the highest Q-value.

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
