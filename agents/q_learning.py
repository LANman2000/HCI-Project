"""Tabular Q-learning agent for the SnakeGame environment.

The Agent base class supplies epsilon-greedy action selection, the Q-table,
hyperparameters, and epsilon decay. This class implements only the
Q-learning update rule.
"""

from __future__ import annotations

try:
    # Package import: from agents.q_learning import QLearningAgent
    from .agent import Agent
except ImportError:
    # Direct module import when running from inside the agents directory.
    from agent import Agent


class QLearningAgent(Agent):
    """Off-policy, tabular Q-learning agent.

    The inherited Agent methods are used for action selection and exploration:
      - choose_action(state)
      - best_action(state)
      - decay_epsilon()

    Q-learning update:
        target = reward                                  if done
        target = reward + gamma * max_a Q(next_state, a) otherwise

        Q(state, action) += alpha * (target - Q(state, action))

    `next_action` is accepted to match the shared Agent interface, but is
    intentionally not used: Q-learning bootstraps from the best next action,
    not from the action actually selected (which is the SARSA update).
    """

    def __init__(
        self,
        n_actions,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05,
        seed=None,
    ):
        super().__init__(
            n_actions,
            learning_rate,
            discount_factor,
            epsilon,
            epsilon_decay,
            epsilon_min,
            seed,
        )

    def update(
        self,
        state: tuple[int, ...],
        action: int,
        reward: float,
        next_state: tuple[int, ...],
        next_action: int | None,
        done: bool,
    ) -> None:
        current_q = self.q_values[state][action]

        if done:
            # A terminal state has no future value to bootstrap from.
            target = reward
        else:
            # Off-policy Q-learning uses the maximum next-state action value.
            # Discount_factor: α
            # Learning rate: γ
            target = reward + self.discount_factor * self.q_values[next_state].max()

        self.q_values[state][action] = current_q + self.learning_rate * (
            target - current_q
        )
