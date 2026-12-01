"""Base class for all agents"""
from abc import ABC, abstractmethod
from collections import defaultdict  # For creating dictionaries with default '0' values
import random 
import numpy as np

class Agent(ABC):
    # Constructor
    def __init__(self, n_actions, learning_rate=0.1, discount_factor=0.99, 
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.05, seed=None):
        self.n_actions = n_actions                      # Number of possible actions (3 for Snake)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon                          # Exploration rate (1 = fully random)
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.rng = random.Random(seed)                      # Private random number generator
        self.q_values = defaultdict(lambda: np.zeros(self.n_actions))  # For states that haven't been visited yet

    """Shared behavior for all agents"""
    # Epsilon-greedy action selection
    def choose_action(self, state):
        if self.rng.random() < self.epsilon:                # Roll a random number between 0 and 1
            return self.rng.randint(0, self.n_actions - 1)  # If it’s less than epsilon, pick a random action (explore)
        else: return self.best_action(state)                # Otherwise, pick the best-known action based on Q-values (exploit)

    # Greedy action selection based on Q-values
    def best_action(self, state):
        q = self.q_values[state]                    # Gets the Q-values for the given state
        best = np.flatnonzero(q == q.max())         # Find all actions with the maximum Q-value
        return int(self.rng.choice(list(best)))     # Randomly choose among the best actions

    # Decay the epsilon value over time
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    @abstractmethod # Forces every subclass to implement update
    def update(self, state, action, reward, next_state, next_action, done):
        raise NotImplementedError("Subclasses should implement this method.")

    # String description of the agent
    def __repr__(self):
        return (f"{type(self).__name__}(alpha={self.learning_rate}, gamma={self.discount_factor}, "
                f"epsilon={self.epsilon:.3f}, states_seen={len(self.q_values)})")