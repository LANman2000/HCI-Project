"""SARSA agent implementation"""
from agents.agent import Agent

class SARSA(Agent):
    def __init__(self, n_actions, learning_rate=0.1, discount_factor=0.99, 
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.05, seed=None):
        super().__init__(n_actions, learning_rate, discount_factor, epsilon, epsilon_decay, epsilon_min, seed)

    def update(self, state, action, reward, next_state, next_action, done):
        if done:
            target = reward
        else:
            target = reward + self.discount_factor * self.q_values[next_state][next_action]
        self.q_values[state][action] += self.learning_rate * (target - self.q_values[state][action])