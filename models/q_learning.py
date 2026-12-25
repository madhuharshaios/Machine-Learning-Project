import ast
import json
import os
import random

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.01,
    ):
        self.actions = ["KEEP", "CHANGE"]
        self.q_table = {}
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

    def get_state(self, queue_length, signal, signal_duration):
        if queue_length == 0:
            queue = 0
        elif queue_length <= 3:
            queue = 1
        elif queue_length <= 6:
            queue = 2
        else:
            queue = 3

        # More duration buckets give the agent a clearer indication of how
        # long the current signal has been active.
        if signal_duration < 5:
            duration = 0
        elif signal_duration < 10:
            duration = 1
        elif signal_duration < 15:
            duration = 2
        else:
            duration = 3

        return (queue, signal, duration)

    def _ensure_state(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions), dtype=float)

    def choose_action(self, state):
        self._ensure_state(state)
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        return self.actions[int(np.argmax(self.q_table[state]))]

    def learn(self, state, action, reward, next_state):
        self._ensure_state(state)
        self._ensure_state(next_state)
        action_index = self.actions.index(action)
        old_value = self.q_table[state][action_index]
        next_max = float(np.max(self.q_table[next_state]))
        target = float(reward) + self.discount_factor * next_max
        new_value = old_value + self.learning_rate * (target - old_value)
        self.q_table[state][action_index] = new_value

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def save(self, filename="models/q_table.json"):
        directory = os.path.dirname(filename)
        if directory:
            os.makedirs(directory, exist_ok=True)
        data = {
            "epsilon": self.epsilon,
            "q_table": {str(state): values.tolist() for state, values in self.q_table.items()},
        }
        with open(filename, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

    def load(self, filename="models/q_table.json"):
        if not os.path.exists(filename):
            return
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
        self.epsilon = data.get("epsilon", self.epsilon)
        for state_text, values in data.get("q_table", {}).items():
            # literal_eval safely parses tuple keys without executing code.
            state = ast.literal_eval(state_text)
            self.q_table[state] = np.array(values, dtype=float)
