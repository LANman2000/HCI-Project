"""Snake AI Control Panel: an interactive interface for training and watching reinforcement-learning agents.

Run:  python snake_app.py
Build an executable:  pyinstaller --onefile --windowed --name SnakeAIControlPanel snake_app.py

The user picks an agent, tunes its learning settings with sliders, trains it while a live chart updates,
then watches the trained snake play while the app explains what the snake sees and how it chooses.
"""
import queue
import random
import threading
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from agents.q_learning import QLearningAgent
try:
    from agents.sarsa import SARSA
except ImportError:
    from agents.sarsa import SarsaAgent as SARSA
from snake.game import SnakeGame

AGENTS = {"Q-learning": QLearningAgent, "SARSA": SARSA}
ACTION_NAMES = ["Straight", "Turn right", "Turn left"]
HEADINGS = ["Up", "Right", "Down", "Left"]
GRID, CELL = 10, 32
# name: (learning_rate, discount_factor, epsilon, epsilon_decay, epsilon_min)
PRESETS = {
    "Default settings": (0.1, 0.99, 1.0, 0.995, 0.05),
    "Small learning steps (0.01)": (0.01, 0.99, 1.0, 0.995, 0.05),
    "Huge learning steps (0.5)": (0.5, 0.99, 1.0, 0.995, 0.05),
    "Lots of random moves (min 0.2)": (0.1, 0.99, 1.0, 0.995, 0.2),
}


# ======================= core logic (no GUI) =======================
_DELTA = {SnakeGame.UP: (0, -1), SnakeGame.RIGHT: (1, 0), SnakeGame.DOWN: (0, 1), SnakeGame.LEFT: (-1, 0)}


def _danger(game, direction):
    dx, dy = _DELTA[direction]
    x, y = game.snake[0][0] + dx, game.snake[0][1] + dy
    if not (0 <= x < game.grid_size and 0 <= y < game.grid_size):
        return 1
    return int((x, y) in game.snake and (x, y) != game.snake[-1])   # the tail moves away, so it is safe


def encode_state(game):
    """What the snake sees: 11 yes/no numbers (danger x3, heading x4, food direction x4)."""
    d, (hx, hy), (fx, fy) = game.direction, game.snake[0], game.food
    return (_danger(game, d), _danger(game, (d + 1) % 4), _danger(game, (d - 1) % 4),
            *(int(d == i) for i in range(4)),
            int(fy < hy), int(fx > hx), int(fy > hy), int(fx < hx))


def make_agent(name, p):
    lr, disc, eps, decay, eps_min = p
    return AGENTS[name](n_actions=SnakeGame.N_ACTIONS, learning_rate=lr, discount_factor=disc,
                        epsilon=eps, epsilon_decay=decay, epsilon_min=eps_min)


def evaluate(agent, games=50, random_policy=False, seed=9_000_000):
    """Average score with random moves switched off, on games the agent has never seen."""
    rng, scores = random.Random(seed), []
    for i in range(games):
        g = SnakeGame(grid_size=GRID, seed=seed + i)
        done = False
        while not done:
            a = rng.choice(SnakeGame.ACTIONS) if random_policy else agent.best_action(encode_state(g))
            _, _, done, info = g.step(a)
        scores.append(info["score"])
    return float(np.mean(scores))


def train_worker(agent, episodes, stop, out):
    scores = []
    for ep in range(episodes):
        if stop.is_set():
            break
        game = SnakeGame(grid_size=GRID, seed=ep)          # a different game every episode
        s = encode_state(game)
        a = agent.choose_action(s)
        done = False
        while not done:
            _, r, done, info = game.step(a)
            s2 = encode_state(game)
            a2 = None if done else agent.choose_action(s2)
            agent.update(s, a, r, s2, a2, done)
            s, a = s2, a2
        agent.decay_epsilon()
        scores.append(info["score"])
        if (ep + 1) % 25 == 0:
            out.put(("progress", ep + 1, episodes, list(scores), agent.epsilon))
    out.put(("done", len(scores), list(scores), evaluate(agent), evaluate(agent, random_policy=True)))


# ============================ the interface ============================
class App:
    def __init__(self, root):
        self.root, self.agent, self.agent_name = root, None, None
        self.busy, self.stop, self.msgs, self.game = False, threading.Event(), queue.Queue(), None
        root.title("Snake AI Control Panel")

        left = ttk.Frame(root, padding=8)
        left.grid(row=0, column=0, sticky="n")
        ttk.Label(left, text="1. Choose an agent", font=("Arial", 11, "bold")).pack(anchor="w")
        self.agent_box = ttk.Combobox(left, values=list(AGENTS), state="readonly", width=28)
        self.agent_box.set("Q-learning")
        self.agent_box.pack(anchor="w", pady=(0, 8))
        ttk.Label(left, text="2. Tune its learning", font=("Arial", 11, "bold")).pack(anchor="w")
        self.preset = ttk.Combobox(left, values=list(PRESETS), state="readonly", width=28)
        self.preset.set("Default settings")
        self.preset.bind("<<ComboboxSelected>>", lambda e: self.apply_preset())
        self.preset.pack(anchor="w")
        self.sliders = {}
        for key, label, lo, hi, res in [
                ("lr", "Learning rate: size of each learning step", 0.01, 0.5, 0.01),
                ("disc", "Discount factor: care about the future", 0.5, 0.99, 0.01),
                ("eps", "Starting epsilon: random moves at the start", 0.1, 1.0, 0.05),
                ("decay", "Epsilon decay: how fast randomness fades", 0.99, 0.999, 0.001),
                ("min", "Minimum epsilon: randomness that stays", 0.01, 0.2, 0.01),
                ("episodes", "Practice games", 500, 5000, 500)]:
            ttk.Label(left, text=label).pack(anchor="w", pady=(6, 0))
            self.sliders[key] = tk.Scale(left, from_=lo, to=hi, resolution=res, orient="horizontal",
                                         length=270, digits=4 if res < 0.01 else 3)
            self.sliders[key].pack(anchor="w")
        self.apply_preset()
        ttk.Label(left, text="3. Train, then watch", font=("Arial", 11, "bold")).pack(anchor="w", pady=(10, 0))
        row = ttk.Frame(left)
        row.pack(anchor="w", pady=4)
        self.train_btn = ttk.Button(row, text="Train", command=self.start_training)
        self.train_btn.pack(side="left")
        self.stop_btn = ttk.Button(row, text="Stop", command=self.stop.set, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.watch_btn = ttk.Button(row, text="Watch the AI play", command=self.watch, state="disabled")
        self.watch_btn.pack(side="left")
        self.progress = ttk.Progressbar(left, length=270)
        self.progress.pack(anchor="w")
        self.status = ttk.Label(left, text="Pick settings and press Train.", wraplength=270, justify="left")
        self.status.pack(anchor="w", pady=4)
        ttk.Label(left, text="Playback speed (ms per move)").pack(anchor="w")
        self.speed = tk.Scale(left, from_=30, to=400, orient="horizontal", length=270)
        self.speed.set(120)
        self.speed.pack(anchor="w")

        mid = ttk.Frame(root, padding=8)
        mid.grid(row=0, column=1, sticky="n")
        self.canvas = tk.Canvas(mid, width=GRID * CELL, height=GRID * CELL, bg="#FFF6E5", highlightthickness=2,
                                highlightbackground="black")
        self.canvas.pack()
        self.score_lbl = ttk.Label(mid, text="Score: -", font=("Arial", 12, "bold"))
        self.score_lbl.pack(anchor="w", pady=(6, 0))
        self.info = tk.Label(mid, text="Train an agent, then press 'Watch the AI play'.\nThis box explains what it sees "
                             "and how it decides.", justify="left", anchor="nw", width=44, height=9, font=("Consolas", 9))
        self.info.pack(anchor="w")

        right = ttk.Frame(root, padding=8)
        right.grid(row=0, column=2, sticky="n")
        self.fig = Figure(figsize=(5.2, 4.2), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.plot_canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.plot_canvas.get_tk_widget().pack()
        self.draw_chart([], "Learning curve")
        self.draw_board(SnakeGame(grid_size=GRID, seed=0))
        root.after(100, self.poll)

    # ---- settings ----
    def apply_preset(self):
        for key, v in zip(["lr", "disc", "eps", "decay", "min"], PRESETS[self.preset.get()]):
            self.sliders[key].set(v)

    def params(self):
        s = self.sliders
        return (s["lr"].get(), s["disc"].get(), s["eps"].get(), s["decay"].get(), s["min"].get())

    # ---- training ----
    def start_training(self):
        self.agent_name = self.agent_box.get()
        self.agent = make_agent(self.agent_name, self.params())        # a fresh agent each time
        episodes = int(self.sliders["episodes"].get())
        self.busy = True
        self.stop.clear()
        for b, st in [(self.train_btn, "disabled"), (self.watch_btn, "disabled"), (self.stop_btn, "normal")]:
            b.config(state=st)
        self.progress.config(maximum=episodes, value=0)
        self.status.config(text="Training...")
        threading.Thread(target=train_worker, args=(self.agent, episodes, self.stop, self.msgs), daemon=True).start()

    def poll(self):
        try:
            while True:
                msg = self.msgs.get_nowait()
                if msg[0] == "progress":
                    _, ep, total, scores, eps = msg
                    self.progress.config(value=ep)
                    self.status.config(text=f"Game {ep}/{total}   random moves now: {eps:.0%}")
                    self.draw_chart(scores, f"{self.agent_name} learning curve")
                else:
                    _, n, scores, trained, rand = msg
                    self.draw_chart(scores, f"{self.agent_name} learning curve")
                    self.status.config(text=f"Done after {n} games.\nOn 50 NEW games with random moves off:\n"
                                            f"  trained snake: {trained:.1f} apples\n  random moves: {rand:.1f} apples")
                    self.busy = False
                    self.train_btn.config(state="normal")
                    self.stop_btn.config(state="disabled")
                    self.watch_btn.config(state="normal")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def draw_chart(self, scores, title):
        self.ax.clear()
        if scores:
            self.ax.plot(scores, color="#FF9A76", alpha=0.4, label="Each game")
            if len(scores) >= 50:
                self.ax.plot(range(49, len(scores)), np.convolve(scores, np.ones(50) / 50, "valid"),
                             color="#805FBF", linewidth=2, label="Average of 50 games")
            self.ax.legend(loc="upper left")
        self.ax.set_title(title)
        self.ax.set_xlabel("Practice game")
        self.ax.set_ylabel("Apples eaten")
        self.fig.tight_layout()
        self.plot_canvas.draw_idle()

    # ---- watching ----
    def watch(self):
        if self.busy or self.agent is None:
            return
        self.game = SnakeGame(grid_size=GRID, seed=random.randrange(10 ** 6))
        self.tick()

    def tick(self):
        g = self.game
        s = encode_state(g)
        q = self.agent.q_values[s]
        a = self.agent.best_action(s)
        heading = HEADINGS[int(np.argmax(s[3:7]))]
        food = [n for n, v in zip(HEADINGS, s[7:11]) if v] or ["here"]
        lines = [f"What the snake sees:", f"  danger ahead/right/left: {s[0]}/{s[1]}/{s[2]}",
                 f"  heading: {heading}    apple is: {' and '.join(food)}", "", "Value it gives each move:"]
        lines += [f"  {'>>' if i == a else '  '} {n:<11}{q[i]:7.2f}" for i, n in enumerate(ACTION_NAMES)]
        if not q.any():
            lines.append("(never seen this situation: it is guessing)")
        _, _, done, info = g.step(a)
        self.draw_board(g)
        self.score_lbl.config(text=f"Score: {info['score']}")
        if done:
            lines += ["", f"Game over ({info['death_reason']}). Final score: {info['score']}"]
        self.info.config(text="\n".join(lines))
        if not done:
            self.root.after(int(self.speed.get()), self.tick)

    def draw_board(self, g):
        c = self.canvas
        c.delete("all")
        fx, fy = g.food
        c.create_oval(fx * CELL + 4, fy * CELL + 4, (fx + 1) * CELL - 4, (fy + 1) * CELL - 4, fill="#FF6F91", outline="black")
        for i, (x, y) in enumerate(g.snake):
            c.create_rectangle(x * CELL + 1, y * CELL + 1, (x + 1) * CELL - 1, (y + 1) * CELL - 1,
                               fill="#4B2E83" if i == 0 else "#805FBF", outline="black")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()