# Snake AI Control Panel

An interactive interface for training and watching reinforcement-learning agents (Q-learning and SARSA) play Snake.

## Quick start (no Python needed)
Double-click SnakeAIControlPanel.exe.
The first launch can take a few seconds. If Windows shows "Windows protected your PC",
click "More info", then "Run anyway" (the program is unsigned, not harmful).

## Run from source
pip install -r requirements.txt
python snake_app.py

## Run
    pip install -r requirements.txt
    python snake_app.py

## Build the executable (Windows: produces dist\SnakeAIControlPanel.exe)
    pyinstaller --onefile --windowed --name SnakeAIControlPanel snake_app.py

## How to use
1. Choose an agent.
2. Pick a preset or move the sliders (learning rate, discount, randomness).
3. Press Train and watch the learning curve update.
4. Press "Watch the AI play". The panel shows what the snake sees and the value it gives each move.

## Folder layout
    snake_app.py        the control panel (interface + training loop)
    agents/             agent.py, q_learning.py, sarsa.py, __init__.py  (from the AI class project)
    snake/              game.py, __init__.py                            (from the AI class project)

Credits: the Snake game and the agent classes come from the group AI project (Nem, Joey, Lan).
The control panel and this report are my own work for the HCI course.