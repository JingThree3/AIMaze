# Maze AI Navigation

[English](#english) | [简体中文](#简体中文)

## English

A maze navigation application built with Python and Pygame. It supports both manual control and automated navigation through A* search, Q-learning, and a Deep Q-Network (DQN), with real-time visualization in a procedurally generated grid environment.

### Features

- Procedurally generated 10 × 10 grid mazes
- Four selectable modes: Player Control, A*, Q-learning, and DQN
- Real-time visualization of movement, pathfinding, and training status
- No external images, audio files, or datasets required
- Modular separation between navigation algorithms and game logic

### Algorithms

- **A* Search:** Heuristic-guided pathfinding with a priority queue
- **Q-Learning:** Tabular reinforcement learning based on environment rewards
- **Deep Q-Network:** Neural value approximation with experience replay and a target network

### Tech Stack

- Python
- Pygame
- PyTorch

### Project Structure

- `ai/Apathfinding.py` — A* pathfinding implementation
- `ai/DQN.py` — Deep Q-Network implementation
- `game/` — Maze generation, player logic, visualization, and controllers
- `main.py` — Application entry point and mode-selection menu

### Getting Started

Install the required packages:

```bash
pip install pygame torch
```

Start the application from the repository root:

```bash
python main.py
```

### How to Use

1. Select a navigation mode from the startup menu.
2. In **Player Control** mode, use the arrow keys to move through the maze.
3. In **A*** mode, the calculated path is visualized automatically.
4. In **Q-Learning** and **DQN** modes, the agent trains automatically while success and failure counts are displayed.
5. Use the on-screen restart button to reset supported modes.

### Current Scope

The project focuses on algorithm visualization and experimentation. The DQN implementation currently combines training and interaction in a single workflow and does not provide separate training and evaluation modes.

---

## 简体中文

基于 Python 与 Pygame 的迷宫导航应用，支持手动控制以及 A* 搜索、Q-learning 和深度 Q 网络（DQN）三种自动导航方式，并在程序化生成的网格环境中提供实时可视化。

### 项目功能

- 程序化生成 10 × 10 网格迷宫
- 提供手动控制、A*、Q-learning 和 DQN 四种可选模式
- 实时展示移动过程、路径搜索结果与训练状态
- 无需外部图片、音频文件或数据集
- 将导航算法与游戏逻辑分模块组织

### 算法实现

- **A* 搜索：** 基于优先队列和启发式函数进行路径搜索
- **Q-learning：** 根据环境奖励更新 Q 表并学习导航策略
- **深度 Q 网络：** 结合经验回放与目标网络近似动作价值函数

### 技术栈

- Python
- Pygame
- PyTorch

### 项目结构

- `ai/Apathfinding.py` — A* 路径搜索实现
- `ai/DQN.py` — 深度 Q 网络实现
- `game/` — 迷宫生成、玩家逻辑、可视化与控制器
- `main.py` — 应用入口与模式选择菜单

### 安装与运行

安装所需依赖：

```bash
pip install pygame torch
```

在仓库根目录启动应用：

```bash
python main.py
```

### 使用方式

1. 在启动菜单中选择导航模式。
2. 在 **Player Control** 模式下，使用方向键控制角色移动。
3. 在 **A*** 模式下，程序会自动展示路径搜索与移动过程。
4. 在 **Q-Learning** 和 **DQN** 模式下，智能体会自动训练，界面同步显示成功与失败次数。
5. 可通过界面中的重启按钮重置支持该功能的模式。

### 当前范围

项目主要用于算法可视化与实验。当前 DQN 实现将训练与交互放在同一流程中，暂未拆分独立的训练和评估模式。
基于pygame库实现了一款小型迷宫游戏，主要使用了A*寻路算法、Q-learning、Deep Q network三种算法来实现player在砖块环境的迷宫中自动寻路。


-其实就是一个三种算法的集合demo，这里因为写的较为简单，DQN并未设置训练/测试模式。
报告中包含算法思路
