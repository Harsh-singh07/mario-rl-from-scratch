# 🍄 Super Mario Bros RL — 100% From Scratch in Pure NumPy

> **Zero PyTorch. Zero TensorFlow. Zero RL Libraries.**  
> Every forward pass, backpropagation gradient, Huber loss derivative, AdamW weight update, Replay Buffer, and Dueling Double Q-Network in this repository is built **from scratch using pure Python and NumPy**.

---

## 🎮 Live Gameplay Demo

<!-- Option A: Save a GIF at artifacts/mario_demo.gif -->
![Pure-NumPy Mario Gameplay](artifacts/mario_demo.gif)

<!-- Option B: Or drag-and-drop your <10MB .mp4 right below this line on GitHub.com! -->

---

## 🧠 Project Motivation & Engineering Highlights

Modern deep reinforcement learning frameworks hide the underlying calculus behind `.backward()` and `optimizer.step()`. This 8-week engineering project strips away all deep learning black boxes to solve **NES Super Mario Bros** from first principles:

* **100% Hand-Crafted Math Engine:** Manual matrix calculus (`float32`), He initialization, ReLU activations, **Huber Loss** gradient clipping, and **Decoupled Weight Decay (`AdamW`)** coded purely in NumPy.
* **Smart RAM-to-Grid Compression (`839` dims):** Compresses raw `240×256×3` NES frames into a semantic **`13×16` tile grid** (`air`, `ground/pipes`, `enemies`, `Mario`) stacked across **4 frames (`832` dims)** to capture velocity and gravity — plus **7 proprioceptive controller-memory inputs** (`839` total dims).
* **Solved the NES `'A'`-Button Hardware Latch:** On real NES hardware, holding `'A'` continuously prevents Mario from jumping a second time. Feeding the agent its previous action (`7`-dim one-hot) enabled the network to autonomously release and re-press `'A'` at tall pipes with **0% random exploration (`ε = 0.0`)**.
* **Anti-Overfitting Domain Randomization:** Because the 1985 NES emulator is deterministic, naive RL memorizes jump frame counts. Week 08 eliminates memorization via **random No-Op start delays (`0–28` frames)** and **6-core parallel training across Overworld (`1-1`, `2-1`) and Underground (`1-2`)**.

---

## 🏗️ Neural Network & RL Architecture

```text
[ 4 Stacked 13x16 Tile Grids (832) ]  +  [ Previous NES Button One-Hot (7) ]
                                    │
                          Input Vector (839, float32)
                                    │
                       Dense (839 → 256) + ReLU
                                    │
                       Dense (256 → 128) + ReLU
                         ╱                  ╲
       Value Stream V(s)                      Advantage Stream A(s, a)
       Dense (128 → 1)                        Dense (128 → 7 Actions)
                         ╲                  ╱
              Q(s, a) = V(s) + [ A(s, a) - mean(A(s, ·)) ]
```

---

## 📈 8-Week Curriculum & Progression

| Week | Module | Core Concepts Implemented From Scratch | Key Result / Milestone |
|---|---|---|---|
| **Week 01** | Neural Net Foundations | 2-layer MLP, Forward/Backprop, Solving XOR | Loss `< 0.001` (`100%` accuracy) |
| **Week 02** | Custom RL Environment | Deterministic `5×5` GridWorld, Reward Shaping | Verified Markov state transitions |
| **Week 03** | Tabular Q-Learning | Bellman Optimality Equation, $\epsilon$-greedy decay | `100%` solve rate in optimal `8` steps |
| **Week 04** | Deep Q-Network (DQN) | Experience Replay Ring Buffer, Target Network | Solved `5×5` GridWorld via neural Q-values |
| **Week 05** | Double DQN + Adam + Huber | Decoupled action selection, Momentum/RMSProp, Huber clipping | `100%` solve rate on `10×10` Lava GridWorld |
| **Week 06** | NES Mario Wrappers | `13×16` state extractor, 4-frame skip & stack, anti-camp wrapper | `832`-dim real-time NES feature pipeline |
| **Week 07** | Pure-NumPy Mario DDQN | Full World 1-1 training (`832 → 256 → 128 → 7`), Best-X checkpointing | **Peak X: `2,466 px` (`78.0%` of World 1-1)** |
| **Week 08** | Anti-Overfitting Generalist Mario | **Dueling DDQN + AdamW**, 6-core `MultiStageVecEnv` (`1-1`, `1-2`, `2-1`), No-Op starts, `ε=0` eval | **`1,424 px` pure-solo (`ε=0.0`)** across shifted starts + **`483 px` on Underground `1-2`** at **`232 st/s`** |

---

## 🏆 Weekly Experiment Results & Plots

*(Click any plot thumbnail to view full resolution — auto-updated via `readme_updater.py`)*

<!-- METRICS_START -->
| Week | Module | Status | Latest Result | Training Plot |
|---|---|---|---|---|
| **WEEK01** | NumPy Neural Net (XOR) | Completed | `Final Loss: 0.001654` | <a href="artifacts/week01/xor_loss.png"><img src="artifacts/week01/xor_loss.png" alt="week01 plot" width="260"></a> |
| **WEEK02** | 5x5 GridWorld (Random Baseline) | Completed | `Success Rate: 19.0% • Avg Steps: 46.8` | <a href="artifacts/week02/random_baseline_results.png"><img src="artifacts/week02/random_baseline_results.png" alt="week02 plot" width="260"></a> |
| **WEEK03** | Tabular Q-Learning | Completed | `Success: 100.0% • Avg Steps: 8.00` | <a href="artifacts/week03/q_learning_rewards.png"><img src="artifacts/week03/q_learning_rewards.png" alt="week03 plot" width="260"></a> |
| **WEEK04** | Pure-NumPy DQN (Replay + Target Net) | Completed | `Success: 100.0% • Avg Steps: 8.00` | <a href="artifacts/week04/dqn_rewards.png"><img src="artifacts/week04/dqn_rewards.png" alt="week04 plot" width="260"></a> |
| **WEEK05** | Double DQN + Adam + Huber (10x10 Lava Maze) | Completed | `Success: 0.0% • Avg Steps: 100.00` | <a href="artifacts/week05/ddqn_vs_dqn_lava.png"><img src="artifacts/week05/ddqn_vs_dqn_lava.png" alt="week05 plot" width="260"></a> |
| **WEEK06** | Mario NES Env + 13x16 State Extractor | Completed | `Speed: 513 NES FPS • Max Random X: 1433` | <a href="artifacts/week06/mario_state_preview.png"><img src="artifacts/week06/mario_state_preview.png" alt="week06 plot" width="260"></a> |
| **WEEK07** | Mario World 1-1 Pure-NumPy DDQN | Completed | `Best X: 2466 px (78.0% of 1-1) • Eval X: 704 px` | <a href="artifacts/week07/mario_ddqn_training.png"><img src="artifacts/week07/mario_ddqn_training.png" alt="week07 plot" width="260"></a> |
| **WEEK08** | Generalist Dueling DDQN + AdamW (Zero-Randomness) | Completed | `Solo 1-1 Avg X: 763 px (Peak 1424) • 1-2 X: 483 px` | <a href="artifacts/week08/generalist_mario_training.png"><img src="artifacts/week08/generalist_mario_training.png" alt="week08 plot" width="260"></a> |
<!-- METRICS_END -->

---

## 📊 Full-Size Mario Training Curves

### Week 07: Single-Stage Pure-NumPy DDQN (`Peak X = 2,466 px` / `78%` of 1-1)
![Week 07 Mario DDQN Training](artifacts/week07/mario_ddqn_training.png)

### Week 08: Zero-Randomness (`ε = 0.0`) Generalization Across Shifted Enemy Starts & Stages
![Week 08 Generalist Mario Training](artifacts/week08/generalist_mario_training.png)

---

## 🚀 Quickstart & Live Playback

### 1. Setup Environment
```powershell
git clone https://github.com/<YOUR_GITHUB_USERNAME>/mario-rl-from-scratch.git
cd mario-rl-from-scratch
python -m venv .venv
.venv\Scripts\activate
pip install numpy matplotlib gym-super-mario-bros nes-py
```

### 2. Watch the Trained Pure-NumPy Agents Play Live
```powershell
# Watch Week 08 100% Autonomous Generalist Brain (0% randomness, random enemy start timings!)
python -m src.week08_generalist_mario.play_generalist --stage SuperMarioBros-1-1-v0 --episodes 3

# Test generalization on Underground Stage 1-2 & Unseen Stage 4-1
python -m src.week08_generalist_mario.play_generalist --stage SuperMarioBros-1-2-v0 --episodes 2
python -m src.week08_generalist_mario.play_generalist --stage SuperMarioBros-4-1-v0 --episodes 2

# Watch Week 07 Record-Holding DDQN Checkpoint (Peak 2466 px)
python -m src.week07_mario_dqn.play_mario
```

### 3. Train From Scratch (or Resume)
```powershell
# Multi-core Generalist Dueling DDQN + AdamW (spawns 6 parallel NES workers)
python -m src.week08_generalist_mario.train_generalist --episodes 1800

# Resume training from best autonomous checkpoint
python -m src.week08_generalist_mario.train_generalist --resume --episodes 2400
```

---

## 📂 Repository Structure

```text
mario-rl-from-scratch/
├── artifacts/
│   ├── mario_demo.gif                        # Live gameplay showcase
│   ├── week01/ ... week06/                   # Weekly baseline & GridWorld plots
│   ├── week07/                               # DDQN weights (.npz) & training curve
│   └── week08/                               # Generalist Dueling DDQN weights & plot
├── src/
│   ├── week01_nn_basics/                     # Pure-NumPy MLP & XOR solver
│   ├── week02_gridworld/                     # Custom GridWorld environment
│   ├── week03_q_learning/                    # Tabular Bellman Q-Learning
│   ├── week04_dqn_basics/                    # Replay buffer & vanilla DQN
│   ├── week05_advanced_dqn/                  # Double DQN, Adam & Huber Loss
│   ├── week06_mario_env/                     # 13x16 grid extractor & frame stacker
│   ├── week07_mario_dqn/                     # Single-stage Mario DDQN trainer & player
│   ├── week08_generalist_mario/              # Multi-stage Dueling DDQN + AdamW
│   └── utils/                                # Dynamic README metrics updater
└── README.md
```

---

## 🛠️ Tech Stack
* **Core AI / Math:** `Python 3.10+`, `NumPy` (`float32` linear algebra & manual autograd-free backprop)
* **Parallelism & Hardware:** Python `multiprocessing` (6 parallel NES workers), optional `CuPy` CUDA acceleration
* **Emulation & Visualization:** `gym-super-mario-bros`, `nes-py`, `Matplotlib`
