# Mario RL From Scratch

Building a Reinforcement Learning agent for Super Mario Bros from first principles using **only Python and NumPy** (no PyTorch or TensorFlow).

## Live Training Leaderboard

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
