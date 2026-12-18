# AA203 — Optimal and Learning-Based Control

Coursework and implementations from **Stanford AA203: Optimal and Learning-Based Control**, covering the path from classical adaptive and optimal control to modern reinforcement learning: model reference adaptive control (MRAC), dynamic programming, LQR, Q-learning, trajectory optimization (iLQR and sequential convex programming), Hamilton–Jacobi reachability, and actor–critic methods.

This repository collects my homework solutions — code, derivations, and result figures — as part of my Stanford Graduate Certificate in Robotics and Autonomous Systems (in progress, expected June 2027). It is the theoretical companion to my applied work on data-driven control and digital twins for industrial systems, such as [SteamGen-AI](https://github.com/ricardpaschoeto/Physics-Guided-Digital-Twin-and-MPC-Framework-for-Nuclear-Steam-Generators).

## What is inside

### HW00 — Parameter estimation warm-up
- Nonlinear least-squares fit of a cubic model to measured data (`scipy.optimize.curve_fit`), with fitted-vs-measured comparison plot.
- Files: `HW00/hw0_cubic_estimator.py`, `HW00/prob3data.csv`

### HW01 — Adaptive control, dynamic programming, and LQR
- **Model Reference Adaptive Control (MRAC):** simulation of adaptive gain laws (`kr`, `ky`) driving a plant to follow a reference model, for step and sinusoidal references; implemented in Python and MATLAB, with gain/output trajectories.
- **Dynamic programming on a grid world:** infinite-horizon value iteration and policy iteration, with convergence tests and value/policy maps.
- **LQR via Riccati recursion:** finite-horizon linear-quadratic regulation of a cart–pole system, with animation utilities.
- Folders: `HW01/Problem01` (MRAC), `HW01/Problem04` (DP), `HW01/Problem05` (LQR/cart–pole)

### HW02 — Reinforcement learning and trajectory optimization
- **Q-learning** in a custom environment: learned Q-values, policy behavior, and earned-profit curves.
- **iLQR (iterative Linear Quadratic Regulator)** for trajectory optimization.
- **Sequential Convex Programming (SCP):** successive linearization with JAX automatic differentiation and CVXPY convex subproblems, applied to a running/robot trajectory problem with control bounds and trust-region-style regularization.
- Files: `HW02/problem1_q_learning_starter.py`, `HW02/problem2_ilqr_starter_working.py`, `HW02/problem3_scp_starter_sol.py`

### HW03 — Reachability and safety
- **Hamilton–Jacobi reachability:** backward reachable sets and reach–avoid problems, including a 3D aircraft example with isosurface visualization (built on the open-source `hj_reachability` library, included under `HW03/hj_reachability-main`).
- Grid-based dynamic programming for reachability-style costs and trajectories.
- **Function approximation / stochastic experiments:** cost and norm curves under deterministic and stochastic settings, loss and reward plots.
- Folders: `HW03/problem_1`, `HW03/problem_2`, `HW03/problem_4`, `HW03/Problem_3`

### HW04 — Actor–critic reinforcement learning
- Actor–critic implementation and training run, with learning-curve plot.
- Files: `HW04/p1_starter.py`, `HW04/run_actor_critic.py`

Each homework folder also contains the assignment statement (`AA203_HW*.pdf`), my written solution (`Homework *.pdf`), and the figures referenced in the write-ups.

## Methods and tools

- **Control:** MRAC, LQR/Riccati recursion, MPC-adjacent trajectory optimization (iLQR, SCP)
- **Learning:** dynamic programming (value/policy iteration), Q-learning, actor–critic
- **Safety:** Hamilton–Jacobi reachability, reach–avoid sets
- **Stack:** Python (NumPy, SciPy, Matplotlib), JAX (autodiff/JIT), CVXPY, MATLAB for selected simulations

## How to run

Most scripts are self-contained and were developed against Python 3.8/3.9-era scientific stacks:

```bash
pip install numpy scipy matplotlib jax cvxpy tqdm
python HW00/hw0_cubic_estimator.py
python HW01/Problem01/simulation_MRAC.py
python HW01/Problem04/Test_Policy_Iteration.py
```

Notes:
- Several scripts open interactive Matplotlib windows/animations; run them locally with a display, or switch Matplotlib to a non-interactive backend (`Agg`) and save figures instead.
- Some folders contain starter code provided by the course staff, completed as part of the assignments; third-party code (e.g., `hj_reachability`) retains its original license.
- This is coursework: code prioritizes clarity of the method and reproducibility of the assignment results over production packaging.

## Why this matters beyond the course

AA203 is where the control theory behind my industrial work comes from: optimal control and trajectory optimization underpin the MPC layer of my steam-generator digital twin; reachability frames safety verification for autonomous and safety-critical systems; and the learning-based methods (DP, Q-learning, actor–critic) connect classical control with modern machine learning for systems operations — the core of my current focus on **Data Analytics for Systems Operations (DASO)** and industrial AI.

## Author

**Ricardo Paschoeto** — Electronic & Computer Engineer; machine learning and instrumentation & control for safety-critical industrial systems.
[LinkedIn](https://www.linkedin.com/in/ricardo-paschoeto-719a9824/) · [GitHub](https://github.com/ricardpaschoeto)
