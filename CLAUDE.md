# CLAUDE.md — Neural Kalman Filtering

This file provides context for AI assistants working with this repository.

## Project Overview

This is a **research repository** containing code for the simulations in the Neural Kalman Filtering paper by Beren Millidge. It demonstrates and compares:

1. **Standard Kalman Filter**: Classical optimal state estimation for linear systems
2. **Gradient-Based State Estimation (NKF)**: Neural-inspired approach using gradient descent on the state
3. **Parameter Learning**: Extension to learn unknown system matrices (A, B, C) from data

The codebase is intentionally minimal and experimental, designed to reproduce paper figures rather than serve as a production library.

---

## Repository Structure

```
NeuralKalmanFiltering/
├── NKF.ipynb                        # Basic tracking behaviour demo
├── NKF_learn_A_matrix.ipynb         # Learning the state transition matrix A
├── NKF_learn_A_B.ipynb              # Learning both A and input matrix B
├── NKF_learn_C.ipynb                # Learning the observation matrix C
├── NKF_learning_rate_comparison.py  # Script comparing learning rates/iterations
└── README.md                        # Minimal project description
```

There is no package structure, no `src/` directory, and no formal module system. All code is flat at the repository root.

---

## Mathematical Background

### State-Space Model

The system follows a linear state-space model:

```
State dynamics:  x_{t+1} = A * x_t + B * u_t
Observations:    y_t = C * x_t + noise
```

**Default matrices:**
- `A` (3x3): Kinematic state transition with `dt = 0.001`
  ```
  A = [[1,  dt,  0.5*dt²],
       [0,   1,  dt     ],
       [0,   0,  1      ]]
  ```
- `B` (3x1): Input coupling matrix `[0, 0, 1]ᵀ`
- `C` (3x3): Observation/measurement matrix
- `x` (3x1): State vector `[position, velocity, acceleration]ᵀ`
- `u(t) = exp(-0.01 * t)`: Decaying exponential control input

**Noise covariances:**
- `Q = I₃` (process noise)
- `R = I₃` (measurement noise)

### Kalman Filter Update (per timestep)

```
Prediction:
  xhat_proj = A * xhat + B * u
  phat_proj = A * phat * Aᵀ + Q

Update:
  K = phat_proj * Cᵀ * (C * phat_proj * Cᵀ + R)⁻¹
  xhat = xhat_proj + K * (y - C * xhat_proj)
  phat = phat_proj - K * C * phat_proj
```

### Gradient-Based State Estimation (NKF)

At each timestep, `num_iters` gradient steps are taken:

```
ex = xhat_grad - (A * xhat_grad + B * u)   # Prediction error
ey = y - C * xhat_grad                       # Observation error
dldmu = phat_grad * ex - Cᵀ * R * ey        # Loss gradient
xhat_grad -= lr * dldmu                       # State update
```

Key hyperparameters:
- `lr`: Learning rate (explored range: `[0.01, 0.05, 0.07, 0.2, 0.25]`)
- `num_iters`: Gradient steps per timestep (explored: `1, 3, 5`)

---

## Key Variables and Naming Conventions

| Variable | Meaning |
|---|---|
| `x` | True system state (3x1) |
| `xhat` | Kalman filter state estimate |
| `xhat_grad` | Gradient-based state estimate |
| `phat` | Kalman covariance matrix |
| `Ahat`, `Bhat`, `Chat` | Learned parameter estimates |
| `A`, `B`, `C` | True system matrices |
| `u` | Control input (scalar) |
| `y` | Noisy observation vector |
| `ex`, `ey` | Prediction error, observation error |
| `lr` | Learning rate |
| `dt` | Timestep (0.001) |
| `xs`, `xhats`, etc. | Lists accumulating trajectory history |

---

## Code Patterns

### Typical Notebook Structure

1. **Setup**: Imports + matplotlib styling
2. **System definition**: Construct A, B, C matrices
3. **Initialization**: Zero-initialize state, covariance, parameter estimates
4. **Main loop** (1000–1500 timesteps):
   - Generate `u(t) = exp(-0.01 * t)`
   - Simulate true state: `x = A @ x + B * u + noise`
   - Generate observation: `y = C @ x + noise`
   - Kalman filter predict + update
   - Gradient descent state update
   - Append to history lists
5. **Visualization**: Convert lists to numpy arrays, plot comparisons

### Array Operations

- Uses `np.dot()` for matrix multiplication (pre-`@` operator style)
- Mix of 1D and 2D arrays — occasional `.reshape(3,1)` needed
- History stored in plain Python lists, converted at end: `xs = np.array(xs)`

### Plotting Style

- `brewer2mpl.get_map('Set2', 'qualitative', 7).mpl_colors` for colors
- `seaborn.despine()` to remove top/right spines
- Output figures saved as `.eps` for publication use
- Consistent `rcParams` configuration across all notebooks

---

## Python Script: `NKF_learning_rate_comparison.py`

**Key functions:**

```python
run_NKF(num_iters, lr)
    # Runs full 1000-step simulation
    # Returns: (kf_errors, grad_errors, xs, xhats, xhats_grad)

plot_graph2()
    # Plots effect of gradient step count (1, 3, 5 steps)

plot_lr_comparison()
    # Plots effect of learning rate (0.01, 0.05, 0.07, 0.2)

lr_comparison()
    # Orchestrates the full set of learning rate experiments
```

Run with: `python NKF_learning_rate_comparison.py`

---

## Dependencies

No `requirements.txt` exists. Install manually or use Google Colab:

```bash
pip install numpy scipy matplotlib seaborn brewer2mpl
```

| Library | Usage |
|---|---|
| `numpy` | Array ops, linear algebra |
| `scipy.linalg` | Matrix inversion, `LA` module |
| `matplotlib` | Plotting |
| `seaborn` | Plot styling (`despine`) |
| `brewer2mpl` | Color palettes |

**No deep learning frameworks** (PyTorch/TensorFlow) are used. Despite "Neural" in the name, all computation is pure NumPy.

---

## Reproducing Experiments

The notebooks are designed for **Google Colab**. To run locally:

1. Install dependencies (see above)
2. Open notebooks in Jupyter: `jupyter notebook`
3. Remove any `from google.colab import files` lines and `files.download()` calls
4. Run all cells top-to-bottom

For the Python script: `python NKF_learning_rate_comparison.py`

**Simulation is deterministic** — no fixed random seed is set, so results will vary slightly between runs due to random noise.

---

## Testing and Validation

There are **no unit tests**. Validation is entirely visual:
- Plot true trajectory vs. Kalman filter estimate vs. gradient estimate
- Compare loss curves across hyperparameter settings
- Key window for visual comparison: timesteps 599–699 (zoomed plots)

When modifying code, verify correctness by checking that:
- Kalman filter tracks true state closely
- Gradient estimate converges toward Kalman filter performance with appropriate hyperparameters
- Losses decrease over iterations for parameter learning experiments

---

## Development Guidelines for AI Assistants

- **Do not add abstractions or packaging** unless explicitly requested. This is research code; keep it flat and simple.
- **Preserve existing variable naming** (`xhat`, `phat`, `Ahat`, etc.) — these match the paper's notation.
- **Do not add requirements.txt or setup.py** unless asked; the project uses inline pip installs in Colab.
- **Do not introduce deep learning frameworks** (PyTorch, TensorFlow, JAX) unless the task explicitly requires them.
- **EPS plot output is intentional** — figures are for publication.
- **Avoid adding random seeds** unless asked; the noise is intentionally random.
- **Keep the flat directory structure** unless explicitly restructuring is requested.
- When editing notebooks, preserve the Colab kernel metadata (`"colab": {...}` in notebook metadata).

---

## Research Context

This repository accompanies a research paper comparing classical Kalman filtering with gradient-descent-based state estimation. The key claim is that gradient descent on the state (the NKF approach) can approximate optimal Kalman filtering, forming a connection between neural predictive coding models and classical signal processing.

**Key empirical findings from the code:**
- Learning rates around `0.05–0.07` work best for this system
- Fewer gradient steps per timestep (1–2) can outperform more steps (5) at suitable learning rates
- The gradient method successfully learns A, B, and C matrices from trajectory data
