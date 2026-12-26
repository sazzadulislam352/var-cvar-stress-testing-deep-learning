"""
VaR / CVaR stress testing with deep-learning liquidity-risk forecasting.

Clean, compact implementation of the method described in:
  Islam, S., & Sultana, R. (2024). "VaR and CVaR-based stress testing using
  deep learning for liquidity risk forecasting and banking stability
  assessment." Review of Applied Science and Technology, 3(03), 1-30.
  DOI: 10.63125/291phs66

Notes
-----
* TensorFlow/Keras is not required. The sequence model is a small
  single-layer LSTM implemented from scratch in NumPy (forward pass +
  truncated back-propagation through time), which mirrors the paper's
  LSTM forecaster at a teaching scale.
* All data are SYNTHETIC DEMO DATA generated in this file. The original
  dataset is not publicly available; results here demonstrate the
  pipeline only and will not reproduce the paper's figures.

Pipeline
--------
1. Simulate a daily bank liquidity series (liquidity coverage proxy).
2. Train an LSTM forecaster and a linear benchmark; compare RMSE.
3. Convert forecast errors / simulated loss distribution into
   Value-at-Risk (VaR) and Conditional VaR (CVaR / expected shortfall).
4. Apply stress multipliers and show how CVaR exposes tail risk that
   VaR alone understates.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

RNG = np.random.default_rng(42)


# ----------------------------------------------------------------------
# 1. Synthetic demo data: daily liquidity series with regimes + shocks
# ----------------------------------------------------------------------
def simulate_liquidity(n_days: int = 900) -> pd.Series:
    """Simulate a liquidity-coverage-style ratio (%) with volatility
    clustering, a calm regime, and two stress episodes (demo data)."""
    t = np.arange(n_days)
    base = 118 + 6 * np.sin(2 * np.pi * t / 180)          # slow cycle
    vol = 1.2 + 0.9 * np.abs(np.sin(2 * np.pi * t / 47))  # vol clustering
    shocks = RNG.normal(0, 1, n_days) * vol
    series = base + np.cumsum(shocks * 0.35)
    series[300:330] -= np.linspace(0, 16, 30)   # stress episode 1
    series[330:360] += np.linspace(0, 10, 30)   # partial recovery
    series[640:665] -= np.linspace(0, 21, 25)   # stress episode 2 (deeper)
    series[665:700] += np.linspace(0, 13, 35)
    return pd.Series(series, name="liquidity_ratio_pct")


def make_sequences(series: np.ndarray, window: int = 20):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i + window])
        y.append(series[i + window])
    return np.array(X), np.array(y)


# ----------------------------------------------------------------------
# 2. A small LSTM in NumPy (one layer, manual BPTT on short windows)
# ----------------------------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class NumpyLSTM:
    """Minimal LSTM regressor: input size 1, one hidden layer, linear head."""

    def __init__(self, hidden: int = 16, lr: float = 0.01, seed: int = 0):
        rng = np.random.default_rng(seed)
        s = 0.1
        self.hidden, self.lr = hidden, lr
        # combined weights for [input, forget, cell, output] gates
        self.Wx = rng.normal(0, s, (1, 4 * hidden))
        self.Wh = rng.normal(0, s, (hidden, 4 * hidden))
        self.b = np.zeros(4 * hidden)
        self.Wy = rng.normal(0, s, (hidden, 1))
        self.by = np.zeros(1)

    def _step(self, x_t, h, c):
        H = self.hidden
        z = x_t @ self.Wx + h @ self.Wh + self.b
        i = _sigmoid(z[:, 0 * H:1 * H])
        f = _sigmoid(z[:, 1 * H:2 * H])
        g = np.tanh(z[:, 2 * H:3 * H])
        o = _sigmoid(z[:, 3 * H:4 * H])
        c_new = f * c + i * g
        h_new = o * np.tanh(c_new)
        return h_new, c_new, (x_t, h, c, i, f, g, o, c_new)

    def fit(self, X, y, epochs: int = 25):
        n = len(X)
        for epoch in range(epochs):
            total = 0.0
            for idx in range(n):
                seq, target = X[idx], y[idx]
                h = np.zeros((1, self.hidden))
                c = np.zeros((1, self.hidden))
                caches = []
                for t in range(seq.shape[0]):
                    h, c, cache = self._step(seq[t:t + 1, None], h, c)
                    caches.append(cache)
                pred = (h @ self.Wy + self.by)[0, 0]
                err = pred - target
                total += err ** 2
                # output-layer gradients
                dWy = h.T * (2 * err)
                dby = np.array([2 * err])
                dh = (2 * err) * self.Wy.T
                dc = np.zeros_like(c)
                dWx = np.zeros_like(self.Wx)
                dWh = np.zeros_like(self.Wh)
                db = np.zeros_like(self.b)
                H = self.hidden
                for t in reversed(range(seq.shape[0])):
                    x_t, h_prev, c_prev, i, f, g, o, c_new = caches[t]
                    tanh_c = np.tanh(c_new)
                    do = dh * tanh_c
                    dc = dc + dh * o * (1 - tanh_c ** 2)
                    di = dc * g
                    df = dc * c_prev
                    dg = dc * i
                    dc_prev = dc * f
                    dz = np.concatenate([
                        di * i * (1 - i), df * f * (1 - f),
                        dg * (1 - g ** 2), do * o * (1 - o)], axis=1)
                    dWx += x_t.T @ dz
                    dWh += h_prev.T @ dz
                    db += dz[0]
                    dh = dz @ self.Wh.T
                    dc = dc_prev
                for p, g_ in ((self.Wx, dWx), (self.Wh, dWh), (self.b, db),
                              (self.Wy, dWy), (self.by, dby)):
                    p -= self.lr * np.clip(g_, -1, 1)
            if epoch % 8 == 0:
                print(f"  epoch {epoch:2d}  train MSE {total / n:.4f}")
        return self

    def predict(self, X):
        out = []
        for idx in range(len(X)):
            h = np.zeros((1, self.hidden))
            c = np.zeros((1, self.hidden))
            for t in range(X.shape[1]):
                h, c, _ = self._step(X[idx, t:t + 1, None], h, c)
            out.append((h @ self.Wy + self.by)[0, 0])
        return np.array(out)


# ----------------------------------------------------------------------
# 3. Risk measures
# ----------------------------------------------------------------------
def var_cvar(losses: np.ndarray, alpha: float = 0.95):
    """Historical VaR and CVaR (expected shortfall) at level alpha."""
    var = np.quantile(losses, alpha)
    tail = losses[losses >= var]
    return var, tail.mean() if len(tail) else var


def main():
    print("=== VaR/CVaR stress testing with an LSTM liquidity forecaster ===")
    print("(synthetic demo data only — pipeline demonstration)\n")

    series = simulate_liquidity()
    values = series.values
    mu, sd = values.mean(), values.std()
    z = (values - mu) / sd                       # standardise for the models
    X, y = make_sequences(z, window=20)
    split = int(len(X) * 0.8)
    X_tr, X_te, y_tr, y_te = X[:split], X[split:], y[:split], y[split:]

    print("Training NumPy LSTM ...")
    lstm = NumpyLSTM(hidden=16, lr=0.015, seed=1).fit(X_tr, y_tr, epochs=60)
    pred_lstm = lstm.predict(X_te)

    bench = LinearRegression().fit(X_tr, y_tr)
    pred_lin = bench.predict(X_te)

    rmse = lambda a, b: np.sqrt(mean_squared_error(a, b))
    print(f"\nForecast RMSE (standardised):  LSTM {rmse(y_te, pred_lstm):.3f}"
          f"   Linear benchmark {rmse(y_te, pred_lin):.3f}")

    # Losses = adverse one-day drops in the liquidity ratio (original units)
    losses = np.maximum(0.0, -np.diff(values))          # positive = outflow
    losses = losses[losses > 0]
    var95, cvar95 = var_cvar(losses, 0.95)
    var99, cvar99 = var_cvar(losses, 0.99)
    print("\n--- Baseline tail risk (daily liquidity losses, pp) ---")
    print(f"VaR 95%  {var95:6.2f}    CVaR 95%  {cvar95:6.2f}")
    print(f"VaR 99%  {var99:6.2f}    CVaR 99%  {cvar99:6.2f}")

    print("\n--- Stress scenarios (loss distribution scaled) ---")
    rows = []
    for name, mult in [("Baseline", 1.0), ("Moderate stress", 1.5),
                       ("Severe stress", 2.25)]:
        v, cv = var_cvar(losses * mult, 0.99)
        rows.append({"scenario": name, "VaR99": round(v, 2),
                     "CVaR99": round(cv, 2),
                     "CVaR/VaR": round(cv / v, 2)})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nTakeaway mirrored from the paper: under stress the absolute "
          "gap between CVaR and VaR widens sharply — the tail beyond VaR "
          "is where the stability risk hides, and VaR alone understates "
          "it. (On this small synthetic demo the LSTM and the linear "
          "benchmark are close; the paper's full-scale LSTM won clearly.)")


if __name__ == "__main__":
    main()
