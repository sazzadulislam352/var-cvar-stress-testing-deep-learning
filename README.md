# VaR and CVaR-Based Stress Testing Using Deep Learning for Liquidity Risk Forecasting

**Paper:** Islam, S., & Sultana, R. (2024). "VaR and CVaR-based stress testing using deep learning for liquidity risk forecasting and banking stability assessment." *Review of Applied Science and Technology*, 3(03), 1–30.

**DOI:** [10.63125/291phs66](https://doi.org/10.63125/291phs66)

## About

This repository implements the core method of the paper: an LSTM deep-learning
forecaster predicts a bank liquidity series, forecast performance is compared
against a linear benchmark (RMSE), and the resulting loss distribution is
evaluated with Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR /
expected shortfall) under baseline and stressed scenarios. The paper's central
finding — that CVaR-based stress testing reveals tail risk that conventional
VaR measures miss — is reproduced as a working pipeline.

> **Honesty note:** This is a clean implementation of the method described in
> the published paper, written for reproducibility and teaching. It is **not**
> the original research code, and it runs on clearly labelled **synthetic demo
> data** generated in the script, so its numbers demonstrate the pipeline and
> will not match the paper's reported figures. Because TensorFlow is not
> required, the LSTM is a compact single-layer implementation in pure NumPy
> (forward pass + truncated back-propagation through time).

## Contents

- `lstm_var_cvar.py` — data simulation, NumPy LSTM forecaster, linear
  benchmark, VaR/CVaR computation, stress-scenario table.

## Run

```bash
pip install -r requirements.txt
python lstm_var_cvar.py
```

## Citation

If you use this code, please cite:

> Islam, S., & Sultana, R. (2024). VaR and CVaR-based stress testing using deep learning for liquidity risk forecasting and banking stability assessment. *Review of Applied Science and Technology*, 3(03), 1–30. https://doi.org/10.63125/291phs66

## License

MIT — see `LICENSE`.
