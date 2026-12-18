# Time-reversal asymmetry of prices and volatility

Analysis code for the paper "Time-reversal asymmetry of prices and volatility in financial markets".

A daily return accumulates between two closes, whereas a volatility index is read at the close.
Under time reversal the return changes sign and stays between the same two closes
(staggered reversal): `v[t+k] -> v[t+m-k]`, `r[t+k] -> -r[t+m+1-k]`.

## Files

| File | Content |
|---|---|
| `staggered.py` | staggered reversal, Gaussian entropy production, closed forms, leverage-only baseline, VAR models, odd cross-correlation, spectral density, reversible null, bootstrap |
| `ordinal.py` | ordinal-pattern irreversibility |
| `classifier.py` | classifier lower bound (held-out log ratio, Donsker-Varadhan bound) |
| `parity.py` | parity rule for odd and even volatility responses |
| `data.py` | ETF closes (Yahoo Finance) and volatility-index closes (Cboe) |
| `validate.py` | checks on systems with known answers |
| `run_analysis.py` | main analysis for one ETF/index pair |

## Run

```bash
pip install -r requirements.txt
python validate.py
python run_analysis.py                      # SPY/VIX
python run_analysis.py GLD GVZ 2009-09-14   # another pair
```

The paper uses data up to 2026-11-19 (`END` in `run_analysis.py`).
Downloaded prices may differ slightly from those used in the paper, because Yahoo Finance revises its dividend adjustments.
