# JSE Short-Term Trading Algorithm

A complete, production-ready algorithmic trading system for JSE-listed equities 
and ZAR forex pairs. Combines classical statistical models, machine learning, 
deep learning, reinforcement learning, and an ensemble with **margin-based position 
sizing** and **protective options hedging**.

---

## Architecture Overview

```
short_term_trading_algo/
├── config/
│   ├── config.yaml           # Global settings, symbols, risk limits, options config
│   └── models.yaml           # All model hyperparameters
├── data/
│   ├── raw/                  # Downloaded OHLCV CSVs
│   ├── interim/              # Cleaned, preprocessed data
│   ├── features/             # Computed feature matrices
│   ├── predictions/          # Model prediction outputs
│   └── meta/                 # Backtest results, training metadata
├── models/
│   ├── base_model.py         # Abstract BaseModel interface
│   ├── classical/
│   │   ├── arima_model.py    # ARIMA (statsmodels)
│   │   ├── garch_model.py    # GARCH/EGARCH/GJR-GARCH (arch)
│   │   ├── kalman_model.py   # Kalman filter pairs trading (filterpy)
│   │   └── cointegration.py  # Engle-Granger & Johansen tests
│   ├── ml/
│   │   └── ml_models.py      # RandomForest, XGBoost, LightGBM, SVM
│   ├── dl/
│   │   └── dl_models.py      # LSTM, 1D-CNN, Transformer (PyTorch)
│   ├── rl/
│   │   ├── trading_env.py    # OpenAI Gym trading environment
│   │   └── rl_agents.py      # PPO & DQN (stable-baselines3)
│   └── ensemble/
│       └── ensemble_model.py # Stacking, voting, adaptive ensemble
├── strategies/
│   └── strategies.py         # Mean-reversion, Trend, Vol-adjusted, RL, Composite
├── risk/
│   ├── risk_manager.py       # Position sizing, stop-loss, margin, drawdown
│   └── options_hedging.py    # Black-Scholes, protective puts, collars
├── scripts/
│   ├── fetch_data.py         # yfinance data download
│   ├── feature_pipeline.py   # Technical indicators + macro features
│   ├── train_models.py       # Full training orchestrator
│   └── backtest.py           # Walk-forward backtesting engine
├── execution/
│   └── event_engine.py       # Async event-driven live trading
├── tests/
│   └── test_models.py        # Pytest suite for all modules
├── main.py                   # CLI entry point
└── requirements.txt
```

---

## Key Features

### 1. Models
| Type | Implementation |
|------|----------------|
| ARIMA | statsmodels, auto-order selection via pmdarima |
| GARCH | arch: GARCH(1,1) / EGARCH / GJR-GARCH with t/skewt errors |
| Kalman Filter | filterpy: dynamic hedge ratio, online updating |
| Cointegration | Engle-Granger + Johansen for pairs selection |
| Random Forest | scikit-learn with feature importance |
| XGBoost / LightGBM | Gradient boosting with early stopping |
| SVM | RBF kernel, scaled pipeline |
| LSTM | Multi-layer PyTorch, early stopping, GPU support |
| CNN (1D) | Conv1D + dense layers, local pattern detection |
| Transformer | Multi-head self-attention, Huber loss, cosine LR |
| PPO/DQN Agent | stable-baselines3, Sharpe-based reward, VecNormalize |
| Stacking Ensemble | Ridge meta-learner on OOF base model predictions |

### 2. Position Sizing
- **Volatility targeting**: Scale position size by (target_vol / GARCH_vol)
- **Fractional Kelly**: Win-prob / payoff ratio with Kelly fraction = 0.25
- **Margin-aware**: Maximum leverage 3×, initial margin 33%, maintenance 25%
- **Concentration limits**: Max 20% per position, 40% per sector

### 3. Protective Options Hedging
- **Protective Put**: Buys 20-delta puts sized to hedge long equity exposure
- **Collar**: Buys put + sells call (finances hedge, caps upside)
- **Black-Scholes pricing** with GARCH-implied vol
- **Automatic rolling**: Options rolled 5 days before expiry
- **Budget cap**: Max 2% of portfolio NAV on premiums
- **Greeks tracking**: Delta, Gamma, Vega for portfolio net delta monitoring

### 4. Risk Management
- Per-position stop-loss (5%) and take-profit (8%)
- Portfolio drawdown circuit breaker (10%)
- Daily loss limit (3%)
- Margin call detection and forced liquidation
- Real-time VaR (95%) / CVaR (99%) / Sharpe / Sortino monitoring

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download market data
python scripts/fetch_data.py

# Train all models (takes 30-60 minutes)
python main.py --mode train

# Run backtest with protective puts + margin
python main.py --mode backtest

# Paper trading
python main.py --mode live --paper

# Run tests
pytest tests/ -v
```

---

## Configuration Highlights (`config/config.yaml`)

```yaml
margin:
  max_leverage: 3.0
  initial_margin_pct: 0.33

options:
  enabled: true
  hedge_type: protective_put   # or 'collar'
  delta_target: -0.20          # 20-delta put
  max_premium_pct: 0.02        # Max 2% on premiums

risk:
  stop_loss_pct: 0.05
  max_portfolio_drawdown: 0.10
  max_daily_loss: 0.03
```

---

## Data Sources
- **JSE Equities**: NPN, BHP, AGL, SOL, MTN, FSR, SBK, SHP, CPI, ABG via Yahoo Finance
- **ZAR Forex**: USD/ZAR, EUR/ZAR, GBP/ZAR via Yahoo Finance
- **Commodities**: Gold, Platinum, Silver, Brent (GC=F, PL=F, SI=F, BZ=F)
- **Indices**: JSE ALSI (^J200.JO), S&P 500, VIX

---

## References

1. ARIMA for short-term forecasting: Analytics Vidhya (2025)
2. GARCH volatility modelling: Investopedia
3. Deep learning for equity trends: arXiv:2508.14656
4. RL for quantitative trading: arXiv:2411.07585
5. LLM-guided RL trading: arXiv:2508.02366
6. JSE GBM vs PCR: MDPI study on ALSI forecasting
"# tradingalgo" 
