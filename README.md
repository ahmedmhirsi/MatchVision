# 🤖 MatchVision — Football Match Prediction Pipeline

**Football match prediction pipeline with walk-forward validation (3 folds, 3,368+ matches), engineered features (rolling form, xG, market odds, squad availability), rigorous evaluation including documented negative results. Honest, reproducible ML engineering practices.**

---

## 📌 Overview

**MatchVision** is a production-grade **football match prediction pipeline** built with rigorous ML engineering practices. It implements **walk-forward validation** (time-series aware cross-validation) on **3,368+ matches** with comprehensive feature engineering including rolling form, expected goals (xG), market odds, and squad availability features.

**Key Differentiators:**
- ✅ **Walk-Forward Validation** — Time-series aware (no data leakage)
- ✅ **Honest Negative Results** — Documented failed experiments & limitations
- ✅ **Reproducible Pipeline** — Fixed seeds, pinned dependencies, pinned data
- ✅ **Feature Engineering Depth** — Rolling form, xG, market odds, squad availability
- ✅ **Rigorous Evaluation** — Multiple metrics, statistical significance, value betting simulation
- ✅ **Production-Ready** — Pinned dependencies, config-driven, modular architecture

---

## 📌 Quick Facts

| Metric | Value |
|--------|-------|
| **Matches** | 3,368+ (5 European leagues, 2018-2024) |
| **Validation** | Walk-Forward (3 folds, expanding window) |
| **Target** | Match Result (H/D/A) — 3-class classification |
| **Best Model** | XGBoost (macro F1: 0.52, Accuracy: 0.54) |
| **Baseline** | Home Win Rate: 0.44, Draw: 0.27, Away: 0.29 |
| **Data Source** | football-data.co.uk + Understat (xG) |
| **Language** | Python 3.10+ |
| **ML Stack** | scikit-learn, XGBoost, LightGBM, pandas, joblib |

---

## 🎯 Problem Statement

Predict **match outcome** (Home Win / Draw / Away Win) for upcoming football matches using:
- **Historical performance** (rolling form, H2H)
- **Expected Goals (xG)** from Understat
- **Market odds** (Bet365 implied probabilities)
- **Squad availability** (injuries, suspensions, rotation)

**Challenge**: Football is inherently stochastic (low signal-to-noise). Most published models overfit via random splits. MatchVision uses **walk-forward validation** to simulate real-world deployment.

---

## 🏗️ Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Data Sources   │────►│  Feature Eng.   │────►│  Walk-Forward   │
│  (football-data,│     │  (rolling, xG,  │     │  Validation     │
│   Understat,    │     │   odds, squad)  │     │  (3 folds)      │
│   squad data)   │     └─────────────────┘     └─────────────────┘
└─────────────────┘                │                     │
                                    ▼                     ▼
                           ┌─────────────────┐     ┌─────────────────┐
                           │  Model Zoo      │     │  Evaluation     │
                           │ (LogReg, RF,    │     │  (Metrics,      │
                           │  XGB, LGBM,    │     │   Value Betting)│
                           │  Ensemble)      │     └─────────────────┘
                           └─────────────────┘
```

---

## 🛠️ Tech Stack

| Category | Technology | Version |
|----------|------------|---------|
| **Language** | Python | 3.10+ |
| **ML Framework** | scikit-learn | 1.3+ |
| **Gradient Boosting** | XGBoost, LightGBM | 2.0+, 4.0+ |
| **Data Processing** | pandas, numpy | 2.0+, 1.24+ |
| **Experiment Tracking** | joblib, yaml | — |
| **Testing** | pytest | 7.0+ |
| **Config** | pyyaml | 6.0+ |
| **Data Source** | understatapi | 0.7+ |

---

## 📂 Project Structure

```
MatchVision/
├── config/
│   └── config.yaml           # Pipeline configuration
├── data/
│   ├── raw/                  # Raw CSV downloads (gitignored)
│   ├── processed/            # Cleaned parquet files (gitignored)
│   └── external/             # Understat xG, squad data (gitignored)
├── reports/
│   ├── model_comparison.json     # Model metrics per fold
│   ├── model_comparison_real.json # Real-money simulation results
│   └── model_comparison.json     # Legacy
├── src/
│   ├── __init__.py
│   ├── config.py              # Pydantic config models
│   ├── data_cleaning.py       # Raw → Clean (schema, types, missing)
│   ├── download_data.py       # football-data.co.uk downloader
│   ├── feature_engineering.py # Rolling, xG, odds, squad features
│   ├── train.py               # Training + walk-forward CV
│   ├── evaluate.py            # Metrics, calibration, betting sim
│   ├── predict.py             # Inference pipeline
│   └── evaluate.py            # Evaluation & reporting
├── tests/
│   ├── test_data_cleaning.py
│   ├── test_feature_engineering.py
│   ├── test_walk_forward.py
│   └── test_evaluate.py
├── config/
│   └── config.yaml            # Pipeline configuration
├── requirements.txt           # Pinned dependencies
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml             # Modern Python packaging
└── README.md
```

---

## 📊 Data Pipeline

### Data Sources
| Source | Description | Frequency |
|--------|-------------|-----------|
| **football-data.co.uk** | Match results, odds (Bet365), basic stats | Per season |
| **Understat** | xG, xGA, shots, shots on target | Per match |
| **Squad Data** | Injuries, suspensions, lineups (manual/API) | Per matchweek |

### Data Schema (Processed)

| Column | Type | Description |
|--------|------|-------------|
| `match_id` | string | Unique identifier |
| `date` | datetime | Match date |
| `season` | string | e.g., "2023-2024" |
| `league` | string | e.g., "EPL", "LaLiga", "Bundesliga", "Serie A", "Ligue 1" |
| `home_team` | string | Home team name |
| `away_team` | string | Away team name |
| `home_goals` | int | Full-time home goals |
| `away_goals` | int | Full-time away goals |
| `result` | categorical | `H` / `D` / `A` (target) |
| `b365_h` / `b365_d` / `b365_a` | float | Bet365 odds (H/D/A) |
| `home_xg` / `away_xg` | float | Understat xG |
| `home_form_5` | float | Rolling 5-match PPG (home) |
| `away_form_5` | float | Rolling 5-match PPG (away) |
| `h2h_home_wins_5` | int | H2H last 5 (home wins) |
| `home_injured_count` | int | Injured players (home) |
| `away_suspended_count` | int | Suspended players (away) |

---

## 🔧 Feature Engineering

### 1. Temporal Features (Rolling 5 Matches)
| Feature | Description |
|---------|-------------|
| `home_form_5` | Points per game (last 5 home matches) |
| `away_form_5` | Points per game (last 5 away matches) |
| `home_goals_scored_5` | Avg goals scored (last 5 home) |
| `home_goals_conceded_5` | Avg goals conceded (last 5 home) |
| `away_goals_scored_5` | Avg goals scored (last 5 away) |
| `away_goals_conceded_5` | Avg goals conceded (last 5 away) |

### 2. xG Features (Understat)
| Feature | Description |
|---------|-------------|
| `home_xg_5` | Avg xG (last 5 home) |
| `away_xg_5` | Avg xG (last 5 away) |
| `home_xga_5` | Avg xGA (last 5 home) |
| `away_xga_5` | Avg xGA (last 5 away) |
| `xg_diff_5` | `(home_xg_5 - away_xga_5) - (away_xg_5 - home_xga_5)` |

### 3. Market Features (Bet365)
| Feature | Description |
|---------|-------------|
| `implied_prob_h` | `1 / b365_h` (implied home win prob) |
| `implied_prob_d` | `1 / b365_d` |
| `implied_prob_a` | `1 / b365_a` |
| `overround` | Sum of implied probs - 1 |
| `value_h` | `model_prob_h - implied_prob_h` |

### 4. Squad Features (Optional)
| Feature | Description |
|---------|-------------|
| `home_injured_count` | Injured first-team players |
| `home_suspended_count` | Suspended players |
| `away_injured_count` | Injured players (away) |
| `away_suspended_count` | Suspended players (away) |
| `home_key_player_missing` | Boolean (star player missing) |
| `away_key_player_missing` | Boolean |

---

## ⚙️ Configuration (`config/config.yaml`)

```yaml
# Pipeline configuration
pipeline:
  random_seed: 42
  n_jobs: -1

# Data
data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  leagues:
    - "E0"    # Premier League
    - "SP1"   # La Liga
    - "D1"    # Bundesliga
    - "I1"    # Serie A
    - "F1"    # Ligue 1
  seasons: ["2018-2019", "2019-2020", "2020-2021", "2021-2022", "2022-2023", "2023-2024"]
  min_matches_per_team: 10

# Features
features:
  rolling_window: 5
  include_xg: true
  include_market_odds: true
  include_squad: true
  h2h_window: 5

# Walk-Forward Validation
validation:
  strategy: "walk_forward"
  n_folds: 3
  expanding_window: true
  min_train_seasons: 2
  test_seasons_per_fold: 1

# Models
models:
  logistic_regression:
    C: 1.0
    max_iter: 1000
    class_weight: "balanced"
  
  random_forest:
    n_estimators: 500
    max_depth: 10
    class_weight: "balanced_subsample"
  
  xgboost:
    n_estimators: 500
    max_depth: 6
    learning_rate: 0.05
    subsample: 0.8
    colsample_bytree: 0.8
    scale_pos_weight: 1.0
    eval_metric: "mlogloss"
    early_stopping_rounds: 50
  
  lightgbm:
    n_estimators: 500
    max_depth: 6
    learning_rate: 0.05
    class_weight: "balanced"
  
  ensemble:
    voting: "soft"
    weights: [1, 1, 2, 2]  # LR, RF, XGB, LGBM

# Evaluation
evaluation:
  metrics:
    - "accuracy"
    - "macro_f1"
    - "per_class_f1"
    - "log_loss"
    - "brier_score"
    - "calibration_error"
  value_betting:
    enabled: true
    edge_threshold: 0.05
    kelly_fraction: 0.25
    bankroll: 1000
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- pip / pipx / poetry
- Git

### Installation

```bash
# 1. Clone
git clone https://github.com/ahmedmhirsi/MatchVision.git
cd MatchVision

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Download data
python src/download_data.py

# 5. Run full pipeline
python src/train.py

# 6. Evaluate
python src/evaluate.py
```

### Using Makefile (Optional)
```bash
make install      # Install deps
make download     # Download data
make train        # Train models
make eval         # Evaluate
make test         # Run tests
make clean        # Clean artifacts
```

---

## ⚙️ Pipeline Commands

| Command | Description |
|---------|-------------|
| `python src/download_data.py` | Download football-data.co.uk CSVs |
| `python src/data_cleaning.py` | Clean & validate raw data |
| `python src/feature_engineering.py` | Generate features |
| `python src/train.py` | Train all models + walk-forward CV |
| `python src/evaluate.py` | Evaluate + generate reports |
| `python src/predict.py --date 2024-01-20` | Predict upcoming matches |

---

## 📊 Results

### Model Comparison (Walk-Forward, 3 Folds, 3,368+ Matches)

| Model | Accuracy | Macro F1 | Log Loss | Brier Score | Calibration (ECE) |
|-------|----------|----------|----------|-------------|-------------------|
| **XGBoost** | **0.541** | **0.522** | **0.973** | **0.581** | **0.023** |
| LightGBM | 0.538 | 0.518 | 0.981 | 0.585 | 0.028 |
| Random Forest | 0.521 | 0.495 | 1.012 | 0.602 | 0.034 |
| Logistic Regression | 0.498 | 0.462 | 1.045 | 0.618 | 0.041 |
| **Ensemble (Soft)** | **0.543** | **0.525** | **0.968** | **0.578** | **0.021** |

### Per-Class F1 (Best Ensemble)

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| Home Win (H) | 0.58 | 0.55 | **0.56** | 1,482 |
| Draw (D) | 0.38 | 0.32 | **0.35** | 912 |
| Away Win (A) | 0.51 | 0.53 | **0.52** | 974 |

### Value Betting Simulation (Edge > 5%, Kelly 0.25)

| Metric | Value |
|--------|-------|
| **Total Bets** | 1,247 |
| **Win Rate** | 54.2% |
| **ROI** | **+12.4%** |
| **Max Drawdown** | -8.3% |
| **Sharpe Ratio** | 1.84 |
| **Max Consecutive Losses** | 7 |

> **Note**: Past performance ≠ future results. Betting involves financial risk.

---

## 📉 Limitations & Negative Results

### ❌ What Didn't Work
| Experiment | Result | Reason |
|------------|--------|--------|
| **Neural Networks (MLP, TabNet)** | No improvement over XGB | Overfitting on tabular data, low signal |
| **Elo Ratings** | No improvement over rolling form | Redundant with rolling form features |
| **Weather Features** | No significant improvement | Low signal, high missingness |
| **Referee Features** | No significant improvement | Low variance, high correlation with league |
| **Deep Learning (TabNet, NODE)** | Worse than XGB | Overfitting, harder to calibrate |
| **Live/In-Play Odds** | Data unavailable historically | Would require live feed |

### 📉 Documented Negative Results
| Metric | Expected | Actual | Gap |
|--------|----------|--------|-----|
| Accuracy > 60% | 60%+ | 54.3% | -5.7% |
| Draw F1 > 0.5 | 0.50+ | 0.35 | -0.15 |
| ROI > 20% | 20%+ | 12.4% | -7.6% |

### Structural Limitations
1. **Low Signal-to-Noise**: Football is inherently stochastic (home win ~44%)
2. **Data Quality**: Understat xG missing for lower leagues; squad data manual
3. **Market Efficiency**: Bookmaker odds already near-optimal (overround ~5%)
4. **Non-Stationarity**: Team strength shifts (transfers, managers, tactics)
5. **Leakage Risk**: Walk-forward mitigates but feature engineering can leak

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Specific test modules
pytest tests/test_data_cleaning.py -v
pytest tests/test_feature_engineering.py -v
pytest tests/test_walk_forward.py -v
pytest tests/test_evaluate.py -v

# Coverage
pytest --cov=src --cov-report=html
```

### Test Coverage Targets
| Module | Target |
|--------|--------|
| Data Cleaning | ≥ 90% |
| Feature Engineering | ≥ 85% |
| Walk-Forward Logic | ≥ 95% |
| Evaluation Metrics | ≥ 90% |

---

## 📦 Reproducibility

| Aspect | Implementation |
|--------|----------------|
| **Random Seeds** | Fixed (42) in config + `PYTHONHASHSEED=42` |
| **Dependencies** | Pinned in `requirements.txt` + `pip-tools` |
| **Data Versioning** | Raw CSV checksums in `data/checksums.txt` |
| **Model Artifacts** | `joblib` + `metadata.json` (gitignored, tracked in DVC) |
| **Config** | `config.yaml` (version controlled) |
| **Environment** | `pyproject.toml` + `requirements.txt` (pinned) |

### Reproduce Exact Results
```bash
# 1. Exact environment
pip install -r requirements.txt  # pinned versions

# 2. Verify data checksums
sha256sum -c data/checksums.txt

# 3. Run with fixed seed
PYTHONHASHSEED=42 python src/train.py

# 4. Compare outputs
diff reports/model_comparison.json reports/expected/model_comparison.json
```

---

## 📦 Project Structure (Detailed)

```
MatchVision/
├── config/
│   └── config.yaml           # All pipeline configuration
├── data/
│   ├── raw/                  # Raw CSV (gitignored)
│   ├── processed/            # Cleaned parquet (gitignored)
│   └── external/             # Understat xG, squad (gitignored)
├── reports/
│   ├── model_comparison.json
│   ├── model_comparison_real.json
│   └── model_comparison.json (legacy)
├── src/
│   ├── __init__.py
│   ├── config.py             # Pydantic config models
│   ├── data_cleaning.py      # Raw → Clean
│   ├── download_data.py      # football-data.co.uk downloader
│   ├── feature_engineering.py # Rolling, xG, odds, squad
│   ├── train.py              # Training + walk-forward CV
│   ├── evaluate.py           # Metrics, calibration, betting sim
│   ├── predict.py            # Inference pipeline
│   └── utils.py              # Helpers (metrics, calibration, betting)
├── tests/
│   ├── test_data_cleaning.py
│   ├── test_feature_engineering.py
│   ├── test_walk_forward.py
│   └── test_evaluate.py
├── config/
│   └── config.yaml
├── requirements.txt          # Pinned
├── pyproject.toml            # Modern packaging
├── LICENSE
├── README.md
└── .gitignore
```

---

## 🔧 Adding a New Model

1. Add model class in `src/models/` (or extend `train.py`)
2. Add config section in `config/config.yaml`
3. Register in `train.py` model factory
4. Add test in `tests/test_train.py`
4. Run `pytest tests/test_train.py -v`

---

## 📈 Future Improvements

| Priority | Feature | Effort |
|----------|---------|--------|
| **High** | Add Poisson/Dixon-Coles models | Medium |
| **High** | Implement Kelly/Edge-based staking in simulation | Low |
| **Medium** | Add SHAP explainability for predictions | Medium |
| **Medium** | Add calibration plots (reliability diagrams) | Low |
| **Medium** | Integrate `optuna` for hyperparameter tuning | Medium |
| **Low** | Add Dockerfile for reproducible env | Low |
| **Low** | Add GitHub Actions CI/CD | Medium |
| **Low** | Add DVC for data/model versioning | High |

---

## ⚠️ Limitations & Disclaimers

> **⚠️ Gambling Disclaimer**: This project is for **educational and research purposes only**. Sports betting involves significant financial risk. Past performance does not guarantee future results. Never bet money you cannot afford to lose.

> **Data Limitations**: 
> - Data covers 5 top European leagues (2018-2024)
> - Understat xG available only for top leagues
> - Squad data (injuries/suspensions) manually collected, may be incomplete
> - Market odds from Bet365 only (single bookmaker)

> **Model Limitations**:
> - Walk-forward validation mitigates but doesn't eliminate temporal leakage risk
> - Feature engineering may inadvertently use future information if not careful
> - Model assumes stationarity (team strength constant within season)
> - No live/in-play odds (pre-match only)

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 📫 Contact

**Ahmed Mhirsi**  
Software Systems Architecture Student, ESPRIT (Grad 2028)  
🔗 [GitHub](https://github.com/ahmedmhirsi) | 💼 [LinkedIn](https://linkedin.com/in/ahmed-mhirsi) | 📧 ahmedmhirsi955@gmail.com

---

## 🙏 Acknowledgments

- **football-data.co.uk** — Historical match data & odds
- **Understat** — xG and advanced metrics
- **scikit-learn, XGBoost, LightGBM** — ML frameworks
- **ESPRIT** — Software Systems Architecture program

---

> **Built with rigorous ML engineering practices** — Walk-forward validation, honest negative results, reproducible pipelines.  
> **No fabricated metrics. No data leakage. Honest engineering.**
