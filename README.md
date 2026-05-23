# Numerai Tournament Models

Automated stock prediction pipeline for the Numerai tournament.
**Numerai** | Live tournament participation

## Problem

Numerai provides obfuscated, regularized financial features and asks participants to predict stock-specific returns. Models are evaluated on live market data with a multi-week horizon.

## Approach

### Pipeline

1. **Data Download**: Automated via Numerai API (`numeraipy`)
2. **EDA**: Feature distribution analysis, target correlation study, era-based analysis
3. **Baseline Model**: LightGBM with era-aware cross-validation
4. **Submission**: Automated prediction and upload pipeline

### Key Design Decisions

- **Era-aware CV**: Financial time series requires temporal split. No random shuffling.
- **Feature neutralization**: Reduce exposure to known market factors
- **Ensemble stability**: Seed-based ensembling for consistent live predictions

## Project Structure

```
notebooks/
  01_download_data.ipynb   # Data acquisition
  02_eda.ipynb             # Exploratory data analysis
  03_baseline_lgbm.ipynb   # LightGBM baseline
  04_submit.ipynb          # Submission pipeline
src/
  numerai_config.py        # Tournament configuration
  numerai_utils.py         # Utility functions
  run_baseline.py          # Automated baseline pipeline
```

## Tech Stack

Python, LightGBM, numeraipy, pandas, scikit-learn
