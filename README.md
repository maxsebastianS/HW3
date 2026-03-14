# MLOps Homework 3: DVC-Based Spam Detection Pipeline

## Project Overview
This project demonstrates a complete MLOps workflow for spam detection using **Data Version Control (DVC)**, parameter management, and experiment tracking. The implementation follows best practices learned in MLOPS lectures covering DVC pipelines, reproducibility, and experiment management.

## Key Learnings from Lectures

### Lecture 1: DVC Pipelines & Experiment Tracking
- **DVC (Data Version Control)**: Version control system designed for machine learning workflows
- **Pipeline Definition**: Using `dvc.yaml` to define reproducible ML pipelines with explicit dependencies
- **Parameter Management**: Centralizing hyperparameters in `params.yaml` for easy experimentation
- **Reproducibility**: Every pipeline run is reproducible with exact dependencies and outputs tracked

### Lecture 2: DVCLive & Metrics Tracking
- **DVCLive Integration**: Logging metrics and parameters directly from Python with `dvclive`
- **Experiment Comparison**: Automatically comparing experiment results with `dvc exp`
- **Non-Cached Metrics**: Using `cache: false` in `dvc.yaml` for metrics.json to capture results per run
- **Metrics Visualization**: DVCLive creates organized directories for easy metric inspection

## Dataset
- **Source**: Spam Detection Dataset from GitHub
- **Size**: 5,572 messages
- **Classes**: 2 (Ham: 4,228, Spam: 1,344)
- **Train/Test Split**: 80/20 (4,457 train, 1,115 test)
- **Features**: Binary text classification task

## Pipeline Architecture

### 5-Stage Automated Pipeline

```
data_ingestion → data_preprocessing → feature_engineering → model_building → model_evaluation
```

#### 1. Data Ingestion (`src/data_ingestion.py`)
- Downloads spam dataset from GitHub
- Renames columns (v1 → target, v2 → text)
- Splits into train/test sets (80/20)
- **Output**: `data/raw/train.csv`, `data/raw/test.csv`

#### 2. Data Preprocessing (`src/data_preprocessing.py`)
- Converts text to lowercase
- Tokenizes messages
- Removes English stopwords
- Applies Porter stemming
- Encodes target labels (ham=0, spam=1)
- Removes duplicates
- **Output**: `data/interim/train_processed.csv`, `data/interim/test_processed.csv`

#### 3. Feature Engineering (`src/feature_engineering.py`)
- Applies TF-IDF vectorization
- **Configurable**: `max_features` parameter (default: 50, tested: 100, 150)
- Generates sparse numerical features
- **Output**: `data/processed/train_tfidf.csv`, `data/processed/test_tfidf.csv`

#### 4. Model Building (`src/model_building.py`)
- Trains Random Forest classifier
- **Configurable**: `n_estimators` parameter (default: 25, tested: 50, 100)
- Uses `random_state=2` for reproducibility
- **Output**: `models/model.pkl` (pickled model)

#### 5. Model Evaluation (`src/model_evaluation.py`)
- Loads trained model
- Evaluates on test set
- Calculates 4 metrics: Accuracy, Precision, Recall, AUC
- Logs metrics with DVCLive
- **Output**: `reports/metrics.json`

## Project Structure
```
├── src/                          # Pipeline scripts
│   ├── data_ingestion.py         # Stage 1
│   ├── data_preprocessing.py     # Stage 2
│   ├── feature_engineering.py    # Stage 3
│   ├── model_building.py         # Stage 4
│   └── model_evaluation.py       # Stage 5
├── data/                         # Data directories (gitignored)
│   ├── raw/                      # Original downloaded data
│   ├── interim/                  # Preprocessed data
│   └── processed/                # Vectorized features
├── models/                       # Trained models (gitignored)
├── reports/                      # Metrics and results
│   ├── metrics.json              # Final metrics
│   ├── EXPERIMENTS_SUMMARY.md    # Experiment comparison
│   └── *.png                     # DVCLive outputs
├── dvc.yaml                      # Pipeline definition
├── dvc.lock                      # Runtime state (auto-generated)
├── params.yaml                   # Hyperparameter configuration
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Experiment Results

### Overview
Three experiments were conducted to optimize model performance by varying two key hyperparameters:

| Experiment | max_features | n_estimators | Accuracy | Precision | Recall | AUC |
|---|---|---|---|---|---|---|
| **Baseline** | 50 | 25 | 0.9500 | 0.8976 | 0.7308 | 0.9336 |
| **Exp 1** | 100 | 50 | 0.9582 | 0.9231 | 0.7692 | 0.9460 |
| **Exp 2** (Best) | 150 | 100 | **0.9628** | **0.9675** | 0.7628 | **0.9542** |

### Best Experiment: Experiment 2
- **Configuration**: `max_features=150`, `n_estimators=100`
- **Accuracy**: 96.28% (top performance)
- **Precision**: 96.75% (fewest false positives)
- **Recall**: 76.28% (identifies 3 of 4 spam messages)
- **AUC**: 0.9542 (excellent discrimination)

**Key Achievement**: Increasing feature count and ensemble size led to consistent performance improvements, with Experiment 2 achieving the best overall metrics.

## How to Run

### 1. Setup
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Full Pipeline
```bash
# Execute all 5 stages with default parameters (Baseline)
dvc repro

# Run specific experiment with parameter overrides
dvc exp run -S feature_engineering.max_features=100 -S model_building.n_estimators=50
```

### 3. View Results
```bash
# Display metrics from latest run
cat reports/metrics.json | python -m json.tool

# Compare all experiments
dvc exp show

# View DVCLive plots (if using GUI)
# Browser: dvclive/index.html
```

## DVC Configuration Details

### `dvc.yaml` - Pipeline Definition
```yaml
stages:
  data_ingestion:
    cmd: python src/data_ingestion.py
    params: [data_ingestion.test_size]
    outs: [data/raw]
  
  data_preprocessing:
    cmd: python src/data_preprocessing.py
    deps: [data/raw]
    outs: [data/interim]
  
  feature_engineering:
    cmd: python src/feature_engineering.py
    params: [feature_engineering.max_features]
    deps: [data/interim]
    outs: [data/processed]
  
  model_building:
    cmd: python src/model_building.py
    params: [model_building.n_estimators, model_building.random_state]
    deps: [data/processed]
    outs: [models/model.pkl]
  
  model_evaluation:
    cmd: python src/model_evaluation.py
    deps: [models/model.pkl, data/processed]
    outs:
      - reports/metrics.json:
          cache: false
```

### `params.yaml` - Hyperparameter Configuration
```yaml
data_ingestion:
  test_size: 0.2

feature_engineering:
  max_features: 150

model_building:
  n_estimators: 100
  random_state: 2
```

## Technologies Used

| Component | Purpose | Version/Details |
|---|---|---|
| **DVC 2.0+** | Pipeline orchestration, experiment tracking | Version control for ML |
| **Python 3.13** | Core language | venv for isolation |
| **scikit-learn** | RandomForest classifier, TF-IDF | ML algorithms |
| **pandas** | Data manipulation, CSV I/O | Data handling |
| **nltk** | Text preprocessing (tokenization, stemming) | NLP utilities |
| **PyYAML** | Parameter file parsing | Configuration management |
| **DVCLive** | Metrics logging and experiment tracking | Integrated with DVC |

## Key Learnings & Implementation

### 1. Parameter-Driven Pipelines
- Using `params.yaml` enables quick experimentation without code changes
- DVC automatically detects parameter changes and re-runs affected stages
- Example: `dvc exp run -S feature_engineering.max_features=150`

### 2. Reproducibility Through Tracking
- `dvc.lock` captures exact execution state (hashes, parameter values, file sizes)
- Every stage's dependencies and outputs are tracked
- Results can be reproduced exactly on any machine with `dvc repro`

### 3. Non-Cached Metrics for Experiments
- Metrics are configured with `cache: false` in `dvc.yaml`
- Each experiment run produces new metrics without caching
- DVCLive integration automatically logs metrics and parameters

### 4. Experiment Comparison
- DVC automatically tracks all experiments
- `dvc exp show` displays side-by-side comparison
- Parameter values and metrics are clearly compared

### 5. Pipeline Dependencies
- Explicit DAG (Directed Acyclic Graph) prevents errors
- Only affected stages re-run when upstream data changes
- Efficient resource usage for large pipelines

## Results Summary

**Best Model Performance**: Experiment 2 achieved:
- ✓ **Highest Accuracy**: 96.28%
- ✓ **Highest Precision**: 96.75%
- ✓ **Highest AUC**: 0.9542
- Strong recall: 76.28%

This demonstrates successful parameter tuning and MLOps practices through:
- Systematic experimentation
- Reproducible pipelines
- Metrics-driven decision making
- DVC-based workflow management

## References
- DVC Documentation: https://dvc.org/doc
- Source Dataset: Spam Detection Dataset (GitHub)
- Machine Learning Ops Best Practices

---

**Assignment**: MLOPS Homework 3  
**Date**: March 2026  
**Framework**: DVC + MLOps Pipeline  
**Status**: ✓ Complete with 3 experiments and optimal results
