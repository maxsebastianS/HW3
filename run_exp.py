#!/usr/bin/env python3
import os
import sys
import yaml
import json

os.chdir("/Users/maxcu/Library/CloudStorage/OneDrive-TartuÜlikool/Andmeteadus/II semester/MLOPS/HW3")
sys.path.insert(0, 'src')

with open('params.yaml', 'r') as f:
    params = yaml.safe_load(f)

params['model_building']['n_estimators'] = 100
params['feature_engineering']['max_features'] = 150

with open('params.yaml', 'w') as f:
    yaml.dump(params, f)

import subprocess
result = subprocess.run(['source', 'venv/bin/activate', '&&', 'python3', 'src/feature_engineering.py', '&&', 'python3', 'src/model_building.py', '&&', 'python3', 'src/model_evaluation.py'], shell=False, capture_output=True, text=True)

if os.path.exists('reports/metrics.json'):
    with open('reports/metrics.json', 'r') as f:
        metrics = json.load(f)
        print("\nExperiment 2 Completed:")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"AUC: {metrics['auc']:.4f}")
