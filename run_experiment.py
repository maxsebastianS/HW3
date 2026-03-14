#!/usr/bin/env python3
"""
Standalone script to run experiment 2 with n_estimators=100, max_features=150
"""

import sys
import os
import json
import yaml

# Add project to path
project_dir = '/Users/maxcu/Library/CloudStorage/OneDrive-TartuÜlikool/Andmeteadus/II semester/MLOPS/HW3'
sys.path.insert(0, project_dir)
os.chdir(project_dir)

try:
    # Update params
    params = {
        'data_ingestion': {'test_size': 0.2},
        'feature_engineering': {'max_features': 150},
        'model_building': {'n_estimators': 100, 'random_state': 2}
    }
    
    with open('params.yaml', 'w') as f:
        yaml.dump(params, f)
    
    print("Step 1: Running feature engineering with max_features=150...")
    from src import feature_engineering
    feature_engineering.main()
    print("✓ Feature engineering complete")
    
    print("\nStep 2: Running model building with n_estimators=100...")
    from src import model_building
    model_building.main()
    print("✓ Model building complete")
    
    print("\nStep 3: Running model evaluation...")
    from src import model_evaluation
    model_evaluation.main()
    print("✓ Model evaluation complete")
    
    # Read and display metrics
    print("\n" + "="*60)
    print("EXPERIMENT 2 RESULTS:")
    print("="*60)
    with open('reports/metrics.json', 'r') as f:
        metrics = json.load(f)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"AUC:       {metrics['auc']:.4f}")
    
    # Save summary
    summary = {
        'experiment': 'Experiment 2',
        'parameters': {
            'max_features': 150,
            'n_estimators': 100
        },
        'metrics': metrics
    }
    
    with open('/tmp/experiment2_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n✓ Experiment 2 complete! Results saved.")
    sys.exit(0)
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
