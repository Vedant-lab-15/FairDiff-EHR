"""
Create Summary Report for FairDiff-EHR Results
Compares baseline, reweighting, and adversarial fairness approaches.
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_results():
    """Load all evaluation results."""
    results = {}
    
    # Load reweighting results
    reweight_path = Path('results/fairness_reweight_results.json')
    if reweight_path.exists():
        with open(reweight_path, 'r') as f:
            results['reweight'] = json.load(f)
    
    # Load adversarial results
    adversarial_path = Path('results/fairness_adversarial_results.json')
    if adversarial_path.exists():
        with open(adversarial_path, 'r') as f:
            results['adversarial'] = json.load(f)
    
    return results


def create_comparison_table(results):
    """Create comparison table of all methods."""
    
    methods = []
    metrics = []
    
    for method_name, result in results.items():
        # Extract synthetic results
        synthetic = result['synthetic']
        baseline = result['baseline']
        
        # Add synthetic method results
        methods.append({
            'Method': f'FairDiff-{method_name.title()}',
            'Accuracy': synthetic['performance']['accuracy'],
            'F1 Score': synthetic['performance']['f1_score'],
            'AUC Score': synthetic['performance']['auc_score'],
            'DP Difference': synthetic['fairness'].get('demographic_parity_difference', 0.0),
            'EO Difference': synthetic['fairness'].get('equalized_odds_difference', 0.0),
            'Training Samples': synthetic['data_info']['n_train_samples'],
            'Test Samples': synthetic['data_info']['n_test_samples']
        })
        
        # Add baseline results (only once)
        if method_name == list(results.keys())[0]:  # First method
            methods.append({
                'Method': 'Baseline (No Fairness)',
                'Accuracy': baseline['performance']['accuracy'],
                'F1 Score': baseline['performance']['f1_score'],
                'AUC Score': baseline['performance']['auc_score'],
                'DP Difference': baseline['fairness'].get('demographic_parity_difference', 0.0),
                'EO Difference': baseline['fairness'].get('equalized_odds_difference', 0.0),
                'Training Samples': baseline['data_info']['n_train_samples'],
                'Test Samples': baseline['data_info']['n_test_samples']
            })
    
    return pd.DataFrame(methods)


def create_training_summary():
    """Create training summary from checkpoints."""
    
    training_summary = []
    
    # Check baseline training
    baseline_args_path = Path('checkpoints/baseline/args.json')
    if baseline_args_path.exists():
        with open(baseline_args_path, 'r') as f:
            args = json.load(f)
        
        training_summary.append({
            'Method': 'Baseline',
            'Fairness Mode': 'None',
            'Protected Attr': 'N/A',
            'Fairness Lambda': 'N/A',
            'Epochs': args['epochs'],
            'Batch Size': args['batch_size'],
            'Learning Rate': args['lr'],
            'Input Dim': args['input_dim']
        })
    
    # Check reweighting training
    reweight_args_path = Path('checkpoints/fairdiff_reweight/args.json')
    if reweight_args_path.exists():
        with open(reweight_args_path, 'r') as f:
            args = json.load(f)
        
        training_summary.append({
            'Method': 'FairDiff-Reweight',
            'Fairness Mode': args['fairness_mode'],
            'Protected Attr': args['protected_attr'],
            'Fairness Lambda': args['fairness_lambda'],
            'Epochs': args['epochs'],
            'Batch Size': args['batch_size'],
            'Learning Rate': args['lr'],
            'Input Dim': args['input_dim']
        })
    
    # Check adversarial training
    adversarial_args_path = Path('checkpoints/fairdiff_adversarial/args.json')
    if adversarial_args_path.exists():
        with open(adversarial_args_path, 'r') as f:
            args = json.load(f)
        
        training_summary.append({
            'Method': 'FairDiff-Adversarial',
            'Fairness Mode': args['fairness_mode'],
            'Protected Attr': args['protected_attr'],
            'Fairness Lambda': args['fairness_lambda'],
            'Epochs': args['epochs'],
            'Batch Size': args['batch_size'],
            'Learning Rate': args['lr'],
            'Input Dim': args['input_dim']
        })
    
    return pd.DataFrame(training_summary)


def create_data_summary():
    """Create data preprocessing summary."""
    
    metadata_path = Path('processed_data/metadata.json')
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        return {
            'Total Patients': metadata['n_patients'],
            'Sequence Length': metadata['max_seq_len'],
            'Feature Dimension': metadata['feature_dim'],
            'Max Features': metadata['max_features'],
            'Time Window (hours)': metadata['time_window_hours']
        }
    
    return {}


def generate_report():
    """Generate comprehensive report."""
    
    print("=" * 60)
    print("FAIRDIFF-EHR IMPLEMENTATION SUMMARY REPORT")
    print("=" * 60)
    
    # Data Summary
    print("\n1. DATA PREPROCESSING SUMMARY")
    print("-" * 40)
    data_summary = create_data_summary()
    for key, value in data_summary.items():
        print(f"{key}: {value}")
    
    # Training Summary
    print("\n2. TRAINING CONFIGURATION SUMMARY")
    print("-" * 40)
    training_df = create_training_summary()
    if not training_df.empty:
        print(training_df.to_string(index=False))
    else:
        print("No training configuration found.")
    
    # Results Summary
    print("\n3. EVALUATION RESULTS SUMMARY")
    print("-" * 40)
    results = load_results()
    
    if results:
        comparison_df = create_comparison_table(results)
        print(comparison_df.to_string(index=False, float_format='%.4f'))
        
        # Save detailed results
        comparison_df.to_csv('results/comparison_summary.csv', index=False)
        print(f"\nDetailed results saved to: results/comparison_summary.csv")
        
    else:
        print("No evaluation results found.")
    
    # Implementation Status
    print("\n4. IMPLEMENTATION STATUS")
    print("-" * 40)
    
    components = [
        ("Data Preprocessing", Path('preprocess_mimic.py').exists()),
        ("ETDiff Model", Path('models/etdiff.py').exists()),
        ("Fairness Loss Functions", Path('training/fair_loss.py').exists()),
        ("Training Script", Path('etdiff_train.py').exists()),
        ("Generation Script", Path('generate_synthetic.py').exists()),
        ("Evaluation Script", Path('evaluation/fairness_eval.py').exists()),
        ("Processed Data", Path('processed_data/mimic_train.npz').exists()),
        ("Baseline Model", Path('checkpoints/baseline/model_final.pt').exists()),
        ("FairDiff-Reweight Model", Path('checkpoints/fairdiff_reweight/model_final.pt').exists()),
        ("FairDiff-Adversarial Model", Path('checkpoints/fairdiff_adversarial/model_final.pt').exists()),
        ("Synthetic Data Generated", Path('synthetic_data').exists() and len(list(Path('synthetic_data').glob('*.npz'))) > 0),
        ("Evaluation Results", Path('results').exists() and len(list(Path('results').glob('*.json'))) > 0)
    ]
    
    for component, status in components:
        status_str = "✓ COMPLETE" if status else "✗ MISSING"
        print(f"{component:<30} {status_str}")
    
    # Next Steps
    print("\n5. NEXT STEPS FOR IEEE PAPER")
    print("-" * 40)
    next_steps = [
        "1. Run longer training (50-100 epochs) for better convergence",
        "2. Perform hyperparameter sweep for fairness lambda (0.01, 0.05, 0.1, 0.5, 1.0)",
        "3. Test different protected attributes (age_group, ethnicity)",
        "4. Generate larger synthetic datasets (10K+ samples)",
        "5. Evaluate on multiple downstream tasks (mortality, readmission, length_of_stay)",
        "6. Compare with other fairness baselines (Fair-SMOTE, post-processing)",
        "7. Create Pareto frontier plots (utility vs fairness trade-offs)",
        "8. Analyze feature importance and model interpretability",
        "9. Validate on external datasets if available",
        "10. Write up results with statistical significance tests"
    ]
    
    for step in next_steps:
        print(step)
    
    # File Structure
    print("\n6. PROJECT FILE STRUCTURE")
    print("-" * 40)
    
    def print_tree(path, prefix="", max_depth=3, current_depth=0):
        if current_depth >= max_depth:
            return
        
        path = Path(path)
        if not path.exists():
            return
            
        items = sorted([p for p in path.iterdir() if not p.name.startswith('.')])
        
        for i, item in enumerate(items):
            is_last = i == len(items) - 1
            current_prefix = "└── " if is_last else "├── "
            print(f"{prefix}{current_prefix}{item.name}")
            
            if item.is_dir() and current_depth < max_depth - 1:
                extension = "    " if is_last else "│   "
                print_tree(item, prefix + extension, max_depth, current_depth + 1)
    
    print_tree(".", max_depth=2)
    
    print("\n" + "=" * 60)
    print("REPORT COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    generate_report()