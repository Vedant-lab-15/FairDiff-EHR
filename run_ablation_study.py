"""
Ablation Study Script for FairDiff-EHR
Systematically varies hyperparameters for comprehensive evaluation.
"""

import subprocess
import os
import time
import itertools
from pathlib import Path
import pandas as pd
import json


def run_command_with_timeout(cmd, timeout=3600):
    """Run command with timeout."""
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
        return True, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return False, "", "Timeout expired"
    except subprocess.CalledProcessError as e:
        return False, e.stdout, e.stderr


def run_ablation_study():
    """Run comprehensive ablation study."""
    
    print("FAIRDIFF-EHR: ABLATION STUDY FOR IEEE PAPER")
    print("=" * 60)
    
    # Ablation parameters
    ablation_params = {
        'fairness_lambda': [0.01, 0.05, 0.1, 0.5, 1.0],
        'protected_attr': ['gender', 'age_group', 'ethnicity'],
        'fairness_mode': ['reweight', 'adversarial'],
        'epochs': [50, 100]  # Different training lengths
    }
    
    # Base parameters
    base_params = {
        'data_path': 'processed_data/mimic_train.npz',
        'batch_size': 64,
        'lr': 1e-4,
        'save_interval': 25
    }
    
    # Create results directory
    ablation_dir = Path('ablation_results')
    ablation_dir.mkdir(exist_ok=True)
    
    # Generate all combinations
    param_combinations = []
    
    # Lambda ablation (adversarial mode only)
    for lambda_val in ablation_params['fairness_lambda']:
        param_combinations.append({
            **base_params,
            'fairness': True,
            'fairness_mode': 'adversarial',
            'fairness_lambda': lambda_val,
            'protected_attr': 'gender',
            'epochs': 50,
            'experiment_name': f'lambda_{lambda_val}'
        })
    
    # Protected attribute ablation
    for attr in ablation_params['protected_attr']:
        param_combinations.append({
            **base_params,
            'fairness': True,
            'fairness_mode': 'reweight',
            'fairness_lambda': 0.1,
            'protected_attr': attr,
            'epochs': 50,
            'experiment_name': f'attr_{attr}'
        })
    
    # Fairness mode comparison
    for mode in ablation_params['fairness_mode']:
        param_combinations.append({
            **base_params,
            'fairness': True,
            'fairness_mode': mode,
            'fairness_lambda': 0.1,
            'protected_attr': 'gender',
            'epochs': 100,
            'experiment_name': f'mode_{mode}_long'
        })
    
    # Baseline comparison
    param_combinations.append({
        **base_params,
        'fairness': False,
        'epochs': 100,
        'experiment_name': 'baseline_long'
    })
    
    print(f"Running {len(param_combinations)} ablation experiments...")
    
    results_summary = []
    successful_experiments = 0
    
    for i, params in enumerate(param_combinations, 1):
        experiment_name = params.pop('experiment_name')
        print(f"\n{'='*60}")
        print(f"EXPERIMENT {i}/{len(param_combinations)}: {experiment_name}")
        print(f"{'='*60}")
        
        # Create experiment directory
        exp_dir = ablation_dir / experiment_name
        exp_dir.mkdir(exist_ok=True)
        
        # Build training command
        train_cmd = ['python', 'etdiff_train.py']
        for key, value in params.items():
            if key == 'fairness' and value:
                train_cmd.append('--fairness')
            elif key != 'fairness':
                train_cmd.extend([f'--{key}', str(value)])
        
        train_cmd.extend(['--save_dir', str(exp_dir / 'checkpoints')])
        train_cmd.extend(['--log_dir', str(exp_dir / 'logs')])
        
        print(f"Training command: {' '.join(train_cmd)}")
        
        # Run training
        start_time = time.time()
        success, stdout, stderr = run_command_with_timeout(train_cmd, timeout=7200)  # 2 hour timeout
        train_time = time.time() - start_time
        
        if not success:
            print(f"❌ Training failed: {stderr}")
            continue
        
        print(f"✅ Training completed in {train_time:.1f}s")
        
        # Generate synthetic data
        checkpoint_path = exp_dir / 'checkpoints' / 'model_final.pt'
        if not checkpoint_path.exists():
            # Try epoch checkpoint
            checkpoint_files = list((exp_dir / 'checkpoints').glob('model_epoch*.pt'))
            if checkpoint_files:
                checkpoint_path = sorted(checkpoint_files)[-1]  # Latest epoch
            else:
                print(f"❌ No checkpoint found for {experiment_name}")
                continue
        
        synthetic_path = exp_dir / 'synthetic_samples.npz'
        gen_cmd = [
            'python', 'generate_synthetic.py',
            '--checkpoint', str(checkpoint_path),
            '--num_samples', '2000',
            '--batch_size', '100',
            '--output', str(synthetic_path)
        ]
        
        print(f"Generation command: {' '.join(gen_cmd)}")
        success, stdout, stderr = run_command_with_timeout(gen_cmd, timeout=1800)  # 30 min timeout
        
        if not success:
            print(f"❌ Generation failed: {stderr}")
            continue
        
        print(f"✅ Generation completed")
        
        # Evaluate fairness
        eval_path = exp_dir / 'evaluation_results.json'
        eval_cmd = [
            'python', 'evaluation/fairness_eval.py',
            '--synthetic_path', str(synthetic_path),
            '--real_test_path', 'processed_data/mimic_test.npz',
            '--task', 'mortality',
            '--protected_attr', params.get('protected_attr', 'gender'),
            '--model_type', 'logistic',
            '--output_path', str(eval_path)
        ]
        
        print(f"Evaluation command: {' '.join(eval_cmd)}")
        success, stdout, stderr = run_command_with_timeout(eval_cmd, timeout=600)  # 10 min timeout
        
        if not success:
            print(f"❌ Evaluation failed: {stderr}")
            continue
        
        print(f"✅ Evaluation completed")
        
        # Load and store results
        if eval_path.exists():
            with open(eval_path, 'r') as f:
                eval_results = json.load(f)
            
            # Extract key metrics
            synthetic_perf = eval_results['synthetic']['performance']
            synthetic_fair = eval_results['synthetic']['fairness']
            
            result_row = {
                'experiment': experiment_name,
                'fairness_mode': params.get('fairness_mode', 'none'),
                'fairness_lambda': params.get('fairness_lambda', 0.0),
                'protected_attr': params.get('protected_attr', 'gender'),
                'epochs': params.get('epochs', 50),
                'accuracy': synthetic_perf['accuracy'],
                'f1_score': synthetic_perf['f1_score'],
                'auc_score': synthetic_perf['auc_score'],
                'demographic_parity_diff': synthetic_fair.get('demographic_parity_difference', 0.0),
                'equalized_odds_diff': synthetic_fair.get('equalized_odds_difference', 0.0),
                'training_time': train_time
            }
            
            results_summary.append(result_row)
            successful_experiments += 1
            
            print(f"✅ Results recorded: AUC={synthetic_perf['auc_score']:.3f}, DP={synthetic_fair.get('demographic_parity_difference', 0.0):.3f}")
        
        print(f"Experiment {experiment_name} completed successfully!")
    
    # Save comprehensive results
    if results_summary:
        results_df = pd.DataFrame(results_summary)
        results_csv_path = ablation_dir / 'ablation_results_summary.csv'
        results_df.to_csv(results_csv_path, index=False)
        
        print(f"\n{'='*60}")
        print("ABLATION STUDY SUMMARY")
        print(f"{'='*60}")
        print(f"Total experiments: {len(param_combinations)}")
        print(f"Successful: {successful_experiments}")
        print(f"Failed: {len(param_combinations) - successful_experiments}")
        print(f"Results saved to: {results_csv_path}")
        
        # Print top results
        print(f"\nTop 5 Results by AUC:")
        top_auc = results_df.nlargest(5, 'auc_score')[['experiment', 'auc_score', 'demographic_parity_diff']]
        print(top_auc.to_string(index=False))
        
        print(f"\nBest Fairness Results (lowest DP difference):")
        best_fair = results_df.nsmallest(5, 'demographic_parity_diff')[['experiment', 'auc_score', 'demographic_parity_diff']]
        print(best_fair.to_string(index=False))
        
        return results_df
    else:
        print("❌ No successful experiments completed")
        return None


def analyze_ablation_results(results_df):
    """Analyze ablation study results."""
    
    if results_df is None:
        return
    
    print(f"\n{'='*60}")
    print("ABLATION ANALYSIS")
    print(f"{'='*60}")
    
    # Lambda analysis
    lambda_results = results_df[results_df['experiment'].str.contains('lambda')]
    if not lambda_results.empty:
        print("\n1. LAMBDA ABLATION ANALYSIS:")
        lambda_analysis = lambda_results.groupby('fairness_lambda').agg({
            'auc_score': 'mean',
            'demographic_parity_diff': 'mean'
        }).round(4)
        print(lambda_analysis)
        
        # Find optimal lambda
        lambda_analysis['utility_fairness_score'] = lambda_analysis['auc_score'] * (1 - lambda_analysis['demographic_parity_diff'])
        best_lambda = lambda_analysis['utility_fairness_score'].idxmax()
        print(f"\nOptimal lambda: {best_lambda} (highest utility-fairness score)")
    
    # Protected attribute analysis
    attr_results = results_df[results_df['experiment'].str.contains('attr')]
    if not attr_results.empty:
        print("\n2. PROTECTED ATTRIBUTE ANALYSIS:")
        attr_analysis = attr_results.groupby('protected_attr').agg({
            'auc_score': 'mean',
            'demographic_parity_diff': 'mean'
        }).round(4)
        print(attr_analysis)
    
    # Mode comparison
    mode_results = results_df[results_df['experiment'].str.contains('mode')]
    if not mode_results.empty:
        print("\n3. FAIRNESS MODE COMPARISON:")
        mode_analysis = mode_results.groupby('fairness_mode').agg({
            'auc_score': 'mean',
            'demographic_parity_diff': 'mean',
            'training_time': 'mean'
        }).round(4)
        print(mode_analysis)


if __name__ == '__main__':
    results_df = run_ablation_study()
    if results_df is not None:
        analyze_ablation_results(results_df)
        print("\n🎉 Ablation study completed! Results ready for IEEE paper.")