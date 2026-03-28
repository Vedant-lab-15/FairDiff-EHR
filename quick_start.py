"""
Quick Start Script for FairDiff-EHR
Creates toy data and runs a complete training/evaluation pipeline for testing.
"""

import os
import numpy as np
import subprocess
import argparse


def create_toy_mimic_data(n_samples: int = 1000, 
                         seq_len: int = 20, 
                         n_features: int = 50,
                         output_dir: str = 'toy_data') -> None:
    """
    Create toy MIMIC-IV-like data for testing.
    
    Args:
        n_samples: Number of patient samples
        seq_len: Sequence length (time steps)
        n_features: Number of features (ICD codes, labs, etc.)
        output_dir: Directory to save toy data
    """
    print(f"Creating toy MIMIC data: {n_samples} samples, {seq_len} timesteps, {n_features} features")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create synthetic EHR time series data
    # Simulate realistic patterns with some temporal correlation
    ehr_data = []
    
    for i in range(n_samples):
        # Create patient-specific baseline
        patient_baseline = np.random.randn(n_features) * 0.5
        
        # Create temporal sequence with some correlation
        sequence = []
        prev_values = patient_baseline.copy()
        
        for t in range(seq_len):
            # Add temporal correlation + noise
            current_values = 0.8 * prev_values + 0.2 * np.random.randn(n_features)
            
            # Add some sparsity (many features are zero, like ICD codes)
            mask = np.random.rand(n_features) > 0.7  # 30% of features are non-zero
            current_values = current_values * mask
            
            sequence.append(current_values)
            prev_values = current_values
            
        ehr_data.append(sequence)
    
    ehr_data = np.array(ehr_data)  # Shape: (n_samples, seq_len, n_features)
    
    # Create demographics with realistic correlations
    demographics = {}
    
    # Gender: 55% female, 45% male (roughly MIMIC distribution)
    demographics['gender'] = np.random.choice([0, 1], n_samples, p=[0.45, 0.55])
    
    # Age groups: 40% young (<65), 60% elderly (>=65)
    demographics['age_group'] = np.random.choice([0, 1], n_samples, p=[0.4, 0.6])
    
    # Ethnicity: 70% white, 30% non-white
    demographics['ethnicity'] = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    
    # Create some correlation between demographics and health outcomes
    # (This creates the bias we want to mitigate)
    risk_factors = (
        demographics['age_group'] * 0.3 +  # Elderly have higher risk
        demographics['gender'] * 0.1 +     # Slight gender bias
        demographics['ethnicity'] * 0.2    # Ethnicity bias
    )
    
    # Adjust EHR data based on risk factors to create realistic bias
    for i in range(n_samples):
        risk_multiplier = 1.0 + risk_factors[i]
        ehr_data[i] = ehr_data[i] * risk_multiplier
    
    # Split into train/test
    split_idx = int(0.8 * n_samples)
    
    # Training data
    train_data = {
        'data': ehr_data[:split_idx],
        'ehr_data': ehr_data[:split_idx],
        'gender': demographics['gender'][:split_idx],
        'age_group': demographics['age_group'][:split_idx],
        'ethnicity': demographics['ethnicity'][:split_idx]
    }
    
    # Test data
    test_data = {
        'data': ehr_data[split_idx:],
        'ehr_data': ehr_data[split_idx:],
        'gender': demographics['gender'][split_idx:],
        'age_group': demographics['age_group'][split_idx:],
        'ethnicity': demographics['ethnicity'][split_idx:]
    }
    
    # Save data
    train_path = os.path.join(output_dir, 'mimic_train.npz')
    test_path = os.path.join(output_dir, 'mimic_test.npz')
    
    np.savez(train_path, **train_data)
    np.savez(test_path, **test_data)
    
    print(f"Saved training data: {train_path} (shape: {train_data['data'].shape})")
    print(f"Saved test data: {test_path} (shape: {test_data['data'].shape})")
    
    # Print demographic statistics
    print("\nDemographic Statistics (Training Set):")
    print(f"Gender distribution: {np.bincount(train_data['gender']) / len(train_data['gender'])}")
    print(f"Age group distribution: {np.bincount(train_data['age_group']) / len(train_data['age_group'])}")
    print(f"Ethnicity distribution: {np.bincount(train_data['ethnicity']) / len(train_data['ethnicity'])}")


def run_training_pipeline(data_dir: str = 'toy_data',
                         output_dir: str = 'toy_results',
                         epochs: int = 5) -> None:
    """
    Run complete training pipeline on toy data.
    
    Args:
        data_dir: Directory containing toy data
        output_dir: Directory for outputs
        epochs: Number of training epochs
    """
    print(f"\nRunning FairDiff-EHR training pipeline...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(data_dir, 'mimic_train.npz')
    test_path = os.path.join(data_dir, 'mimic_test.npz')
    
    # 1. Train baseline model (no fairness)
    print("\n1. Training baseline model...")
    baseline_dir = os.path.join(output_dir, 'baseline')
    
    baseline_cmd = [
        'python', 'etdiff_train.py',
        '--data_path', train_path,
        '--batch_size', '32',
        '--lr', '1e-3',
        '--epochs', str(epochs),
        '--save_dir', baseline_dir,
        '--log_dir', os.path.join(baseline_dir, 'logs'),
        '--save_interval', '2'
    ]
    
    subprocess.run(baseline_cmd, check=True)
    
    # 2. Train FairDiff model (with reweighting)
    print("\n2. Training FairDiff model with reweighting...")
    fairdiff_dir = os.path.join(output_dir, 'fairdiff_reweight')
    
    fairdiff_cmd = [
        'python', 'etdiff_train.py',
        '--data_path', train_path,
        '--batch_size', '32',
        '--lr', '1e-3',
        '--epochs', str(epochs),
        '--fairness',
        '--fairness_mode', 'reweight',
        '--protected_attr', 'gender',
        '--save_dir', fairdiff_dir,
        '--log_dir', os.path.join(fairdiff_dir, 'logs'),
        '--save_interval', '2'
    ]
    
    subprocess.run(fairdiff_cmd, check=True)
    
    # 3. Generate synthetic data
    print("\n3. Generating synthetic data...")
    
    # Generate baseline synthetic data
    baseline_checkpoint = os.path.join(baseline_dir, f'model_epoch{epochs}.pt')
    baseline_synthetic = os.path.join(output_dir, 'baseline_synthetic.npz')
    
    gen_baseline_cmd = [
        'python', 'generate_synthetic.py',
        '--checkpoint', baseline_checkpoint,
        '--num_samples', '500',
        '--batch_size', '50',
        '--output', baseline_synthetic
    ]
    
    subprocess.run(gen_baseline_cmd, check=True)
    
    # Generate FairDiff synthetic data
    fairdiff_checkpoint = os.path.join(fairdiff_dir, f'model_epoch{epochs}.pt')
    fairdiff_synthetic = os.path.join(output_dir, 'fairdiff_synthetic.npz')
    
    gen_fairdiff_cmd = [
        'python', 'generate_synthetic.py',
        '--checkpoint', fairdiff_checkpoint,
        '--num_samples', '500',
        '--batch_size', '50',
        '--output', fairdiff_synthetic
    ]
    
    subprocess.run(gen_fairdiff_cmd, check=True)
    
    # 4. Evaluate fairness
    print("\n4. Evaluating fairness...")
    
    eval_cmd = [
        'python', 'evaluation/fairness_eval.py',
        '--synthetic_path', fairdiff_synthetic,
        '--real_test_path', test_path,
        '--baseline_path', baseline_synthetic,
        '--task', 'mortality',
        '--protected_attr', 'gender',
        '--output_path', os.path.join(output_dir, 'fairness_results.json')
    ]
    
    subprocess.run(eval_cmd, check=True)
    
    print(f"\nPipeline completed! Results saved in: {output_dir}")
    print(f"Check fairness_results.json for detailed metrics.")


def main():
    """Main function for quick start."""
    parser = argparse.ArgumentParser(description='Quick start for FairDiff-EHR')
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Number of toy samples to create')
    parser.add_argument('--epochs', type=int, default=5,
                       help='Number of training epochs')
    parser.add_argument('--data_dir', type=str, default='toy_data',
                       help='Directory for toy data')
    parser.add_argument('--output_dir', type=str, default='toy_results',
                       help='Directory for results')
    parser.add_argument('--skip_data_creation', action='store_true',
                       help='Skip toy data creation (use existing data)')
    
    args = parser.parse_args()
    
    print("FairDiff-EHR Quick Start")
    print("=" * 40)
    
    # Create toy data
    if not args.skip_data_creation:
        create_toy_mimic_data(
            n_samples=args.n_samples,
            output_dir=args.data_dir
        )
    else:
        print("Skipping toy data creation...")
    
    # Run training pipeline
    try:
        run_training_pipeline(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs
        )
        
        print("\n" + "=" * 40)
        print("SUCCESS: Quick start completed!")
        print("=" * 40)
        
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Pipeline failed at step: {e.cmd}")
        print(f"Return code: {e.returncode}")
        print("Check the error messages above for details.")
        
    except Exception as e:
        print(f"\nERROR: Unexpected error: {e}")


if __name__ == '__main__':
    main()