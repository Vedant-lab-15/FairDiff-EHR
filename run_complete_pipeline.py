"""
Complete FairDiff-EHR Pipeline Script
Runs the entire pipeline from data preprocessing to evaluation for IEEE paper.
"""

import subprocess
import os
import time
from pathlib import Path


def run_command(cmd, description):
    """Run a command and track time."""
    print(f"\n{'='*60}")
    print(f"RUNNING: {description}")
    print(f"COMMAND: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    start_time = time.time()
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        end_time = time.time()
        print(f"✓ SUCCESS ({end_time - start_time:.1f}s)")
        return True
    except subprocess.CalledProcessError as e:
        end_time = time.time()
        print(f"✗ FAILED ({end_time - start_time:.1f}s)")
        print(f"Error: {e.stderr}")
        return False


def main():
    """Run complete FairDiff-EHR pipeline."""
    
    print("FAIRDIFF-EHR: COMPLETE PIPELINE FOR IEEE PAPER")
    print("=" * 60)
    
    # Create directories
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("synthetic_data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    pipeline_steps = [
        # Step 1: Data preprocessing (if not already done)
        {
            "cmd": ["python", "preprocess_mimic.py", "--data_dir", "data", 
                   "--output_dir", "processed_data", "--max_seq_len", "30", 
                   "--max_features", "500", "--time_window_hours", "12"],
            "description": "MIMIC-IV Data Preprocessing",
            "skip_if_exists": "processed_data/mimic_train.npz"
        },
        
        # Step 2: Train baseline model
        {
            "cmd": ["python", "etdiff_train.py", "--data_path", "processed_data/mimic_train.npz",
                   "--batch_size", "32", "--lr", "1e-3", "--epochs", "20",
                   "--save_dir", "checkpoints/baseline", "--save_interval", "10"],
            "description": "Training Baseline ETDiff Model (20 epochs)",
            "skip_if_exists": "checkpoints/baseline/model_final.pt"
        },
        
        # Step 3: Train FairDiff with reweighting
        {
            "cmd": ["python", "etdiff_train.py", "--data_path", "processed_data/mimic_train.npz",
                   "--batch_size", "32", "--lr", "1e-3", "--epochs", "20",
                   "--fairness", "--fairness_mode", "reweight", "--protected_attr", "gender",
                   "--save_dir", "checkpoints/fairdiff_reweight", "--save_interval", "10"],
            "description": "Training FairDiff-EHR with Reweighting (20 epochs)",
            "skip_if_exists": "checkpoints/fairdiff_reweight/model_final.pt"
        },
        
        # Step 4: Train FairDiff with adversarial fairness
        {
            "cmd": ["python", "etdiff_train.py", "--data_path", "processed_data/mimic_train.npz",
                   "--batch_size", "32", "--lr", "1e-3", "--epochs", "20",
                   "--fairness", "--fairness_mode", "adversarial", "--fairness_lambda", "0.1",
                   "--protected_attr", "gender", "--save_dir", "checkpoints/fairdiff_adversarial",
                   "--save_interval", "10"],
            "description": "Training FairDiff-EHR with Adversarial Fairness (20 epochs)",
            "skip_if_exists": "checkpoints/fairdiff_adversarial/model_final.pt"
        },
        
        # Step 5: Generate synthetic data from all models
        {
            "cmd": ["python", "generate_synthetic.py", 
                   "--checkpoint", "checkpoints/baseline/model_final.pt",
                   "--num_samples", "2000", "--batch_size", "100",
                   "--output", "synthetic_data/baseline_samples.npz"],
            "description": "Generating Baseline Synthetic Data (2000 samples)",
            "skip_if_exists": "synthetic_data/baseline_samples.npz"
        },
        
        {
            "cmd": ["python", "generate_synthetic.py",
                   "--checkpoint", "checkpoints/fairdiff_reweight/model_final.pt", 
                   "--num_samples", "2000", "--batch_size", "100",
                   "--output", "synthetic_data/fairdiff_reweight_samples.npz"],
            "description": "Generating FairDiff-Reweight Synthetic Data (2000 samples)",
            "skip_if_exists": "synthetic_data/fairdiff_reweight_samples.npz"
        },
        
        {
            "cmd": ["python", "generate_synthetic.py",
                   "--checkpoint", "checkpoints/fairdiff_adversarial/model_final.pt",
                   "--num_samples", "2000", "--batch_size", "100", 
                   "--output", "synthetic_data/fairdiff_adversarial_samples.npz"],
            "description": "Generating FairDiff-Adversarial Synthetic Data (2000 samples)",
            "skip_if_exists": "synthetic_data/fairdiff_adversarial_samples.npz"
        },
        
        # Step 6: Evaluate fairness for all approaches
        {
            "cmd": ["python", "evaluation/fairness_eval.py",
                   "--synthetic_path", "synthetic_data/fairdiff_reweight_samples.npz",
                   "--real_test_path", "processed_data/mimic_test.npz",
                   "--baseline_path", "synthetic_data/baseline_samples.npz",
                   "--task", "mortality", "--protected_attr", "gender",
                   "--model_type", "logistic",
                   "--output_path", "results/fairness_reweight_results.json"],
            "description": "Evaluating FairDiff-Reweight Fairness",
            "skip_if_exists": "results/fairness_reweight_results.json"
        },
        
        {
            "cmd": ["python", "evaluation/fairness_eval.py",
                   "--synthetic_path", "synthetic_data/fairdiff_adversarial_samples.npz",
                   "--real_test_path", "processed_data/mimic_test.npz", 
                   "--baseline_path", "synthetic_data/baseline_samples.npz",
                   "--task", "mortality", "--protected_attr", "gender",
                   "--model_type", "logistic",
                   "--output_path", "results/fairness_adversarial_results.json"],
            "description": "Evaluating FairDiff-Adversarial Fairness",
            "skip_if_exists": "results/fairness_adversarial_results.json"
        },
        
        # Step 7: Generate summary report
        {
            "cmd": ["python", "create_summary_report.py"],
            "description": "Generating Final Summary Report",
            "skip_if_exists": None
        }
    ]
    
    # Execute pipeline
    total_start = time.time()
    successful_steps = 0
    
    for i, step in enumerate(pipeline_steps, 1):
        print(f"\nSTEP {i}/{len(pipeline_steps)}: {step['description']}")
        
        # Check if we should skip this step
        if step.get('skip_if_exists') and Path(step['skip_if_exists']).exists():
            print(f"⏭️  SKIPPING: {step['skip_if_exists']} already exists")
            successful_steps += 1
            continue
        
        # Run the command
        success = run_command(step['cmd'], step['description'])
        if success:
            successful_steps += 1
        else:
            print(f"❌ Pipeline failed at step {i}. Check error messages above.")
            break
    
    total_end = time.time()
    
    # Final summary
    print(f"\n{'='*60}")
    print("PIPELINE EXECUTION SUMMARY")
    print(f"{'='*60}")
    print(f"Total Steps: {len(pipeline_steps)}")
    print(f"Successful: {successful_steps}")
    print(f"Failed: {len(pipeline_steps) - successful_steps}")
    print(f"Total Time: {total_end - total_start:.1f} seconds")
    
    if successful_steps == len(pipeline_steps):
        print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print("\nYour FairDiff-EHR implementation is ready for the IEEE paper!")
        print("\nNext steps:")
        print("1. Check results/ directory for evaluation metrics")
        print("2. Review checkpoints/ for trained models")
        print("3. Use synthetic_data/ for further analysis")
        print("4. Run longer training (50-100 epochs) for final results")
    else:
        print("❌ PIPELINE INCOMPLETE - Check error messages above")


if __name__ == '__main__':
    main()