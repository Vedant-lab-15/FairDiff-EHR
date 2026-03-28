"""
Test FairDiff-EHR Implementation
Quick verification that all components work correctly.
"""

import numpy as np
import torch
from pathlib import Path
import sys

def test_data_loading():
    """Test data loading functionality."""
    print("Testing data loading...")
    
    # Check if processed data exists
    train_path = Path('processed_data/mimic_train.npz')
    test_path = Path('processed_data/mimic_test.npz')
    
    if not train_path.exists():
        print("❌ Training data not found. Run preprocessing first.")
        return False
    
    # Load and check data
    train_data = np.load(train_path)
    test_data = np.load(test_path)
    
    print(f"✅ Training data shape: {train_data['data'].shape}")
    print(f"✅ Test data shape: {test_data['data'].shape}")
    print(f"✅ Demographics: {[k for k in train_data.files if k not in ['data', 'ehr_data']]}")
    
    return True

def test_model_loading():
    """Test model loading and basic functionality."""
    print("\nTesting model components...")
    
    try:
        from models.etdiff import ETDiffModel, DiffusionScheduler, ETDiffPipeline
        from training.fair_loss import FairDiffusionLoss
        
        # Create small test model
        model = ETDiffModel(input_dim=10, hidden_dim=32, num_layers=2, max_seq_len=5)
        scheduler = DiffusionScheduler(num_timesteps=100)
        pipeline = ETDiffPipeline(model, scheduler, 'cpu')
        
        # Test forward pass
        test_input = torch.randn(2, 5, 10)  # (batch, seq, features)
        pred_noise, true_noise, timesteps = pipeline.training_step(test_input)
        
        print(f"✅ Model forward pass: {pred_noise.shape}")
        
        # Test fairness loss
        loss_fn = FairDiffusionLoss(input_dim=10, device='cpu')
        protected_values = torch.LongTensor([0, 1])
        
        loss_dict = loss_fn(
            pred_noise=pred_noise,
            true_noise=true_noise,
            denoised_samples=test_input,
            protected_values=protected_values
        )
        
        print(f"✅ Fairness loss computation: {loss_dict['total_loss'].item():.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False

def test_checkpoints():
    """Test if trained models exist and can be loaded."""
    print("\nTesting trained models...")
    
    checkpoints = [
        'checkpoints/baseline/model_final.pt',
        'checkpoints/fairdiff_reweight/model_final.pt',
        'checkpoints/fairdiff_adversarial/model_final.pt'
    ]
    
    found_models = 0
    for checkpoint_path in checkpoints:
        if Path(checkpoint_path).exists():
            try:
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                print(f"✅ {checkpoint_path}: epoch {checkpoint.get('epoch', 'unknown')}")
                found_models += 1
            except Exception as e:
                print(f"❌ {checkpoint_path}: failed to load ({e})")
        else:
            print(f"⚠️  {checkpoint_path}: not found")
    
    return found_models > 0

def test_synthetic_data():
    """Test synthetic data generation."""
    print("\nTesting synthetic data...")
    
    synthetic_files = [
        'synthetic_data/baseline_samples.npz',
        'synthetic_data/fairdiff_reweight_samples.npz', 
        'synthetic_data/fairdiff_adversarial_samples.npz'
    ]
    
    found_synthetic = 0
    for synthetic_path in synthetic_files:
        if Path(synthetic_path).exists():
            try:
                data = np.load(synthetic_path)
                print(f"✅ {synthetic_path}: {data['data'].shape}")
                found_synthetic += 1
            except Exception as e:
                print(f"❌ {synthetic_path}: failed to load ({e})")
        else:
            print(f"⚠️  {synthetic_path}: not found")
    
    return found_synthetic > 0

def test_evaluation_results():
    """Test evaluation results."""
    print("\nTesting evaluation results...")
    
    result_files = [
        'results/fairness_reweight_results.json',
        'results/fairness_adversarial_results.json'
    ]
    
    found_results = 0
    for result_path in result_files:
        if Path(result_path).exists():
            try:
                import json
                with open(result_path, 'r') as f:
                    results = json.load(f)
                
                synthetic_acc = results['synthetic']['performance']['accuracy']
                baseline_acc = results['baseline']['performance']['accuracy']
                print(f"✅ {result_path}: Synthetic={synthetic_acc:.3f}, Baseline={baseline_acc:.3f}")
                found_results += 1
            except Exception as e:
                print(f"❌ {result_path}: failed to load ({e})")
        else:
            print(f"⚠️  {result_path}: not found")
    
    return found_results > 0

def main():
    """Run all tests."""
    print("FAIRDIFF-EHR IMPLEMENTATION TEST")
    print("=" * 50)
    
    tests = [
        ("Data Loading", test_data_loading),
        ("Model Components", test_model_loading), 
        ("Trained Models", test_checkpoints),
        ("Synthetic Data", test_synthetic_data),
        ("Evaluation Results", test_evaluation_results)
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * 30)
        
        try:
            if test_func():
                passed_tests += 1
                print(f"✅ {test_name}: PASSED")
            else:
                print(f"❌ {test_name}: FAILED")
        except Exception as e:
            print(f"❌ {test_name}: ERROR - {e}")
    
    # Final summary
    print(f"\n{'='*50}")
    print("TEST SUMMARY")
    print(f"{'='*50}")
    print(f"Passed: {passed_tests}/{total_tests}")
    print(f"Success Rate: {passed_tests/total_tests*100:.1f}%")
    
    if passed_tests == total_tests:
        print("🎉 ALL TESTS PASSED - Implementation is ready!")
    elif passed_tests >= total_tests * 0.6:
        print("⚠️  MOSTLY WORKING - Some components need attention")
    else:
        print("❌ MAJOR ISSUES - Check implementation")
    
    # Recommendations
    print(f"\n{'='*50}")
    print("RECOMMENDATIONS")
    print(f"{'='*50}")
    
    if passed_tests < total_tests:
        print("To complete the implementation:")
        if not Path('processed_data/mimic_train.npz').exists():
            print("1. Run: python preprocess_mimic.py")
        if not Path('checkpoints/baseline/model_final.pt').exists():
            print("2. Run: python run_complete_pipeline.py")
        if not Path('results/fairness_reweight_results.json').exists():
            print("3. Run evaluation scripts")
    else:
        print("Your FairDiff-EHR implementation is complete!")
        print("Ready for IEEE paper experiments.")
        print("Next: Run longer training (50-100 epochs) for final results.")


if __name__ == '__main__':
    main()