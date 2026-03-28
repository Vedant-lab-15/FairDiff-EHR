"""
IMPROVED FairDiff-EHR Training Script
Optimized hyperparameters and architecture for better performance.

Key Improvements:
1. Larger model capacity (256 hidden dim, 6 layers)
2. Better learning rate (1e-4 instead of 3e-5)
3. Cosine beta schedule for diffusion
4. Improved conditional embedding
5. Better normalization and regularization
"""

import argparse
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from etdiff_train import main, parse_args

if __name__ == '__main__':
    # Parse arguments
    parser = argparse.ArgumentParser(description='Train IMPROVED FairDiff-EHR model')
    
    # Override defaults with improved settings
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to processed EHR data (.npz file)')
    parser.add_argument('--demographics_path', type=str, default=None,
                       help='Path to demographics data (.npz file)')
    
    # IMPROVED MODEL SETTINGS
    parser.add_argument('--input_dim', type=int, default=167,
                       help='Input feature dimension (auto-detected from data)')
    parser.add_argument('--hidden_dim', type=int, default=256,
                       help='Hidden dimension (INCREASED from 128)')
    parser.add_argument('--num_layers', type=int, default=6,
                       help='Number of model layers (INCREASED from 4)')
    parser.add_argument('--max_seq_len', type=int, default=100,
                       help='Maximum sequence length')
    parser.add_argument('--conditional', action='store_true', default=True,
                       help='Enable conditional generation (RECOMMENDED)')
    parser.add_argument('--num_conditions', type=int, default=2,
                       help='Number of condition classes')
    
    # IMPROVED TRAINING SETTINGS
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate (INCREASED from 3e-5)')
    parser.add_argument('--epochs', type=int, default=400,
                       help='Number of training epochs (reduced from 800 for faster iteration)')
    parser.add_argument('--num_timesteps', type=int, default=1000,
                       help='Number of diffusion timesteps')
    parser.add_argument('--beta_schedule', type=str, default='cosine',
                       choices=['linear', 'cosine'],
                       help='Beta schedule (COSINE recommended)')
    
    # Optimizer settings
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--gradient_clip_norm', type=float, default=1.0,
                       help='Gradient clipping norm')
    parser.add_argument('--warmup_epochs', type=int, default=30,
                       help='Learning rate warmup epochs')
    parser.add_argument('--use_cosine_scheduler', action='store_true', default=True,
                       help='Use cosine annealing scheduler')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                       help='Minimum learning rate')
    
    # Fairness arguments
    parser.add_argument('--fairness', action='store_true', default=True,
                       help='Enable fairness constraints (RECOMMENDED)')
    parser.add_argument('--fairness_mode', type=str, default='reweight',
                       choices=['reweight', 'adversarial', 'proxy'],
                       help='Fairness mode (reweight is fastest)')
    parser.add_argument('--fairness_lambda', type=float, default=0.1,
                       help='Fairness loss weight')
    parser.add_argument('--fairness_metric', type=str, default='demographic_parity',
                       choices=['demographic_parity', 'equalized_odds'],
                       help='Fairness metric')
    parser.add_argument('--protected_attr', type=str, default='gender',
                       choices=['gender', 'age_group', 'ethnicity'],
                       help='Protected attribute')
    
    # Logging and saving
    parser.add_argument('--save_dir', type=str, default='checkpoints/improved',
                       help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs/improved',
                       help='Directory for tensorboard logs')
    parser.add_argument('--save_interval', type=int, default=50,
                       help='Save checkpoint every N epochs')
    parser.add_argument('--log_interval', type=int, default=50,
                       help='Log metrics every N steps')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    
    # Data subset options
    parser.add_argument('--demo_mimic', action='store_true',
                       help='Use demo MIMIC subset (100 patients)')
    parser.add_argument('--large_subset', action='store_true',
                       help='Use large MIMIC subset (5k-10k patients)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("IMPROVED FAIRDIFF-EHR TRAINING")
    print("="*80)
    print("\nKey Improvements:")
    print(f"  ✓ Model Capacity: {args.hidden_dim} hidden dim, {args.num_layers} layers")
    print(f"  ✓ Learning Rate: {args.lr} (3.3x higher)")
    print(f"  ✓ Beta Schedule: {args.beta_schedule} (better for EHR)")
    print(f"  ✓ Conditional: {args.conditional} (preserves relationships)")
    print(f"  ✓ Fairness: {args.fairness} ({args.fairness_mode} mode)")
    print(f"  ✓ Training Epochs: {args.epochs}")
    print("="*80)
    print()
    
    # Update sys.argv for main function
    sys.argv = ['etdiff_train.py']
    for key, value in vars(args).items():
        if isinstance(value, bool):
            if value:
                sys.argv.append(f'--{key}')
        else:
            sys.argv.extend([f'--{key}', str(value)])
    
    # Run main training
    main()
