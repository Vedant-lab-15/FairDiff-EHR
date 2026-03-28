"""
Generate Synthetic EHR Data using trained FairDiff-EHR model
"""

import argparse
import os
import numpy as np
import torch
from tqdm import tqdm

from models.etdiff import ETDiffModel, DiffusionScheduler, ETDiffPipeline


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Generate synthetic EHR data')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--num_samples', type=int, default=1000,
                       help='Number of samples to generate')
    parser.add_argument('--batch_size', type=int, default=100,
                       help='Batch size for generation')
    parser.add_argument('--output', type=str, default='synthetic_samples.npz',
                       help='Output path for synthetic data')
    parser.add_argument('--num_inference_steps', type=int, default=None,
                       help='Number of denoising steps (default: use all timesteps)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    
    # Conditional generation arguments
    parser.add_argument('--conditional', action='store_true',
                       help='Enable conditional generation based on mortality labels')
    parser.add_argument('--real_data_path', type=str, default=None,
                       help='Path to real data for mortality distribution (required for conditional generation)')
    parser.add_argument('--mortality_distribution', type=str, default='real',
                       choices=['real', 'balanced'],
                       help='Mortality distribution to use: real (from data) or balanced (50/50)')
    
    return parser.parse_args()


def load_model_from_checkpoint(checkpoint_path: str, device: str):
    """
    Load trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
        
    Returns:
        Loaded ETDiffPipeline
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint['args']
    
    # Create model with conditional support
    model = ETDiffModel(
        input_dim=args['input_dim'],
        hidden_dim=args['hidden_dim'],
        num_layers=args['num_layers'],
        max_seq_len=args['max_seq_len'],
        conditional=args.get('conditional', False),
        num_conditions=args.get('num_conditions', 2)
    )
    
    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create scheduler
    scheduler = DiffusionScheduler(num_timesteps=args['num_timesteps'])
    
    # Restore scheduler state if available
    if 'scheduler_state_dict' in checkpoint:
        for key, value in checkpoint['scheduler_state_dict'].items():
            if hasattr(scheduler, key):
                setattr(scheduler, key, value)
    
    # Create pipeline
    pipeline = ETDiffPipeline(model, scheduler, device)
    pipeline.model.eval()
    
    print(f"Loaded model with input_dim={args['input_dim']}, hidden_dim={args['hidden_dim']}")
    print(f"Conditional generation: {args.get('conditional', False)}")
    
    return pipeline, args


def generate_samples_in_batches(pipeline: ETDiffPipeline,
                               num_samples: int,
                               batch_size: int,
                               seq_len: int,
                               input_dim: int,
                               num_inference_steps: int = None,
                               conditions: np.ndarray = None) -> np.ndarray:
    """
    Generate synthetic samples in batches.
    
    Args:
        pipeline: Trained ETDiff pipeline
        num_samples: Total number of samples to generate
        batch_size: Batch size for generation
        seq_len: Sequence length
        input_dim: Input feature dimension
        num_inference_steps: Number of denoising steps
        conditions: Mortality conditions for conditional generation (num_samples,)
        
    Returns:
        Generated samples array (num_samples, seq_len, input_dim)
    """
    all_samples = []
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    print(f"Generating {num_samples} samples in {num_batches} batches...")
    if conditions is not None:
        print(f"Using conditional generation with mortality distribution: {np.bincount(conditions)}")
    
    with torch.no_grad():
        for i in tqdm(range(num_batches), desc="Generating batches"):
            # Determine batch size for this iteration
            current_batch_size = min(batch_size, num_samples - i * batch_size)
            
            # Get conditions for this batch
            batch_conditions = None
            if conditions is not None:
                start_idx = i * batch_size
                end_idx = start_idx + current_batch_size
                batch_conditions = torch.LongTensor(conditions[start_idx:end_idx]).to(pipeline.device)
            
            # Generate batch
            batch_shape = (current_batch_size, seq_len, input_dim)
            batch_samples = pipeline.sample(
                shape=batch_shape,
                num_inference_steps=num_inference_steps,
                conditions=batch_conditions
            )
            
            # Convert to numpy and store
            batch_samples_np = batch_samples.cpu().numpy()
            all_samples.append(batch_samples_np)
    
    # Concatenate all batches
    all_samples = np.concatenate(all_samples, axis=0)
    
    print(f"Generated {all_samples.shape[0]} samples with shape {all_samples.shape}")
    
    return all_samples


def generate_demographics(num_samples: int, 
                         protected_attr: str = 'gender',
                         mortality_labels: np.ndarray = None) -> dict:
    """
    Generate synthetic demographics to accompany EHR data.
    
    Args:
        num_samples: Number of samples
        protected_attr: Protected attribute to generate
        mortality_labels: Mortality labels if available
        
    Returns:
        Dictionary of demographic arrays
    """
    demographics = {}
    
    # Generate gender (binary)
    demographics['gender'] = np.random.randint(0, 2, num_samples)
    
    # Generate age groups (binary: <65, >=65)
    demographics['age_group'] = np.random.randint(0, 2, num_samples)
    
    # Generate ethnicity (binary: white, non-white)
    demographics['ethnicity'] = np.random.randint(0, 2, num_samples)
    
    # Add mortality labels if provided
    if mortality_labels is not None:
        demographics['mortality'] = mortality_labels
    else:
        # Generate random mortality labels (10% mortality rate)
        demographics['mortality'] = np.random.choice([0, 1], num_samples, p=[0.9, 0.1])
    
    return demographics


def load_real_mortality_distribution(real_data_path: str) -> np.ndarray:
    """
    Load mortality distribution from real data.
    
    Args:
        real_data_path: Path to real data file
        
    Returns:
        Mortality labels array
    """
    data = np.load(real_data_path)
    if 'mortality' in data:
        return data['mortality']
    else:
        print("Warning: No mortality labels found in real data")
        return None


def generate_mortality_conditions(num_samples: int, 
                                 distribution: str = 'real',
                                 real_mortality: np.ndarray = None) -> np.ndarray:
    """
    Generate mortality conditions for conditional generation.
    
    Args:
        num_samples: Number of samples to generate
        distribution: Distribution type ('real' or 'balanced')
        real_mortality: Real mortality labels for distribution estimation
        
    Returns:
        Mortality conditions array (num_samples,)
    """
    if distribution == 'balanced':
        # 50/50 split
        conditions = np.random.choice([0, 1], num_samples, p=[0.5, 0.5])
    elif distribution == 'real' and real_mortality is not None:
        # Use real distribution
        mortality_rate = np.mean(real_mortality)
        conditions = np.random.choice([0, 1], num_samples, p=[1-mortality_rate, mortality_rate])
        print(f"Using real mortality rate: {mortality_rate:.3f}")
    else:
        # Default: 10% mortality rate
        conditions = np.random.choice([0, 1], num_samples, p=[0.9, 0.1])
        print("Using default mortality rate: 0.1")
    
    return conditions
    
    return demographics


def main():
    """Main generation function."""
    args = parse_args()
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Load model
    pipeline, model_args = load_model_from_checkpoint(args.checkpoint, device)
    
    # Get model parameters
    input_dim = model_args['input_dim']
    max_seq_len = model_args['max_seq_len']
    is_conditional = model_args.get('conditional', False)
    
    # Use a reasonable sequence length (you might want to make this configurable)
    seq_len = min(50, max_seq_len)  # Use 50 or max_seq_len, whichever is smaller
    
    print(f"Generating samples with shape: ({args.num_samples}, {seq_len}, {input_dim})")
    
    # Handle conditional generation
    mortality_conditions = None
    if args.conditional and is_conditional:
        print("Conditional generation enabled")
        
        # Load real mortality distribution if needed
        real_mortality = None
        if args.real_data_path:
            real_mortality = load_real_mortality_distribution(args.real_data_path)
        
        # Generate mortality conditions
        mortality_conditions = generate_mortality_conditions(
            args.num_samples, args.mortality_distribution, real_mortality
        )
        
        print(f"Generated mortality conditions: {np.bincount(mortality_conditions)}")
        
    elif args.conditional and not is_conditional:
        print("Warning: Conditional generation requested but model was not trained conditionally")
        print("Falling back to unconditional generation")
    
    # Generate synthetic EHR data
    synthetic_ehr = generate_samples_in_batches(
        pipeline=pipeline,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        seq_len=seq_len,
        input_dim=input_dim,
        num_inference_steps=args.num_inference_steps,
        conditions=mortality_conditions
    )
    
    # Generate synthetic demographics
    print("Generating synthetic demographics...")
    demographics = generate_demographics(args.num_samples, mortality_labels=mortality_conditions)
    
    # Save synthetic data
    print(f"Saving synthetic data to {args.output}")
    
    save_dict = {
        'data': synthetic_ehr,
        'ehr_data': synthetic_ehr,  # Alternative key name
        **demographics
    }
    
    np.savez(args.output, **save_dict)
    
    print("Generation completed!")
    print(f"Synthetic EHR data shape: {synthetic_ehr.shape}")
    print(f"Demographics generated: {list(demographics.keys())}")
    if mortality_conditions is not None:
        print(f"Mortality distribution: {np.bincount(mortality_conditions)} (0=alive, 1=deceased)")
    print(f"Output saved to: {args.output}")


if __name__ == '__main__':
    main()