"""
FairDiff-EHR Training Script
Main training loop with fairness constraints for diffusion models on EHR data.
"""

import argparse
import os
import json
import numpy as np
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from typing import Dict, Any

from models.etdiff import ETDiffModel, DiffusionScheduler, ETDiffPipeline
from training.fair_loss import FairDiffusionLoss
from data.protected_attributes import FairDataLoader, ProtectedAttributeHandler, preprocess_mimic_demographics


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train FairDiff-EHR model')
    
    # Data arguments
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to processed EHR data (.npz file)')
    parser.add_argument('--demographics_path', type=str, default=None,
                       help='Path to demographics data (.npz file)')
    
    # Model arguments
    parser.add_argument('--input_dim', type=int, default=128,
                       help='Input feature dimension')
    parser.add_argument('--hidden_dim', type=int, default=256,  # INCREASED from 128
                       help='Hidden dimension (increased for better capacity)')
    parser.add_argument('--num_layers', type=int, default=6,  # INCREASED from 4
                       help='Number of model layers (increased for better capacity)')
    parser.add_argument('--max_seq_len', type=int, default=100,
                       help='Maximum sequence length')
    parser.add_argument('--conditional', action='store_true',
                       help='Enable conditional generation based on mortality labels')
    parser.add_argument('--num_conditions', type=int, default=2,
                       help='Number of condition classes (2 for mortality: 0/1)')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,  # INCREASED from 3e-5
                       help='Learning rate (increased for faster convergence)')
    parser.add_argument('--epochs', type=int, default=800,
                       help='Number of training epochs (default: 800 for paper results)')
    parser.add_argument('--num_timesteps', type=int, default=1000,
                       help='Number of diffusion timesteps')
    parser.add_argument('--beta_schedule', type=str, default='cosine',  # CHANGED to cosine
                       choices=['linear', 'cosine'],
                       help='Beta schedule type (cosine recommended for EHR data)')
    parser.add_argument('--demo_mimic', action='store_true',
                       help='Use demo MIMIC subset (100 patients)')
    parser.add_argument('--large_subset', action='store_true',
                       help='Use large MIMIC subset (5k-10k patients)')
    
    # Optimizer settings
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--gradient_clip_norm', type=float, default=1.0,
                       help='Gradient clipping norm')
    parser.add_argument('--warmup_epochs', type=int, default=50,
                       help='Learning rate warmup epochs')
    parser.add_argument('--use_cosine_scheduler', action='store_true', default=True,
                       help='Use cosine annealing scheduler (default: True)')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                       help='Minimum learning rate for cosine scheduler')
    
    # Fairness arguments
    parser.add_argument('--fairness', action='store_true',
                       help='Enable fairness constraints')
    parser.add_argument('--fairness_mode', type=str, default='reweight',
                       choices=['reweight', 'adversarial', 'proxy'],
                       help='Fairness mode')
    parser.add_argument('--fairness_lambda', type=float, default=0.1,
                       help='Fairness loss weight')
    parser.add_argument('--fairness_metric', type=str, default='demographic_parity',
                       choices=['demographic_parity', 'equalized_odds'],
                       help='Fairness metric to optimize')
    parser.add_argument('--protected_attr', type=str, default='gender',
                       choices=['gender', 'age_group', 'ethnicity'],
                       help='Protected attribute for fairness')
    
    # Logging and saving
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs',
                       help='Directory for tensorboard logs')
    parser.add_argument('--save_interval', type=int, default=100,
                       help='Save checkpoint every N epochs (increased for longer training)')
    parser.add_argument('--log_interval', type=int, default=100,
                       help='Log metrics every N steps')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    
    return parser.parse_args()


def load_data(data_path: str, demographics_path: str = None, demo_mimic: bool = False, large_subset: bool = False) -> Dict[str, Any]:
    """
    Load EHR data and demographics with support for different subset sizes.
    
    Args:
        data_path: Path to main EHR data
        demographics_path: Path to demographics data
        demo_mimic: Whether to use demo subset (100 patients)
        large_subset: Whether to use large subset (5k-10k patients)
        
    Returns:
        Dictionary containing loaded data
    """
    print(f"Loading data from {data_path}")
    
    # Load main EHR data
    data = np.load(data_path)
    ehr_data = data['data'] if 'data' in data else data['arr_0']
    
    print(f"Loaded EHR data shape: {ehr_data.shape}")
    
    # Load demographics from the same file or separate file
    demographics = {}
    
    # First try to load from the main data file
    for key in data.files:
        if key not in ['data', 'ehr_data']:
            demographics[key] = data[key]
            print(f"Loaded {key}: {demographics[key].shape}")
    
    # If demographics_path is provided and exists, load from there
    if demographics_path and os.path.exists(demographics_path):
        print(f"Loading additional demographics from {demographics_path}")
        demo_data = np.load(demographics_path)
        
        for key in demo_data.files:
            demographics[key] = demo_data[key]
            print(f"Loaded {key}: {demographics[key].shape}")
    
    # If no demographics found, create dummy data
    if not demographics:
        print("No demographics found, creating dummy data")
        n_samples = len(ehr_data)
        demographics = {
            'gender': np.random.randint(0, 2, n_samples),
            'age_group': np.random.randint(0, 2, n_samples),
            'ethnicity': np.random.randint(0, 2, n_samples)
        }
    
    # Subset selection
    if demo_mimic:
        print("Using demo MIMIC subset (100 patients)")
        demo_size = min(100, len(ehr_data))
        indices = np.random.choice(len(ehr_data), demo_size, replace=False)
        
        ehr_data = ehr_data[indices]
        for key in demographics:
            demographics[key] = demographics[key][indices]
        
        print(f"Demo subset shape: {ehr_data.shape}")
        
    elif large_subset:
        print("Using large MIMIC subset (5k-10k patients)")
        # Target 5k-10k patients, but respect available data
        target_size = min(10000, max(5000, len(ehr_data)))
        if len(ehr_data) > target_size:
            # Stratified sampling to maintain mortality distribution
            if 'mortality' in demographics:
                mortality_labels = demographics['mortality']
                # Stratified sampling
                from sklearn.model_selection import train_test_split
                indices = np.arange(len(ehr_data))
                selected_indices, _ = train_test_split(
                    indices, 
                    test_size=1.0 - (target_size / len(ehr_data)),
                    stratify=mortality_labels,
                    random_state=42
                )
            else:
                # Random sampling if no mortality labels
                selected_indices = np.random.choice(len(ehr_data), target_size, replace=False)
            
            ehr_data = ehr_data[selected_indices]
            for key in demographics:
                demographics[key] = demographics[key][selected_indices]
            
            print(f"Large subset shape: {ehr_data.shape}")
            if 'mortality' in demographics:
                mortality_rate = np.mean(demographics['mortality'])
                print(f"Mortality rate in subset: {mortality_rate:.3f}")
    
    return {
        'ehr_data': ehr_data,
        'demographics': demographics
    }


def create_data_loader(ehr_data: np.ndarray,
                      demographics: Dict[str, np.ndarray],
                      protected_attr: str,
                      batch_size: int,
                      use_fairness: bool) -> FairDataLoader:
    """Create fair data loader."""
    return FairDataLoader(
        data=ehr_data,
        demographics=demographics,
        protected_attr=protected_attr,
        batch_size=batch_size,
        shuffle=True,
        use_reweighting=(use_fairness and protected_attr in demographics)
    )


def train_epoch(pipeline: ETDiffPipeline,
               data_loader: FairDataLoader,
               loss_fn: FairDiffusionLoss,
               optimizer: optim.Optimizer,
               epoch: int,
               writer: SummaryWriter,
               log_interval: int,
               device: str,
               gradient_clip_norm: float = 1.0) -> Dict[str, float]:
    """Train for one epoch."""
    pipeline.model.train()
    
    total_losses = {
        'total_loss': 0.0,
        'diffusion_loss': 0.0,
        'fairness_loss': 0.0
    }
    num_batches = 0
    
    pbar = tqdm(data_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        optimizer.zero_grad()
        
        # Move data to device
        ehr_data = batch['data'].to(device)
        demographics = {k: v.to(device) for k, v in batch['demographics'].items()}
        sample_weights = batch['sample_weights'].to(device) if batch['sample_weights'] is not None else None
        protected_values = batch['protected_values']
        
        if protected_values is not None:
            protected_values = torch.LongTensor(protected_values).to(device)
        
        # Get mortality conditions for conditional training
        mortality_conditions = None
        if 'mortality' in demographics and pipeline.model.conditional:
            mortality_conditions = demographics['mortality'].to(device)
        
        # Forward pass through diffusion model
        predicted_noise, true_noise, timesteps = pipeline.training_step(ehr_data, mortality_conditions)
        
        # For fairness computation, we need denoised samples
        # Approximate denoised samples (this is a simplification)
        denoised_samples = ehr_data  # In practice, you might want to compute actual denoised samples
        
        # Compute loss
        loss_dict = loss_fn(
            pred_noise=predicted_noise,
            true_noise=true_noise,
            denoised_samples=denoised_samples,
            protected_values=protected_values,
            sample_weights=sample_weights
        )
        
        # Backward pass
        loss_dict['total_loss'].backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(pipeline.model.parameters(), max_norm=gradient_clip_norm)
        
        optimizer.step()
        
        # Update metrics
        for key, value in loss_dict.items():
            if isinstance(value, torch.Tensor):
                total_losses[key] += value.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'total_loss': f"{loss_dict['total_loss'].item():.4f}",
            'diff_loss': f"{loss_dict['diffusion_loss'].item():.4f}",
            'fair_loss': f"{loss_dict['fairness_loss'].item():.4f}"
        })
        
        # Log to tensorboard
        if batch_idx % log_interval == 0:
            global_step = epoch * len(data_loader) + batch_idx
            for key, value in loss_dict.items():
                if isinstance(value, torch.Tensor):
                    writer.add_scalar(f'train/{key}', value.item(), global_step)
    
    # Average losses
    avg_losses = {key: total / num_batches for key, total in total_losses.items()}
    return avg_losses


def main():
    """Main training function."""
    args = parse_args()
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Save arguments
    with open(os.path.join(args.save_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Load data
    data_dict = load_data(args.data_path, args.demographics_path, args.demo_mimic, args.large_subset)
    ehr_data = data_dict['ehr_data']
    demographics = data_dict['demographics']
    
    # Update input dimension based on data
    if len(ehr_data.shape) == 3:
        args.input_dim = ehr_data.shape[-1]
    else:
        raise ValueError(f"Expected 3D EHR data (B, T, F), got shape {ehr_data.shape}")
    
    print(f"Updated input_dim to {args.input_dim} based on data")
    
    # Create data loader
    data_loader = create_data_loader(
        ehr_data=ehr_data,
        demographics=demographics,
        protected_attr=args.protected_attr,
        batch_size=args.batch_size,
        use_fairness=args.fairness
    )
    
    # Create model and scheduler
    model = ETDiffModel(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        max_seq_len=args.max_seq_len,
        conditional=args.conditional,
        num_conditions=args.num_conditions,
        dropout=0.1  # Add dropout parameter
    )
    
    scheduler = DiffusionScheduler(
        num_timesteps=args.num_timesteps,
        beta_schedule=args.beta_schedule  # Use cosine schedule
    )
    pipeline = ETDiffPipeline(model, scheduler, device)
    
    # Create loss function
    loss_fn = FairDiffusionLoss(
        fairness_lambda=args.fairness_lambda,
        fairness_mode=args.fairness_mode if args.fairness else 'reweight',
        fairness_metric=args.fairness_metric,
        input_dim=args.input_dim,
        device=device
    )
    
    # Create optimizer
    optimizer = optim.AdamW(pipeline.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Create learning rate scheduler
    if args.use_cosine_scheduler:
        from torch.optim.lr_scheduler import CosineAnnealingLR
        lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
        print(f"Using cosine annealing scheduler: {args.lr} -> {args.min_lr}")
    else:
        lr_scheduler = None
    
    # Warmup scheduler
    if args.warmup_epochs > 0:
        warmup_factor = args.lr / (args.warmup_epochs * args.lr)
        print(f"Using warmup for {args.warmup_epochs} epochs")
    else:
        warmup_factor = 1.0
    
    # Create tensorboard writer
    writer = SummaryWriter(args.log_dir)
    
    print(f"Starting training for {args.epochs} epochs")
    print(f"Fairness enabled: {args.fairness}")
    if args.fairness:
        print(f"Fairness mode: {args.fairness_mode}")
        print(f"Protected attribute: {args.protected_attr}")
        print(f"Fairness lambda: {args.fairness_lambda}")
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        # Apply warmup
        if epoch <= args.warmup_epochs:
            warmup_lr = args.lr * (epoch / args.warmup_epochs)
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
        
        # Train epoch
        avg_losses = train_epoch(
            pipeline=pipeline,
            data_loader=data_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            epoch=epoch,
            writer=writer,
            log_interval=args.log_interval,
            device=device,
            gradient_clip_norm=args.gradient_clip_norm
        )
        
        # Step scheduler after warmup
        if epoch > args.warmup_epochs and lr_scheduler is not None:
            lr_scheduler.step()
        
        # Log current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('train/learning_rate', current_lr, epoch)
        
        # Log epoch metrics
        print(f"Epoch {epoch}/{args.epochs} (lr: {current_lr:.2e}):")
        for key, value in avg_losses.items():
            print(f"  {key}: {value:.4f}")
            writer.add_scalar(f'epoch/{key}', value, epoch)
        
        # Save checkpoint
        if epoch % args.save_interval == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': pipeline.model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.__dict__,
                'args': vars(args),
                'avg_losses': avg_losses
            }
            
            checkpoint_path = os.path.join(args.save_dir, f'model_epoch{epoch}.pt')
            torch.save(checkpoint, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
    
    # Save final model
    final_checkpoint = {
        'epoch': args.epochs,
        'model_state_dict': pipeline.model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.__dict__,
        'args': vars(args)
    }
    
    final_path = os.path.join(args.save_dir, 'model_final.pt')
    torch.save(final_checkpoint, final_path)
    print(f"Saved final model: {final_path}")
    
    writer.close()
    print("Training completed!")


if __name__ == '__main__':
    main()