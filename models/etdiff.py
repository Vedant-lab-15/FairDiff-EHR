"""
ETDiff Model - Simplified implementation based on TimeDiff
Denoising Diffusion Probabilistic Model for mixed-type EHR time series.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for timesteps."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with time embedding and improved architecture."""
    
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, dropout: float = 0.1):
        super().__init__()
        # FIXED: time_mlp should match time_emb_dim input
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, out_channels),
            nn.ReLU()
        )
        
        # IMPROVED: Better residual block with normalization
        self.block1 = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, out_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(out_channels),
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.residual_conv = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        time_emb_proj = self.time_mlp(time_emb)
        h = h + time_emb_proj.unsqueeze(1)  # Broadcast over sequence length
        h = self.block2(h)
        return h + self.residual_conv(x)


class ETDiffModel(nn.Module):
    """
    ETDiff: Denoising diffusion model for mixed-type EHR time series.
    Enhanced version with improved capacity and conditioning for FairDiff-EHR.
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int = 256,  # INCREASED from 128
                 num_layers: int = 6,    # INCREASED from 4
                 time_emb_dim: int = 128,  # INCREASED from 64
                 max_seq_len: int = 100,
                 conditional: bool = False,
                 num_conditions: int = 2,
                 dropout: float = 0.1):
        """
        Initialize ETDiff model with enhanced capacity.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension (increased to 256 for 167 features)
            num_layers: Number of residual layers (increased to 6)
            time_emb_dim: Time embedding dimension (increased to 128)
            max_seq_len: Maximum sequence length
            conditional: Whether to use conditional generation
            num_conditions: Number of condition classes (e.g., 2 for mortality: 0/1)
            dropout: Dropout rate
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.time_emb_dim = time_emb_dim
        self.conditional = conditional
        self.num_conditions = num_conditions
        
        # Time embedding with larger dimension
        self.time_embedding = SinusoidalPositionEmbeddings(time_emb_dim)
        
        # IMPROVED: Much stronger conditional embedding
        if self.conditional:
            # Multi-layer conditional embedding with skip connection
            self.condition_embedding = nn.Sequential(
                nn.Embedding(num_conditions, time_emb_dim),
                nn.Linear(time_emb_dim, time_emb_dim * 2),
                nn.LayerNorm(time_emb_dim * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(time_emb_dim * 2, time_emb_dim),
                nn.LayerNorm(time_emb_dim),
                nn.ReLU()
            )
            # Combine time and condition embeddings
            self.combined_emb_dim = time_emb_dim * 2
            
            # Additional condition projection for direct feature modulation
            self.condition_scale = nn.Linear(time_emb_dim, hidden_dim)
            self.condition_shift = nn.Linear(time_emb_dim, hidden_dim)
        else:
            self.combined_emb_dim = time_emb_dim
        
        # IMPROVED: Larger input projection with normalization
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # IMPROVED: More residual blocks with better architecture
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, hidden_dim, self.combined_emb_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # IMPROVED: Output projection with normalization
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
        # Learnable positional encoding with better initialization
        self.pos_encoding = nn.Parameter(torch.randn(max_seq_len, hidden_dim) * 0.02)
        
    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, conditions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of ETDiff model with improved conditioning.
        
        Args:
            x: Input tensor (B, T, F) where B=batch, T=time, F=features
            timesteps: Diffusion timesteps (B,)
            conditions: Condition labels (B,) for conditional generation (e.g., mortality labels)
            
        Returns:
            Predicted noise (B, T, F)
        """
        batch_size, seq_len, _ = x.shape
        
        # Time embedding
        time_emb = self.time_embedding(timesteps)  # (B, time_emb_dim)
        
        # Conditional embedding with feature modulation
        if self.conditional and conditions is not None:
            cond_emb = self.condition_embedding(conditions)  # (B, time_emb_dim)
            # Combine time and condition embeddings
            combined_emb = torch.cat([time_emb, cond_emb], dim=-1)  # (B, time_emb_dim * 2)
            
            # Compute scale and shift for conditional feature modulation
            scale = self.condition_scale(cond_emb).unsqueeze(1)  # (B, 1, hidden_dim)
            shift = self.condition_shift(cond_emb).unsqueeze(1)  # (B, 1, hidden_dim)
        else:
            combined_emb = time_emb
            scale = None
            shift = None
        
        # Input projection
        h = self.input_proj(x)  # (B, T, hidden_dim)
        
        # Add positional encoding
        if seq_len <= len(self.pos_encoding):
            h = h + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # Apply conditional feature modulation if available
        if scale is not None and shift is not None:
            h = h * (1 + scale) + shift
        
        # Residual blocks
        for block in self.blocks:
            h = block(h, combined_emb)
        
        # Output projection
        output = self.output_proj(h)  # (B, T, input_dim)
        
        return output


class DiffusionScheduler:
    """
    Diffusion noise scheduler for training and sampling.
    Implements cosine beta schedule (better than linear for EHR data).
    """
    
    def __init__(self,
                 num_timesteps: int = 1000,
                 beta_schedule: str = 'cosine',  # CHANGED: cosine is better
                 beta_start: float = 1e-4,
                 beta_end: float = 0.02):
        """
        Initialize diffusion scheduler with improved schedule.
        
        Args:
            num_timesteps: Number of diffusion timesteps
            beta_schedule: 'linear' or 'cosine' (cosine recommended)
            beta_start: Starting beta value (for linear schedule)
            beta_end: Ending beta value (for linear schedule)
        """
        self.num_timesteps = num_timesteps
        self.beta_schedule = beta_schedule
        
        # IMPROVED: Cosine beta schedule (better for complex data)
        if beta_schedule == 'cosine':
            self.betas = self._cosine_beta_schedule(num_timesteps)
        else:
            # Linear beta schedule (original)
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
    
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """
        Cosine schedule as proposed in https://arxiv.org/abs/2102.09672
        Better for preserving information in early timesteps.
        """
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
        
    def add_noise(self, x_start: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Add noise to clean samples according to diffusion schedule.
        
        Args:
            x_start: Clean samples (B, T, F)
            noise: Noise to add (B, T, F)
            timesteps: Timesteps (B,)
            
        Returns:
            Noisy samples (B, T, F)
        """
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[timesteps]
        
        # Reshape for broadcasting
        sqrt_alphas_cumprod_t = sqrt_alphas_cumprod_t.view(-1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod_t.view(-1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def sample_timesteps(self, batch_size: int, device: str) -> torch.Tensor:
        """
        Sample random timesteps for training.
        
        Args:
            batch_size: Batch size
            device: Device for tensor
            
        Returns:
            Random timesteps (B,)
        """
        return torch.randint(0, self.num_timesteps, (batch_size,), device=device)
    
    def denoise_step(self,
                     model_output: torch.Tensor,
                     timestep: int,
                     sample: torch.Tensor) -> torch.Tensor:
        """
        Perform one denoising step during sampling with improved stability.
        
        Args:
            model_output: Model prediction (B, T, F)
            timestep: Current timestep
            sample: Current noisy sample (B, T, F)
            
        Returns:
            Denoised sample (B, T, F)
        """
        t = timestep
        
        # Get coefficients
        alpha_t = self.alphas[t]
        alpha_cumprod_t = self.alphas_cumprod[t]
        beta_t = self.betas[t]
        
        # IMPROVED: Less aggressive clamping
        model_output = torch.clamp(model_output, -5.0, 5.0)  # Changed from -10, 10
        
        # Predict x_0 with numerical stability
        sqrt_alpha_cumprod_t = torch.sqrt(alpha_cumprod_t + 1e-8)
        sqrt_one_minus_alpha_cumprod_t = torch.sqrt(1 - alpha_cumprod_t + 1e-8)
        
        # IMPROVED: Better prediction formula
        pred_original_sample = (sample - sqrt_one_minus_alpha_cumprod_t * model_output) / sqrt_alpha_cumprod_t
        
        # IMPROVED: Less aggressive clamping to preserve information
        pred_original_sample = torch.clamp(pred_original_sample, -10.0, 10.0)  # Changed from -50, 50
        
        # Compute previous sample mean with stability
        if t > 0:
            # Use DDPM formula
            alpha_cumprod_prev = self.alphas_cumprod_prev[t]
            
            # Compute coefficients
            pred_sample_direction = torch.sqrt(1 - alpha_cumprod_prev - self.posterior_variance[t]) * model_output
            pred_prev_sample = torch.sqrt(alpha_cumprod_prev) * pred_original_sample + pred_sample_direction
            
            # Add noise
            noise = torch.randn_like(sample)
            posterior_variance_t = torch.clamp(self.posterior_variance[t], min=1e-8)
            pred_prev_sample = pred_prev_sample + torch.sqrt(posterior_variance_t) * noise
        else:
            # Final step: no noise
            pred_prev_sample = pred_original_sample
        
        # IMPROVED: Less aggressive final clamp
        pred_prev_sample = torch.clamp(pred_prev_sample, -20.0, 20.0)  # Changed from -100, 100
        
        # Check for NaNs and replace with zeros if found
        pred_prev_sample = torch.where(torch.isnan(pred_prev_sample), 
                                     torch.zeros_like(pred_prev_sample), 
                                     pred_prev_sample)
            
        return pred_prev_sample


class ETDiffPipeline:
    """Complete pipeline for training and sampling with ETDiff."""
    
    def __init__(self,
                 model: ETDiffModel,
                 scheduler: DiffusionScheduler,
                 device: str = 'cpu'):
        """
        Initialize ETDiff pipeline.
        
        Args:
            model: ETDiff model
            scheduler: Diffusion scheduler
            device: Device for computations
        """
        self.model = model.to(device)
        self.scheduler = scheduler
        self.device = device
        
        # Move scheduler tensors to device
        for attr_name in ['betas', 'alphas', 'alphas_cumprod', 'alphas_cumprod_prev',
                         'sqrt_alphas_cumprod', 'sqrt_one_minus_alphas_cumprod', 'posterior_variance']:
            setattr(self.scheduler, attr_name, getattr(self.scheduler, attr_name).to(device))
    
    def training_step(self, clean_samples: torch.Tensor, conditions: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Perform one training step.
        
        Args:
            clean_samples: Clean EHR samples (B, T, F)
            conditions: Condition labels (B,) for conditional training
            
        Returns:
            Tuple of (predicted_noise, true_noise, timesteps)
        """
        batch_size = clean_samples.shape[0]
        
        # Sample noise and timesteps
        noise = torch.randn_like(clean_samples)
        timesteps = self.scheduler.sample_timesteps(batch_size, self.device)
        
        # Add noise to samples
        noisy_samples = self.scheduler.add_noise(clean_samples, noise, timesteps)
        
        # Predict noise (with optional conditioning)
        predicted_noise = self.model(noisy_samples, timesteps, conditions)
        
        return predicted_noise, noise, timesteps
    
    def sample(self, 
               shape: Tuple[int, int, int],
               num_inference_steps: Optional[int] = None,
               conditions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Generate samples using DDPM sampling.
        
        Args:
            shape: Shape of samples to generate (B, T, F)
            num_inference_steps: Number of denoising steps (default: all timesteps)
            conditions: Condition labels (B,) for conditional generation
            
        Returns:
            Generated samples (B, T, F)
        """
        if num_inference_steps is None:
            num_inference_steps = self.scheduler.num_timesteps
            
        # Start from pure noise
        sample = torch.randn(shape, device=self.device)
        
        # Denoising loop
        timesteps = torch.linspace(self.scheduler.num_timesteps - 1, 0, num_inference_steps, dtype=torch.long)
        
        for t in timesteps:
            # Predict noise
            with torch.no_grad():
                timestep_batch = torch.full((shape[0],), t, device=self.device, dtype=torch.long)
                model_output = self.model(sample, timestep_batch, conditions)
            
            # Denoise
            sample = self.scheduler.denoise_step(model_output, t.item(), sample)
            
        return sample