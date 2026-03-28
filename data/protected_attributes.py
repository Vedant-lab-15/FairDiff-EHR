"""
Protected Attribute Handler for FairDiff-EHR
Handles demographic data and computes fairness weights for MIMIC-IV EHR data.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import LabelEncoder


class ProtectedAttributeHandler:
    """Handles protected attributes and computes fairness weights."""
    
    def __init__(self, protected_attr: str = 'gender'):
        """
        Initialize protected attribute handler.
        
        Args:
            protected_attr: Name of protected attribute ('gender', 'age_group', 'ethnicity')
        """
        self.protected_attr = protected_attr
        self.label_encoder = LabelEncoder()
        self.group_weights = None
        self.fitted = False
        
    def fit(self, protected_values: np.ndarray) -> 'ProtectedAttributeHandler':
        """
        Fit the handler on protected attribute values.
        
        Args:
            protected_values: Array of protected attribute values
            
        Returns:
            self
        """
        # Encode protected attributes to integers
        self.encoded_values = self.label_encoder.fit_transform(protected_values)
        
        # Compute group frequencies for reweighting
        unique_groups, group_counts = np.unique(self.encoded_values, return_counts=True)
        total_samples = len(protected_values)
        
        # Inverse frequency weighting
        self.group_weights = {}
        for group, count in zip(unique_groups, group_counts):
            self.group_weights[group] = total_samples / (len(unique_groups) * count)
            
        self.fitted = True
        return self
    
    def get_sample_weights(self, protected_values: np.ndarray) -> np.ndarray:
        """
        Get sample weights for fairness reweighting.
        
        Args:
            protected_values: Array of protected attribute values for batch
            
        Returns:
            Array of sample weights
        """
        if not self.fitted:
            raise ValueError("Handler must be fitted before getting weights")
            
        encoded_values = self.label_encoder.transform(protected_values)
        weights = np.array([self.group_weights[val] for val in encoded_values])
        return weights
    
    def get_group_masks(self, protected_values: np.ndarray) -> Dict[int, np.ndarray]:
        """
        Get boolean masks for each protected group.
        
        Args:
            protected_values: Array of protected attribute values
            
        Returns:
            Dictionary mapping group indices to boolean masks
        """
        if not self.fitted:
            raise ValueError("Handler must be fitted before getting masks")
            
        encoded_values = self.label_encoder.transform(protected_values)
        masks = {}
        
        for group in self.group_weights.keys():
            masks[group] = (encoded_values == group)
            
        return masks
    
    def get_binary_mask(self, protected_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get binary masks for fairness computation (assumes binary protected attribute).
        
        Args:
            protected_values: Array of protected attribute values
            
        Returns:
            Tuple of (group_0_mask, group_1_mask)
        """
        masks = self.get_group_masks(protected_values)
        groups = list(masks.keys())
        
        if len(groups) != 2:
            raise ValueError(f"Binary mask requires exactly 2 groups, got {len(groups)}")
            
        return masks[groups[0]], masks[groups[1]]


def preprocess_mimic_demographics(demographics_df) -> Dict[str, np.ndarray]:
    """
    Preprocess MIMIC-IV demographics for protected attributes.
    
    Args:
        demographics_df: DataFrame with columns ['gender', 'anchor_age', 'ethnicity']
        
    Returns:
        Dictionary of processed protected attributes
    """
    processed = {}
    
    # Gender: M/F -> 0/1
    if 'gender' in demographics_df.columns:
        processed['gender'] = (demographics_df['gender'] == 'F').astype(int)
    
    # Age groups: <65, >=65
    if 'anchor_age' in demographics_df.columns:
        processed['age_group'] = (demographics_df['anchor_age'] >= 65).astype(int)
    
    # Ethnicity: simplified to White/Non-White
    if 'ethnicity' in demographics_df.columns:
        ethnicity_white = demographics_df['ethnicity'].str.contains('WHITE', case=False, na=False)
        processed['ethnicity'] = (~ethnicity_white).astype(int)  # 1 for non-white
    
    return processed


class FairDataLoader:
    """Data loader that handles protected attributes and fairness weights."""
    
    def __init__(self, 
                 data: np.ndarray,
                 demographics: Dict[str, np.ndarray],
                 protected_attr: str = 'gender',
                 batch_size: int = 64,
                 shuffle: bool = True,
                 use_reweighting: bool = True):
        """
        Initialize fair data loader.
        
        Args:
            data: Main EHR data array
            demographics: Dictionary of demographic arrays
            protected_attr: Protected attribute to use for fairness
            batch_size: Batch size
            shuffle: Whether to shuffle data
            use_reweighting: Whether to compute sample weights
        """
        self.data = data
        self.demographics = demographics
        self.protected_attr = protected_attr
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.use_reweighting = use_reweighting
        
        # Initialize protected attribute handler
        self.attr_handler = ProtectedAttributeHandler(protected_attr)
        if protected_attr in demographics:
            self.attr_handler.fit(demographics[protected_attr])
        
        self.n_samples = len(data)
        self.indices = np.arange(self.n_samples)
        
    def __len__(self):
        return (self.n_samples + self.batch_size - 1) // self.batch_size
    
    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)
            
        for i in range(0, self.n_samples, self.batch_size):
            batch_indices = self.indices[i:i + self.batch_size]
            
            # Get batch data
            batch_data = self.data[batch_indices]
            batch_demographics = {
                key: values[batch_indices] 
                for key, values in self.demographics.items()
            }
            
            # Compute sample weights if using reweighting
            sample_weights = None
            if self.use_reweighting and self.protected_attr in batch_demographics:
                sample_weights = self.attr_handler.get_sample_weights(
                    batch_demographics[self.protected_attr]
                )
            
            yield {
                'data': torch.FloatTensor(batch_data),
                'demographics': {k: torch.LongTensor(v) for k, v in batch_demographics.items()},
                'sample_weights': torch.FloatTensor(sample_weights) if sample_weights is not None else None,
                'protected_values': batch_demographics.get(self.protected_attr)
            }