"""
Comprehensive Evaluation for FairDiff-EHR
Focus on statistical fidelity, fairness in feature space, and privacy metrics.
Replaces TSTR-only evaluation with paper-ready metrics.
"""

import argparse
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Statistical tests and metrics
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Plotting
import matplotlib.pyplot as plt
import seaborn as sns

# Fairness metrics
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference

# Try to import additional packages
try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    import xgboost as xgb
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Comprehensive evaluation of synthetic EHR data')
    
    parser.add_argument('--synthetic_path', type=str, required=True,
                       help='Path to synthetic data (.npz)')
    parser.add_argument('--real_train_path', type=str, required=True,
                       help='Path to real training data (.npz)')
    parser.add_argument('--real_test_path', type=str, required=True,
                       help='Path to real test data (.npz)')
    parser.add_argument('--baseline_path', type=str, default=None,
                       help='Path to baseline synthetic data for comparison (.npz)')
    
    parser.add_argument('--protected_attr', type=str, default='gender',
                       choices=['gender', 'age_group', 'ethnicity'],
                       help='Protected attribute for fairness evaluation')
    
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Directory to save results')
    parser.add_argument('--method_name', type=str, default='FairDiff',
                       help='Method name for results')
    
    parser.add_argument('--enable_tstr', action='store_true',
                       help='Enable TSTR evaluation (with k-NN label mapping)')
    parser.add_argument('--enable_privacy', action='store_true',
                       help='Enable privacy evaluation (MIA)')
    
    return parser.parse_args()


def load_ehr_data(data_path: str) -> Dict[str, np.ndarray]:
    """Load EHR data from .npz file."""
    data = np.load(data_path)
    result = {}
    for key in data.files:
        result[key] = data[key]
    return result


def compute_statistical_fidelity(real_data: np.ndarray, 
                                synthetic_data: np.ndarray) -> Dict[str, float]:
    """
    Compute statistical fidelity metrics between real and synthetic data.
    
    Args:
        real_data: Real EHR data (N, T, F) or (N, F)
        synthetic_data: Synthetic EHR data (N, T, F) or (N, F)
        
    Returns:
        Dictionary of fidelity metrics
    """
    # Flatten temporal dimension if present
    if len(real_data.shape) == 3:
        real_flat = real_data.mean(axis=1)  # (N, F)
        synthetic_flat = synthetic_data.mean(axis=1)  # (N, F)
    else:
        real_flat = real_data
        synthetic_flat = synthetic_data
    
    metrics = {}
    
    # 1. Jensen-Shannon Divergence for each feature
    js_divergences = []
    for i in range(real_flat.shape[1]):
        real_feature = real_flat[:, i]
        synthetic_feature = synthetic_flat[:, i]
        
        # Create histograms
        bins = np.linspace(
            min(real_feature.min(), synthetic_feature.min()),
            max(real_feature.max(), synthetic_feature.max()),
            50
        )
        
        real_hist, _ = np.histogram(real_feature, bins=bins, density=True)
        synthetic_hist, _ = np.histogram(synthetic_feature, bins=bins, density=True)
        
        # Normalize to probabilities
        real_hist = real_hist / real_hist.sum()
        synthetic_hist = synthetic_hist / synthetic_hist.sum()
        
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        real_hist = real_hist + epsilon
        synthetic_hist = synthetic_hist + epsilon
        
        # Compute JS divergence
        js_div = jensenshannon(real_hist, synthetic_hist)
        js_divergences.append(js_div)
    
    metrics['js_divergence_mean'] = np.mean(js_divergences)
    metrics['js_divergence_std'] = np.std(js_divergences)
    
    # 2. Kolmogorov-Smirnov test for each feature
    ks_statistics = []
    ks_pvalues = []
    for i in range(real_flat.shape[1]):
        ks_stat, ks_pval = stats.ks_2samp(real_flat[:, i], synthetic_flat[:, i])
        ks_statistics.append(ks_stat)
        ks_pvalues.append(ks_pval)
    
    metrics['ks_statistic_mean'] = np.mean(ks_statistics)
    metrics['ks_statistic_std'] = np.std(ks_statistics)
    metrics['ks_pvalue_mean'] = np.mean(ks_pvalues)
    
    # 3. Correlation matrix similarity
    real_corr = np.corrcoef(real_flat.T)
    synthetic_corr = np.corrcoef(synthetic_flat.T)
    
    # Handle NaN values in correlation matrices
    real_corr = np.nan_to_num(real_corr, nan=0.0)
    synthetic_corr = np.nan_to_num(synthetic_corr, nan=0.0)
    
    # Frobenius norm of difference
    corr_diff = np.linalg.norm(real_corr - synthetic_corr, 'fro')
    metrics['correlation_frobenius_norm'] = corr_diff
    
    # Correlation between correlation matrices
    real_corr_flat = real_corr[np.triu_indices_from(real_corr, k=1)]
    synthetic_corr_flat = synthetic_corr[np.triu_indices_from(synthetic_corr, k=1)]
    
    if len(real_corr_flat) > 0:
        corr_correlation = np.corrcoef(real_corr_flat, synthetic_corr_flat)[0, 1]
        metrics['correlation_similarity'] = np.nan_to_num(corr_correlation, nan=0.0)
    else:
        metrics['correlation_similarity'] = 0.0
    
    # 4. Mean and standard deviation differences
    real_means = np.mean(real_flat, axis=0)
    synthetic_means = np.mean(synthetic_flat, axis=0)
    real_stds = np.std(real_flat, axis=0)
    synthetic_stds = np.std(synthetic_flat, axis=0)
    
    metrics['mean_absolute_error'] = np.mean(np.abs(real_means - synthetic_means))
    metrics['std_absolute_error'] = np.mean(np.abs(real_stds - synthetic_stds))
    
    return metrics


def compute_fairness_metrics(real_data: Dict[str, np.ndarray],
                           synthetic_data: Dict[str, np.ndarray],
                           protected_attr: str) -> Dict[str, float]:
    """
    Compute fairness metrics in feature space.
    
    Args:
        real_data: Real data dictionary
        synthetic_data: Synthetic data dictionary
        protected_attr: Protected attribute name
        
    Returns:
        Dictionary of fairness metrics
    """
    metrics = {}
    
    if protected_attr not in real_data or protected_attr not in synthetic_data:
        print(f"Warning: Protected attribute '{protected_attr}' not found in data")
        return metrics
    
    # Get protected attribute values
    real_protected = real_data[protected_attr]
    synthetic_protected = synthetic_data[protected_attr]
    
    # Get EHR features
    real_features = real_data.get('data', real_data.get('ehr_data'))
    synthetic_features = synthetic_data.get('data', synthetic_data.get('ehr_data'))
    
    if real_features is None or synthetic_features is None:
        print("Warning: EHR features not found in data")
        return metrics
    
    # Flatten temporal dimension if present
    if len(real_features.shape) == 3:
        real_features = real_features.mean(axis=1)
        synthetic_features = synthetic_features.mean(axis=1)
    
    # 1. Demographic balance
    real_balance = np.bincount(real_protected) / len(real_protected)
    synthetic_balance = np.bincount(synthetic_protected) / len(synthetic_protected)
    
    # Ensure same length
    max_len = max(len(real_balance), len(synthetic_balance))
    real_balance = np.pad(real_balance, (0, max_len - len(real_balance)))
    synthetic_balance = np.pad(synthetic_balance, (0, max_len - len(synthetic_balance)))
    
    metrics['demographic_balance_diff'] = np.mean(np.abs(real_balance - synthetic_balance))
    
    # 2. Feature correlation with protected attribute
    real_correlations = []
    synthetic_correlations = []
    
    for i in range(real_features.shape[1]):
        # Real data correlation
        real_corr = np.corrcoef(real_features[:, i], real_protected)[0, 1]
        real_correlations.append(np.nan_to_num(real_corr, nan=0.0))
        
        # Synthetic data correlation
        synthetic_corr = np.corrcoef(synthetic_features[:, i], synthetic_protected)[0, 1]
        synthetic_correlations.append(np.nan_to_num(synthetic_corr, nan=0.0))
    
    real_correlations = np.array(real_correlations)
    synthetic_correlations = np.array(synthetic_correlations)
    
    metrics['feature_correlation_diff'] = np.mean(np.abs(real_correlations - synthetic_correlations))
    metrics['feature_correlation_mae'] = np.mean(np.abs(real_correlations - synthetic_correlations))
    
    # 3. Group-wise feature statistics
    unique_groups = np.unique(real_protected)
    group_stat_diffs = []
    
    for group in unique_groups:
        if group < len(np.unique(synthetic_protected)):
            real_group_mask = real_protected == group
            synthetic_group_mask = synthetic_protected == group
            
            if np.sum(real_group_mask) > 0 and np.sum(synthetic_group_mask) > 0:
                real_group_features = real_features[real_group_mask]
                synthetic_group_features = synthetic_features[synthetic_group_mask]
                
                real_group_mean = np.mean(real_group_features, axis=0)
                synthetic_group_mean = np.mean(synthetic_group_features, axis=0)
                
                group_diff = np.mean(np.abs(real_group_mean - synthetic_group_mean))
                group_stat_diffs.append(group_diff)
    
    if group_stat_diffs:
        metrics['group_statistics_diff'] = np.mean(group_stat_diffs)
    
    return metrics


def knn_label_mapping(synthetic_features: np.ndarray,
                     real_features: np.ndarray,
                     real_labels: np.ndarray,
                     k: int = 5) -> np.ndarray:
    """
    Map synthetic features to real labels using k-NN.
    
    Args:
        synthetic_features: Synthetic feature matrix (N, F)
        real_features: Real feature matrix (M, F)
        real_labels: Real labels (M,)
        k: Number of nearest neighbors
        
    Returns:
        Mapped labels for synthetic data (N,)
    """
    # Standardize features
    scaler = StandardScaler()
    real_features_scaled = scaler.fit_transform(real_features)
    synthetic_features_scaled = scaler.transform(synthetic_features)
    
    # Fit k-NN
    knn = NearestNeighbors(n_neighbors=k, metric='euclidean')
    knn.fit(real_features_scaled)
    
    # Find nearest neighbors for synthetic data
    distances, indices = knn.kneighbors(synthetic_features_scaled)
    
    # Map labels (majority vote)
    mapped_labels = []
    for neighbor_indices in indices:
        neighbor_labels = real_labels[neighbor_indices]
        # Majority vote
        unique_labels, counts = np.unique(neighbor_labels, return_counts=True)
        majority_label = unique_labels[np.argmax(counts)]
        mapped_labels.append(majority_label)
    
    return np.array(mapped_labels)


def compute_tstr_metrics(synthetic_data: Dict[str, np.ndarray],
                        real_train_data: Dict[str, np.ndarray],
                        real_test_data: Dict[str, np.ndarray],
                        protected_attr: str) -> Dict[str, float]:
    """
    Compute TSTR metrics with k-NN label mapping.
    
    Args:
        synthetic_data: Synthetic data dictionary
        real_train_data: Real training data dictionary
        real_test_data: Real test data dictionary
        protected_attr: Protected attribute name
        
    Returns:
        Dictionary of TSTR metrics
    """
    if not SKLEARN_AVAILABLE:
        print("Warning: sklearn not available, skipping TSTR evaluation")
        return {}
    
    metrics = {}
    
    # Get features and labels
    synthetic_features = synthetic_data.get('data', synthetic_data.get('ehr_data'))
    real_train_features = real_train_data.get('data', real_train_data.get('ehr_data'))
    real_test_features = real_test_data.get('data', real_test_data.get('ehr_data'))
    
    if any(x is None for x in [synthetic_features, real_train_features, real_test_features]):
        print("Warning: Required features not found for TSTR evaluation")
        return metrics
    
    # Flatten temporal dimension
    if len(synthetic_features.shape) == 3:
        synthetic_features = synthetic_features.mean(axis=1)
        real_train_features = real_train_features.mean(axis=1)
        real_test_features = real_test_features.mean(axis=1)
    
    # Get real mortality labels
    if 'mortality' not in real_train_data or 'mortality' not in real_test_data:
        print("Warning: Mortality labels not found for TSTR evaluation")
        return metrics
    
    real_train_labels = real_train_data['mortality']
    real_test_labels = real_test_data['mortality']
    
    # Map synthetic features to real labels using k-NN
    print("Mapping synthetic features to real labels using k-NN...")
    synthetic_labels = knn_label_mapping(
        synthetic_features, real_train_features, real_train_labels, k=5
    )
    
    print(f"Synthetic label distribution: {np.bincount(synthetic_labels)}")
    
    # Train XGBoost on synthetic data with mapped labels
    try:
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        # Handle class imbalance
        unique_labels, counts = np.unique(synthetic_labels, return_counts=True)
        if len(unique_labels) > 1:
            scale_pos_weight = counts[0] / counts[1] if len(counts) > 1 else 1
            model.set_params(scale_pos_weight=scale_pos_weight)
        
        model.fit(synthetic_features, synthetic_labels)
        
        # Evaluate on real test data
        y_pred = model.predict(real_test_features)
        y_pred_proba = model.predict_proba(real_test_features)[:, 1] if len(unique_labels) > 1 else np.zeros(len(real_test_features))
        
        # Compute metrics
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
        
        metrics['tstr_accuracy'] = accuracy_score(real_test_labels, y_pred)
        metrics['tstr_f1_score'] = f1_score(real_test_labels, y_pred, average='binary', zero_division=0)
        metrics['tstr_precision'] = precision_score(real_test_labels, y_pred, average='binary', zero_division=0)
        metrics['tstr_recall'] = recall_score(real_test_labels, y_pred, average='binary', zero_division=0)
        
        if len(np.unique(real_test_labels)) > 1:
            metrics['tstr_auc'] = roc_auc_score(real_test_labels, y_pred_proba)
        else:
            metrics['tstr_auc'] = 0.5
        
        # Fairness metrics
        if protected_attr in real_test_data:
            protected_test = real_test_data[protected_attr]
            try:
                metrics['tstr_demographic_parity_diff'] = demographic_parity_difference(
                    real_test_labels, y_pred, sensitive_features=protected_test
                )
                metrics['tstr_equalized_odds_diff'] = equalized_odds_difference(
                    real_test_labels, y_pred, sensitive_features=protected_test
                )
            except Exception as e:
                print(f"Warning: Could not compute fairness metrics: {e}")
                metrics['tstr_demographic_parity_diff'] = 0.0
                metrics['tstr_equalized_odds_diff'] = 0.0
        
        print(f"TSTR Results: Accuracy={metrics['tstr_accuracy']:.3f}, F1={metrics['tstr_f1_score']:.3f}, AUC={metrics['tstr_auc']:.3f}")
        
    except Exception as e:
        print(f"Warning: TSTR evaluation failed: {e}")
        return {}
    
    return metrics


def compute_privacy_metrics(synthetic_data: Dict[str, np.ndarray],
                          real_data: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Compute basic privacy metrics (simplified MIA).
    
    Args:
        synthetic_data: Synthetic data dictionary
        real_data: Real data dictionary
        
    Returns:
        Dictionary of privacy metrics
    """
    if not SKLEARN_AVAILABLE:
        print("Warning: sklearn not available, skipping privacy evaluation")
        return {}
    
    metrics = {}
    
    # Get features
    synthetic_features = synthetic_data.get('data', synthetic_data.get('ehr_data'))
    real_features = real_data.get('data', real_data.get('ehr_data'))
    
    if synthetic_features is None or real_features is None:
        print("Warning: Features not found for privacy evaluation")
        return metrics
    
    # Flatten temporal dimension
    if len(synthetic_features.shape) == 3:
        synthetic_features = synthetic_features.mean(axis=1)
        real_features = real_features.mean(axis=1)
    
    try:
        # Simple membership inference attack
        # Train a classifier to distinguish real from synthetic data
        
        # Create labels (0 = synthetic, 1 = real)
        synthetic_labels = np.zeros(len(synthetic_features))
        real_labels = np.ones(len(real_features))
        
        # Combine data
        all_features = np.vstack([synthetic_features, real_features])
        all_labels = np.hstack([synthetic_labels, real_labels])
        
        # Split for MIA evaluation
        X_train, X_test, y_train, y_test = train_test_split(
            all_features, all_labels, test_size=0.3, random_state=42, stratify=all_labels
        )
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        classifier.fit(X_train, y_train)
        
        # Evaluate
        y_pred_proba = classifier.predict_proba(X_test)[:, 1]
        
        from sklearn.metrics import roc_auc_score
        mia_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Privacy score (lower is better, 0.5 is perfect privacy)
        privacy_score = abs(mia_auc - 0.5)
        
        metrics['mia_auc'] = mia_auc
        metrics['privacy_score'] = privacy_score
        
        print(f"Privacy Results: MIA AUC={mia_auc:.3f}, Privacy Score={privacy_score:.3f}")
        
    except Exception as e:
        print(f"Warning: Privacy evaluation failed: {e}")
        return {}
    
    return metrics


def create_visualization_plots(real_data: Dict[str, np.ndarray],
                             synthetic_data: Dict[str, np.ndarray],
                             protected_attr: str,
                             output_dir: Path,
                             method_name: str):
    """Create visualization plots for the evaluation."""
    
    # Get features
    real_features = real_data.get('data', real_data.get('ehr_data'))
    synthetic_features = synthetic_data.get('data', synthetic_data.get('ehr_data'))
    
    if real_features is None or synthetic_features is None:
        print("Warning: Features not found for visualization")
        return
    
    # Flatten temporal dimension
    if len(real_features.shape) == 3:
        real_features = real_features.mean(axis=1)
        synthetic_features = synthetic_features.mean(axis=1)
    
    # Create plots directory
    plots_dir = output_dir / 'plots'
    plots_dir.mkdir(exist_ok=True)
    
    # 1. Demographic distribution comparison
    if protected_attr in real_data and protected_attr in synthetic_data:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Real data
        real_protected = real_data[protected_attr]
        unique_vals, real_counts = np.unique(real_protected, return_counts=True)
        axes[0].bar(unique_vals, real_counts / len(real_protected), alpha=0.7, label='Real')
        axes[0].set_title('Real Data Demographics')
        axes[0].set_xlabel(protected_attr.title())
        axes[0].set_ylabel('Proportion')
        
        # Synthetic data
        synthetic_protected = synthetic_data[protected_attr]
        unique_vals, synthetic_counts = np.unique(synthetic_protected, return_counts=True)
        axes[1].bar(unique_vals, synthetic_counts / len(synthetic_protected), alpha=0.7, label='Synthetic', color='orange')
        axes[1].set_title(f'{method_name} Demographics')
        axes[1].set_xlabel(protected_attr.title())
        axes[1].set_ylabel('Proportion')
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'demographics_comparison_{method_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. Feature distribution comparison (first 6 features)
    n_features_to_plot = min(6, real_features.shape[1])
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i in range(n_features_to_plot):
        axes[i].hist(real_features[:, i], bins=30, alpha=0.7, label='Real', density=True)
        axes[i].hist(synthetic_features[:, i], bins=30, alpha=0.7, label=method_name, density=True)
        axes[i].set_title(f'Feature {i+1}')
        axes[i].legend()
    
    plt.tight_layout()
    plt.savefig(plots_dir / f'feature_distributions_{method_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. PCA visualization
    try:
        # Combine data for PCA
        combined_features = np.vstack([real_features, synthetic_features])
        labels = ['Real'] * len(real_features) + [method_name] * len(synthetic_features)
        
        # Apply PCA
        pca = PCA(n_components=2)
        pca_features = pca.fit_transform(combined_features)
        
        # Plot
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        real_pca = pca_features[:len(real_features)]
        synthetic_pca = pca_features[len(real_features):]
        
        ax.scatter(real_pca[:, 0], real_pca[:, 1], alpha=0.6, label='Real', s=20)
        ax.scatter(synthetic_pca[:, 0], synthetic_pca[:, 1], alpha=0.6, label=method_name, s=20)
        
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        ax.set_title('PCA Visualization: Real vs Synthetic Data')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'pca_comparison_{method_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"Warning: PCA visualization failed: {e}")


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("="*60)
    print("COMPREHENSIVE FAIRDIFF-EHR EVALUATION")
    print("="*60)
    
    # Load data
    print("Loading data...")
    synthetic_data = load_ehr_data(args.synthetic_path)
    real_train_data = load_ehr_data(args.real_train_path)
    real_test_data = load_ehr_data(args.real_test_path)
    
    baseline_data = None
    if args.baseline_path:
        baseline_data = load_ehr_data(args.baseline_path)
    
    print(f"Synthetic data shape: {synthetic_data.get('data', synthetic_data.get('ehr_data')).shape}")
    print(f"Real train data shape: {real_train_data.get('data', real_train_data.get('ehr_data')).shape}")
    print(f"Real test data shape: {real_test_data.get('data', real_test_data.get('ehr_data')).shape}")
    
    # Combine real data for comparison
    real_combined_features = np.vstack([
        real_train_data.get('data', real_train_data.get('ehr_data')),
        real_test_data.get('data', real_test_data.get('ehr_data'))
    ])
    
    real_combined_data = {
        'data': real_combined_features,
        'ehr_data': real_combined_features
    }
    
    # Combine demographics
    for key in real_train_data.keys():
        if key not in ['data', 'ehr_data']:
            real_combined_data[key] = np.hstack([
                real_train_data[key], real_test_data[key]
            ])
    
    results = {
        'method_name': args.method_name,
        'evaluation_config': {
            'synthetic_path': args.synthetic_path,
            'real_train_path': args.real_train_path,
            'real_test_path': args.real_test_path,
            'protected_attr': args.protected_attr,
            'enable_tstr': args.enable_tstr,
            'enable_privacy': args.enable_privacy
        }
    }
    
    # 1. Statistical Fidelity Metrics
    print("\n1. Computing Statistical Fidelity Metrics...")
    fidelity_metrics = compute_statistical_fidelity(
        real_combined_data.get('data', real_combined_data.get('ehr_data')),
        synthetic_data.get('data', synthetic_data.get('ehr_data'))
    )
    results['statistical_fidelity'] = fidelity_metrics
    
    print("Statistical Fidelity Results:")
    for key, value in fidelity_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # 2. Fairness Metrics
    print("\n2. Computing Fairness Metrics...")
    fairness_metrics = compute_fairness_metrics(
        real_combined_data, synthetic_data, args.protected_attr
    )
    results['fairness'] = fairness_metrics
    
    print("Fairness Results:")
    for key, value in fairness_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # 3. TSTR Evaluation (optional)
    if args.enable_tstr:
        print("\n3. Computing TSTR Metrics...")
        tstr_metrics = compute_tstr_metrics(
            synthetic_data, real_train_data, real_test_data, args.protected_attr
        )
        results['tstr'] = tstr_metrics
    
    # 4. Privacy Evaluation (optional)
    if args.enable_privacy:
        print("\n4. Computing Privacy Metrics...")
        privacy_metrics = compute_privacy_metrics(synthetic_data, real_combined_data)
        results['privacy'] = privacy_metrics
    
    # 5. Create Visualizations
    print("\n5. Creating Visualizations...")
    create_visualization_plots(
        real_combined_data, synthetic_data, args.protected_attr, 
        output_dir, args.method_name
    )
    
    # 6. Save Results
    results_file = output_dir / f'{args.method_name}_comprehensive_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Create summary CSV
    summary_data = []
    summary_row = {'method': args.method_name}
    summary_row.update(fidelity_metrics)
    summary_row.update(fairness_metrics)
    if args.enable_tstr and 'tstr' in results:
        summary_row.update({f"tstr_{k}": v for k, v in results['tstr'].items()})
    if args.enable_privacy and 'privacy' in results:
        summary_row.update({f"privacy_{k}": v for k, v in results['privacy'].items()})
    
    summary_data.append(summary_row)
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(output_dir / f'{args.method_name}_summary.csv', index=False)
    
    print(f"\n✅ Evaluation completed!")
    print(f"📁 Results saved to: {output_dir}")
    print(f"📊 Detailed results: {results_file}")
    print(f"📈 Summary CSV: {output_dir / f'{args.method_name}_summary.csv'}")
    print(f"🎨 Plots saved to: {output_dir / 'plots'}")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Method: {args.method_name}")
    print(f"JS Divergence (mean): {fidelity_metrics.get('js_divergence_mean', 0):.4f}")
    print(f"Correlation Similarity: {fidelity_metrics.get('correlation_similarity', 0):.4f}")
    print(f"Demographic Balance Diff: {fairness_metrics.get('demographic_balance_diff', 0):.4f}")
    print(f"Feature Correlation Diff: {fairness_metrics.get('feature_correlation_diff', 0):.4f}")
    
    if args.enable_tstr and 'tstr' in results:
        tstr = results['tstr']
        print(f"TSTR AUC: {tstr.get('tstr_auc', 0):.4f}")
        print(f"TSTR F1: {tstr.get('tstr_f1_score', 0):.4f}")
    
    if args.enable_privacy and 'privacy' in results:
        privacy = results['privacy']
        print(f"Privacy Score: {privacy.get('privacy_score', 0):.4f}")


if __name__ == '__main__':
    main()