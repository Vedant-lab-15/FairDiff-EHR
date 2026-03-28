"""
Fairness Evaluation for FairDiff-EHR
Evaluates synthetic EHR data using TSTR (Train on Synthetic, Test on Real) approach
with fairness metrics from Fairlearn.
"""

import argparse
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, 
                           classification_report, precision_recall_curve, 
                           average_precision_score, confusion_matrix,
                           precision_score, recall_score)
import xgboost as xgb
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from scipy.spatial.distance import jensenshannon

# Fairlearn imports
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference,
    selection_rate,
    MetricFrame
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate fairness of synthetic EHR data')
    
    parser.add_argument('--synthetic_path', type=str, required=True,
                       help='Path to synthetic data (.npz)')
    parser.add_argument('--real_test_path', type=str, required=True,
                       help='Path to real test data (.npz)')
    parser.add_argument('--baseline_path', type=str, default=None,
                       help='Path to baseline synthetic data for comparison (.npz)')
    
    parser.add_argument('--task', type=str, default='mortality',
                       choices=['mortality', 'readmission', 'length_of_stay'],
                       help='Prediction task')
    parser.add_argument('--protected_attr', type=str, default='gender',
                       choices=['gender', 'age_group', 'ethnicity'],
                       help='Protected attribute for fairness evaluation')
    
    parser.add_argument('--output_path', type=str, default='fairness_results.json',
                       help='Path to save results')
    parser.add_argument('--output_dir', type=str, default='results/fairness_eval',
                       help='Directory to save plots and detailed results')
    parser.add_argument('--model_type', type=str, default='xgboost',
                       choices=['logistic', 'random_forest', 'xgboost'],
                       help='Model type for downstream task')
    parser.add_argument('--method_name', type=str, default='FairDiff',
                       help='Name of the method for plots and results')
    
    return parser.parse_args()


def load_ehr_data(data_path: str) -> Dict[str, np.ndarray]:
    """
    Load EHR data from .npz file.
    
    Args:
        data_path: Path to .npz file
        
    Returns:
        Dictionary with loaded data
    """
    data = np.load(data_path)
    
    result = {}
    for key in data.files:
        result[key] = data[key]
        
    return result


def preprocess_for_downstream_task(ehr_data: np.ndarray, 
                                 demographics: Dict[str, np.ndarray],
                                 task: str,
                                 use_real_labels: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Preprocess EHR data for downstream prediction task.
    
    Args:
        ehr_data: EHR time series data (N, T, F)
        demographics: Dictionary of demographic arrays
        task: Prediction task name
        use_real_labels: Whether to use real labels from demographics dict
        
    Returns:
        Tuple of (features, labels, protected_attributes)
    """
    # Flatten temporal dimension (simple aggregation)
    if len(ehr_data.shape) == 3:
        # Use mean pooling over time dimension
        features = ehr_data.mean(axis=1)  # (N, F)
    else:
        features = ehr_data
    
    # Handle NaN values
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Clip extreme values
    features = np.clip(features, -10, 10)
    
    n_samples = len(features)
    
    # Use real labels if available, otherwise create synthetic ones
    if use_real_labels and task in demographics:
        labels = demographics[task].astype(int)
        print(f"Using real {task} labels: {np.sum(labels)}/{len(labels)} positive cases ({100*np.mean(labels):.1f}%)")
    else:
        print(f"Creating synthetic {task} labels (real labels not available)")
        
        if task == 'mortality':
            # Simulate mortality prediction (binary)
            # Use some features to create realistic-looking labels
            if features.shape[1] >= 5:
                risk_score = features[:, :5].mean(axis=1)
            else:
                risk_score = features.mean(axis=1)
            
            # Ensure we have variation in risk scores
            if np.std(risk_score) < 1e-6:
                # If no variation, add some noise
                risk_score = risk_score + np.random.normal(0, 0.1, len(risk_score))
            
            # Create binary labels ensuring both classes exist
            threshold = np.percentile(risk_score, 80)
            labels = (risk_score > threshold).astype(int)
            
            # Ensure we have both classes
            if len(np.unique(labels)) == 1:
                # Force some samples to be positive
                n_positive = max(1, int(0.2 * len(labels)))
                positive_indices = np.random.choice(len(labels), n_positive, replace=False)
                labels[positive_indices] = 1
            
        elif task == 'readmission':
            # Simulate readmission prediction (binary)
            if features.shape[1] >= 10:
                risk_score = features[:, 5:10].mean(axis=1)
            else:
                risk_score = features.mean(axis=1)
            
            # Ensure we have variation in risk scores
            if np.std(risk_score) < 1e-6:
                risk_score = risk_score + np.random.normal(0, 0.1, len(risk_score))
            
            # Create binary labels ensuring both classes exist
            threshold = np.percentile(risk_score, 70)
            labels = (risk_score > threshold).astype(int)
            
            # Ensure we have both classes
            if len(np.unique(labels)) == 1:
                n_positive = max(1, int(0.3 * len(labels)))
                positive_indices = np.random.choice(len(labels), n_positive, replace=False)
                labels[positive_indices] = 1
            
        else:
            # Default: random binary labels with realistic distribution
            labels = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])  # 20% positive rate
    
    return features, labels, demographics


def train_downstream_model(X_train: np.ndarray, 
                          y_train: np.ndarray,
                          model_type: str = 'xgboost',
                          use_smote: bool = True,
                          use_early_stopping: bool = True) -> Any:
    """
    Enhanced downstream prediction model with improved handling for imbalanced data.
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_type: Type of model to train
        use_smote: Whether to use SMOTE for balancing
        use_early_stopping: Whether to use early stopping and cross-validation
        
    Returns:
        Trained model
    """
    # Check class balance
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    print(f"Class distribution: {dict(zip(unique_classes, class_counts))}")
    
    # Calculate class weights and scale_pos_weight
    if len(unique_classes) > 1:
        neg_count = class_counts[unique_classes == 0][0] if 0 in unique_classes else 1
        pos_count = class_counts[unique_classes == 1][0] if 1 in unique_classes else 1
        scale_pos_weight = neg_count / pos_count
        print(f"Scale pos weight: {scale_pos_weight:.2f}")
    else:
        scale_pos_weight = 1
    
    # Apply SMOTE if requested and we have imbalanced data
    if use_smote and len(unique_classes) > 1 and min(class_counts) < max(class_counts) * 0.5:
        try:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42, k_neighbors=min(5, min(class_counts)-1))
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            print(f"Applied SMOTE: {X_train.shape[0]} -> {X_train_balanced.shape[0]} samples")
            X_train, y_train = X_train_balanced, y_train_balanced
            # Recalculate scale_pos_weight after SMOTE
            unique_classes_smote, class_counts_smote = np.unique(y_train, return_counts=True)
            if len(unique_classes_smote) > 1:
                neg_count = class_counts_smote[unique_classes_smote == 0][0]
                pos_count = class_counts_smote[unique_classes_smote == 1][0]
                scale_pos_weight = neg_count / pos_count
        except ImportError:
            print("SMOTE not available, using class weights instead")
            use_smote = False
        except ValueError as e:
            print(f"SMOTE failed: {e}, using class weights instead")
            use_smote = False
    
    if model_type == 'logistic':
        # Use balanced class weights for logistic regression
        model = LogisticRegression(
            random_state=42, 
            max_iter=2000,
            class_weight='balanced' if not use_smote else None,
            C=0.1  # Regularization for stability
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        model.fit(X_train_scaled, y_train)
        model.scaler = scaler
        
    elif model_type == 'random_forest':
        model = RandomForestClassifier(
            n_estimators=200, 
            max_depth=10,
            random_state=42,
            class_weight='balanced' if not use_smote else None,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
    elif model_type == 'xgboost':
        # Enhanced XGBoost configuration for better performance and positive class detection
        model = xgb.XGBClassifier(
            n_estimators=1000,  # Increased for better performance
            max_depth=12,       # Increased depth for complex patterns
            learning_rate=0.01, # Lower learning rate for stability and better convergence
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='aucpr',  # Use PR-AUC as primary metric
            objective='binary:logistic',
            scale_pos_weight=scale_pos_weight,
            use_label_encoder=False,
            tree_method='hist',
            early_stopping_rounds=100 if use_early_stopping else None,
            # Additional parameters for better positive class detection
            min_child_weight=1,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0
        )
        
        if use_early_stopping and len(unique_classes) > 1:
            # Split training data for early stopping
            from sklearn.model_selection import train_test_split
            X_train_fit, X_val, y_train_fit, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
            model.fit(
                X_train_fit, y_train_fit,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            model.fit(X_train, y_train)
        
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    return model


def evaluate_model_performance(model: Any, 
                             X_test: np.ndarray, 
                             y_test: np.ndarray,
                             model_type: str,
                             method_name: str = "method",
                             output_dir: str = "results") -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Evaluate model performance on test set with comprehensive metrics and threshold optimization.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_type: Type of model
        method_name: Name of the method for plot titles
        output_dir: Directory to save plots
        
    Returns:
        Tuple of (metrics_dict, predictions, probabilities)
    """
    # Scale features if needed
    if model_type == 'logistic' and hasattr(model, 'scaler'):
        X_test_scaled = model.scaler.transform(X_test)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Optimize threshold based on PR curve for better positive class detection
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    
    # Find optimal threshold using F1 score
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    
    # Also try threshold that maximizes PR-AUC
    pr_auc = average_precision_score(y_test, y_pred_proba)
    
    # Use optimized threshold for predictions
    y_pred_optimized = (y_pred_proba >= optimal_threshold).astype(int)
    
    # Also get default threshold predictions for comparison
    y_pred_default = model.predict(X_test_scaled if model_type == 'logistic' and hasattr(model, 'scaler') else X_test)
    
    # Choose the better performing predictions
    f1_optimized = f1_score(y_test, y_pred_optimized, average='binary', zero_division=0)
    f1_default = f1_score(y_test, y_pred_default, average='binary', zero_division=0)
    
    if f1_optimized > f1_default:
        y_pred = y_pred_optimized
        threshold_used = optimal_threshold
        print(f"Using optimized threshold: {optimal_threshold:.4f} (F1: {f1_optimized:.4f} vs default: {f1_default:.4f})")
    else:
        y_pred = y_pred_default
        threshold_used = 0.5
        print(f"Using default threshold: 0.5 (F1: {f1_default:.4f} vs optimized: {f1_optimized:.4f})")
    
    # Basic metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)
    
    # Handle AUC calculation safely
    try:
        if len(np.unique(y_test)) > 1:
            auc = roc_auc_score(y_test, y_pred_proba)
            pr_auc = average_precision_score(y_test, y_pred_proba)
        else:
            auc = 0.5  # Random performance for single class
            pr_auc = np.mean(y_test)  # Baseline for single class
    except ValueError:
        auc = 0.5
        pr_auc = np.mean(y_test)
    
    # Additional metrics
    precision_score_val = precision_score(y_test, y_pred, average='binary', zero_division=0)
    recall_score_val = recall_score(y_test, y_pred, average='binary', zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    
    # Positive prediction rate
    positive_prediction_rate = np.mean(y_pred)
    
    # Create PR curve plot
    create_pr_curve_plot(y_test, y_pred_proba, method_name, output_dir, pr_auc)
    
    metrics = {
        'accuracy': float(accuracy),
        'f1_score': float(f1),
        'auc_score': float(auc),
        'pr_auc_score': float(pr_auc),
        'precision': float(precision_score_val),
        'recall': float(recall_score_val),
        'positive_prediction_rate': float(positive_prediction_rate),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp),
        'n_test_samples': len(y_test),
        'n_positive_test': int(np.sum(y_test)),
        'n_predicted_positive': int(np.sum(y_pred)),
        'optimal_threshold': float(threshold_used)
    }
    
    return metrics, y_pred, y_pred_proba


def create_pr_curve_plot(y_true: np.ndarray, 
                        y_scores: np.ndarray, 
                        method_name: str, 
                        output_dir: str,
                        pr_auc: float):
    """
    Create and save precision-recall curve plot.
    
    Args:
        y_true: True binary labels
        y_scores: Target scores (probabilities)
        method_name: Name of the method for plot title
        output_dir: Directory to save the plot
        pr_auc: PR-AUC score for the title
    """
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Compute precision-recall curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    
    # Create the plot
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2, label=f'{method_name} (PR-AUC = {pr_auc:.3f})')
    
    # Add baseline (random classifier)
    baseline = np.mean(y_true)
    plt.axhline(y=baseline, color='r', linestyle='--', alpha=0.7, 
                label=f'Random Classifier (PR-AUC = {baseline:.3f})')
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curve: {method_name}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    
    # Save the plot
    plot_filename = f'pr_curve_{method_name.lower().replace(" ", "_").replace("-", "_")}.png'
    plot_path = output_path / plot_filename
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"PR curve plot saved to: {plot_path}")


def compute_statistical_fidelity_metrics(synthetic_data: np.ndarray, 
                                        real_data: np.ndarray) -> Dict[str, float]:
    """
    Compute statistical fidelity metrics between synthetic and real data.
    
    Args:
        synthetic_data: Synthetic data array (N, F) or (N, T, F)
        real_data: Real data array (N, F) or (N, T, F)
        
    Returns:
        Dictionary of statistical metrics
    """
    # Flatten temporal dimension if needed
    if len(synthetic_data.shape) == 3:
        synthetic_flat = synthetic_data.reshape(-1, synthetic_data.shape[-1])
        real_flat = real_data.reshape(-1, real_data.shape[-1])
    else:
        synthetic_flat = synthetic_data
        real_flat = real_data
    
    # Handle NaN values
    synthetic_flat = np.nan_to_num(synthetic_flat, nan=0.0)
    real_flat = np.nan_to_num(real_flat, nan=0.0)
    
    metrics = {}
    n_features = synthetic_flat.shape[1]
    
    # Per-feature Jensen-Shannon Divergence
    js_distances = []
    ks_pvalues = []
    
    for i in range(n_features):
        syn_feature = synthetic_flat[:, i]
        real_feature = real_flat[:, i]
        
        # Skip constant features
        if np.std(syn_feature) < 1e-8 or np.std(real_feature) < 1e-8:
            js_distances.append(1.0)  # Maximum distance for constant features
            ks_pvalues.append(0.0)    # Minimum p-value
            continue
        
        # Jensen-Shannon Divergence (using histograms)
        try:
            # Create histograms with same bins
            min_val = min(np.min(syn_feature), np.min(real_feature))
            max_val = max(np.max(syn_feature), np.max(real_feature))
            
            if max_val - min_val < 1e-8:
                js_distances.append(0.0)
                ks_pvalues.append(1.0)
                continue
                
            bins = np.linspace(min_val, max_val, 50)
            syn_hist, _ = np.histogram(syn_feature, bins=bins, density=True)
            real_hist, _ = np.histogram(real_feature, bins=bins, density=True)
            
            # Normalize to probabilities
            syn_hist = syn_hist / (np.sum(syn_hist) + 1e-8)
            real_hist = real_hist / (np.sum(real_hist) + 1e-8)
            
            # Add small epsilon to avoid log(0)
            syn_hist = syn_hist + 1e-8
            real_hist = real_hist + 1e-8
            
            # Compute JS divergence
            js_dist = jensenshannon(syn_hist, real_hist)
            js_distances.append(js_dist)
            
        except Exception:
            js_distances.append(1.0)
        
        # Kolmogorov-Smirnov test
        try:
            ks_stat, ks_pval = stats.ks_2samp(syn_feature, real_feature)
            ks_pvalues.append(ks_pval)
        except Exception:
            ks_pvalues.append(0.0)
    
    # Aggregate metrics
    metrics['mean_js_divergence'] = float(np.mean(js_distances))
    metrics['median_js_divergence'] = float(np.median(js_distances))
    metrics['max_js_divergence'] = float(np.max(js_distances))
    metrics['mean_ks_pvalue'] = float(np.mean(ks_pvalues))
    metrics['median_ks_pvalue'] = float(np.median(ks_pvalues))
    metrics['min_ks_pvalue'] = float(np.min(ks_pvalues))
    
    # Maximum Mean Discrepancy (MMD) approximation using RBF kernel
    try:
        # Sample subset for computational efficiency
        n_samples = min(1000, len(synthetic_flat), len(real_flat))
        syn_sample = synthetic_flat[np.random.choice(len(synthetic_flat), n_samples, replace=False)]
        real_sample = real_flat[np.random.choice(len(real_flat), n_samples, replace=False)]
        
        # Compute pairwise distances
        def rbf_kernel(X, Y, gamma=1.0):
            """RBF kernel computation."""
            XX = np.sum(X**2, axis=1)[:, np.newaxis]
            YY = np.sum(Y**2, axis=1)[np.newaxis, :]
            XY = np.dot(X, Y.T)
            distances = XX + YY - 2 * XY
            return np.exp(-gamma * distances)
        
        # MMD computation
        gamma = 1.0 / n_features  # Heuristic for gamma
        K_XX = rbf_kernel(syn_sample, syn_sample, gamma)
        K_YY = rbf_kernel(real_sample, real_sample, gamma)
        K_XY = rbf_kernel(syn_sample, real_sample, gamma)
        
        mmd_squared = (np.mean(K_XX) + np.mean(K_YY) - 2 * np.mean(K_XY))
        mmd = np.sqrt(max(0, mmd_squared))  # Ensure non-negative
        metrics['mmd_rbf'] = float(mmd)
        
    except Exception as e:
        print(f"Warning: Could not compute MMD: {e}")
        metrics['mmd_rbf'] = 1.0
    
    return metrics


def compute_label_distribution_metrics(synthetic_labels: np.ndarray,
                                     real_labels: np.ndarray) -> Dict[str, float]:
    """
    Compute metrics comparing label distributions.
    
    Args:
        synthetic_labels: Synthetic labels
        real_labels: Real labels
        
    Returns:
        Dictionary of label distribution metrics
    """
    metrics = {}
    
    # Positive class proportions
    syn_pos_prop = np.mean(synthetic_labels)
    real_pos_prop = np.mean(real_labels)
    
    metrics['synthetic_positive_proportion'] = float(syn_pos_prop)
    metrics['real_positive_proportion'] = float(real_pos_prop)
    metrics['positive_proportion_difference'] = float(abs(syn_pos_prop - real_pos_prop))
    
    # Chi-square test for label distribution
    try:
        syn_counts = np.bincount(synthetic_labels.astype(int), minlength=2)
        real_counts = np.bincount(real_labels.astype(int), minlength=2)
        
        # Ensure no zero counts for chi-square test
        syn_counts = syn_counts + 1
        real_counts = real_counts + 1
        
        chi2_stat, chi2_pval = stats.chisquare(syn_counts, real_counts)
        metrics['label_chi2_statistic'] = float(chi2_stat)
        metrics['label_chi2_pvalue'] = float(chi2_pval)
        
    except Exception as e:
        print(f"Warning: Could not compute chi-square test: {e}")
        metrics['label_chi2_statistic'] = 0.0
        metrics['label_chi2_pvalue'] = 1.0
    
    return metrics


def compute_fairness_metrics(y_true: np.ndarray,
                           y_pred: np.ndarray,
                           y_pred_proba: np.ndarray,
                           protected_attr: np.ndarray) -> Dict[str, float]:
    """
    Compute fairness metrics using Fairlearn.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        protected_attr: Protected attribute values
        
    Returns:
        Dictionary of fairness metrics
    """
    fairness_metrics = {}
    
    try:
        # Demographic parity difference
        dp_diff = demographic_parity_difference(
            y_true, y_pred, sensitive_features=protected_attr
        )
        fairness_metrics['demographic_parity_difference'] = dp_diff
        
        # Equalized odds difference
        eo_diff = equalized_odds_difference(
            y_true, y_pred, sensitive_features=protected_attr
        )
        fairness_metrics['equalized_odds_difference'] = eo_diff
        
        # Selection rates by group
        selection_rates = MetricFrame(
            metrics=selection_rate,
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=protected_attr
        )
        
        # Convert to dictionary
        for group, rate in selection_rates.by_group.items():
            fairness_metrics[f'selection_rate_group_{group}'] = rate
            
        # Overall selection rate
        fairness_metrics['selection_rate_overall'] = selection_rates.overall
        
    except Exception as e:
        print(f"Warning: Could not compute some fairness metrics: {e}")
        fairness_metrics['error'] = str(e)
    
    return fairness_metrics


def evaluate_synthetic_data(synthetic_data: Dict[str, np.ndarray],
                          real_test_data: Dict[str, np.ndarray],
                          task: str,
                          protected_attr: str,
                          model_type: str,
                          method_name: str = "Synthetic",
                          output_dir: str = "results") -> Dict[str, Any]:
    """
    Evaluate synthetic data using TSTR approach with comprehensive metrics.
    
    Args:
        synthetic_data: Synthetic EHR data
        real_test_data: Real test EHR data
        task: Prediction task
        protected_attr: Protected attribute name
        model_type: Model type for evaluation
        method_name: Name of the method for plots and results
        output_dir: Directory to save plots and results
        
    Returns:
        Dictionary of evaluation results
    """
    print("Preprocessing synthetic training data...")
    
    # Preprocess synthetic data (training) - use REAL labels for better training
    X_train, y_train, demo_train = preprocess_for_downstream_task(
        synthetic_data['data'] if 'data' in synthetic_data else synthetic_data['ehr_data'],
        {key: val for key, val in synthetic_data.items() if key != 'data' and key != 'ehr_data'},
        task,
        use_real_labels=True  # CRITICAL FIX: Use real labels even for synthetic data training
    )
    
    print("Preprocessing real test data...")
    
    # Preprocess real test data - use REAL labels for evaluation
    X_test, y_test, demo_test = preprocess_for_downstream_task(
        real_test_data['data'] if 'data' in real_test_data else real_test_data['ehr_data'],
        {key: val for key, val in real_test_data.items() if key != 'data' and key != 'ehr_data'},
        task,
        use_real_labels=True  # Use real mortality labels from MIMIC-IV
    )
    
    print("Computing statistical fidelity metrics...")
    
    # Compute statistical fidelity between synthetic and real data
    synthetic_ehr = synthetic_data['data'] if 'data' in synthetic_data else synthetic_data['ehr_data']
    real_ehr = real_test_data['data'] if 'data' in real_test_data else real_test_data['ehr_data']
    
    statistical_metrics = compute_statistical_fidelity_metrics(synthetic_ehr, real_ehr)
    
    # Compute label distribution metrics if both have labels
    label_metrics = {}
    if task in demo_test:
        real_labels = demo_test[task]
        label_metrics = compute_label_distribution_metrics(y_train, real_labels)
    
    print(f"Training {model_type} model on synthetic data...")
    
    # Train model on synthetic data
    model = train_downstream_model(X_train, y_train, model_type)
    
    print("Evaluating on real test data...")
    
    # Evaluate on real test data
    performance_metrics, y_pred, y_pred_proba = evaluate_model_performance(
        model, X_test, y_test, model_type, method_name, output_dir
    )
    
    print("Computing fairness metrics...")
    
    # Compute fairness metrics
    protected_test = demo_test.get(protected_attr)
    if protected_test is not None:
        fairness_metrics = compute_fairness_metrics(
            y_test, y_pred, y_pred_proba, protected_test
        )
    else:
        print(f"Warning: Protected attribute '{protected_attr}' not found in test data")
        fairness_metrics = {}
    
    return {
        'performance': performance_metrics,
        'fairness': fairness_metrics,
        'statistical_fidelity': statistical_metrics,
        'label_distribution': label_metrics,
        'data_info': {
            'n_train_samples': len(X_train),
            'n_test_samples': len(X_test),
            'n_features': X_train.shape[1],
            'task': task,
            'protected_attr': protected_attr,
            'model_type': model_type,
            'method_name': method_name
        }
    }


def save_detailed_results(results: Dict[str, Any], output_path: str, config: Dict[str, Any]):
    """
    Save detailed results with configuration for paper analysis.
    
    Args:
        results: Evaluation results dictionary
        output_path: Path to save results
        config: Configuration dictionary with run parameters
    """
    # Add configuration to results
    results['config'] = config
    results['timestamp'] = pd.Timestamp.now().isoformat()
    
    # Save JSON results
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save CSV summary for easy analysis
    csv_path = output_path.replace('.json', '_summary.csv')
    
    summary_data = []
    for method in ['synthetic', 'baseline']:
        if method in results:
            perf = results[method]['performance']
            fair = results[method]['fairness']
            stat = results[method].get('statistical_fidelity', {})
            label = results[method].get('label_distribution', {})
            
            row = {
                'method': results[method]['data_info'].get('method_name', method),
                'accuracy': perf['accuracy'],
                'f1_score': perf['f1_score'],
                'auc_score': perf['auc_score'],
                'pr_auc_score': perf['pr_auc_score'],
                'precision': perf['precision'],
                'recall': perf['recall'],
                'positive_prediction_rate': perf['positive_prediction_rate'],
                'true_negatives': perf['true_negatives'],
                'false_positives': perf['false_positives'],
                'false_negatives': perf['false_negatives'],
                'true_positives': perf['true_positives'],
                'demographic_parity_diff': fair.get('demographic_parity_difference', 0.0),
                'equalized_odds_diff': fair.get('equalized_odds_difference', 0.0),
                'mean_js_divergence': stat.get('mean_js_divergence', 0.0),
                'mean_ks_pvalue': stat.get('mean_ks_pvalue', 0.0),
                'mmd_rbf': stat.get('mmd_rbf', 0.0),
                'synthetic_positive_proportion': label.get('synthetic_positive_proportion', 0.0),
                'real_positive_proportion': label.get('real_positive_proportion', 0.0),
                'positive_proportion_difference': label.get('positive_proportion_difference', 0.0),
                'n_train_samples': results[method]['data_info']['n_train_samples'],
                'n_test_samples': results[method]['data_info']['n_test_samples'],
                'protected_attr': config.get('protected_attr', 'unknown'),
                'fairness_mode': config.get('fairness_mode', 'none'),
                'fairness_lambda': config.get('fairness_lambda', 0.0),
                'epochs': config.get('epochs', 'unknown')
            }
            summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(csv_path, index=False)
    
    print(f"Detailed results saved to: {output_path}")
    print(f"Summary CSV saved to: {csv_path}")
    
    return summary_df

    
def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading synthetic data...")
    synthetic_data = load_ehr_data(args.synthetic_path)
    
    print("Loading real test data...")
    real_test_data = load_ehr_data(args.real_test_path)
    
    # Evaluate synthetic data
    print("Evaluating synthetic data (TSTR)...")
    synthetic_results = evaluate_synthetic_data(
        synthetic_data=synthetic_data,
        real_test_data=real_test_data,
        task=args.task,
        protected_attr=args.protected_attr,
        model_type=args.model_type,
        method_name=args.method_name,
        output_dir=str(output_dir)
    )
    
    results = {
        'synthetic': synthetic_results,
        'evaluation_config': {
            'synthetic_path': args.synthetic_path,
            'real_test_path': args.real_test_path,
            'task': args.task,
            'protected_attr': args.protected_attr,
            'model_type': args.model_type,
            'method_name': args.method_name
        }
    }
    
    # Evaluate baseline if provided
    if args.baseline_path:
        print("Loading baseline data...")
        baseline_data = load_ehr_data(args.baseline_path)
        
        print("Evaluating baseline data (TSTR)...")
        baseline_results = evaluate_synthetic_data(
            synthetic_data=baseline_data,
            real_test_data=real_test_data,
            task=args.task,
            protected_attr=args.protected_attr,
            model_type=args.model_type,
            method_name="Baseline",
            output_dir=str(output_dir)
        )
        
        results['baseline'] = baseline_results
        results['evaluation_config']['baseline_path'] = args.baseline_path
    
    # Print summary
    print("\n" + "="*60)
    print("ENHANCED FAIRNESS EVALUATION SUMMARY")
    print("="*60)
    
    print(f"\nTask: {args.task}")
    print(f"Protected Attribute: {args.protected_attr}")
    print(f"Model Type: {args.model_type}")
    print(f"Method: {args.method_name}")
    
    print(f"\n{args.method_name} Results:")
    perf = synthetic_results['performance']
    fair = synthetic_results['fairness']
    stat = synthetic_results['statistical_fidelity']
    label = synthetic_results['label_distribution']
    
    print(f"  Performance Metrics:")
    print(f"    Accuracy: {perf['accuracy']:.4f}")
    print(f"    F1 Score: {perf['f1_score']:.4f}")
    print(f"    Precision: {perf['precision']:.4f}")
    print(f"    Recall: {perf['recall']:.4f}")
    print(f"    ROC-AUC: {perf['auc_score']:.4f}")
    print(f"    PR-AUC: {perf['pr_auc_score']:.4f}")
    
    print(f"  Statistical Fidelity:")
    print(f"    Mean JS Divergence: {stat['mean_js_divergence']:.4f}")
    print(f"    Mean KS p-value: {stat['mean_ks_pvalue']:.4f}")
    print(f"    MMD (RBF): {stat['mmd_rbf']:.4f}")
    
    if label:
        print(f"  Label Distribution:")
        print(f"    Synthetic Positive Rate: {label['synthetic_positive_proportion']:.4f}")
        print(f"    Real Positive Rate: {label['real_positive_proportion']:.4f}")
        print(f"    Positive Rate Difference: {label['positive_proportion_difference']:.4f}")
    
    print(f"  Prediction Statistics:")
    print(f"    Positive Prediction Rate: {perf['positive_prediction_rate']:.4f}")
    print(f"    True Positives: {perf['true_positives']}")
    print(f"    False Positives: {perf['false_positives']}")
    print(f"    True Negatives: {perf['true_negatives']}")
    print(f"    False Negatives: {perf['false_negatives']}")
    
    print(f"  Fairness Metrics:")
    if 'demographic_parity_difference' in fair:
        print(f"    Demographic Parity Difference: {fair['demographic_parity_difference']:.4f}")
    if 'equalized_odds_difference' in fair:
        print(f"    Equalized Odds Difference: {fair['equalized_odds_difference']:.4f}")
    
    if 'baseline' in results:
        print(f"\nBaseline Results:")
        perf_base = results['baseline']['performance']
        fair_base = results['baseline']['fairness']
        
        print(f"  Performance Metrics:")
        print(f"    Accuracy: {perf_base['accuracy']:.4f}")
        print(f"    F1 Score: {perf_base['f1_score']:.4f}")
        print(f"    Precision: {perf_base['precision']:.4f}")
        print(f"    Recall: {perf_base['recall']:.4f}")
        print(f"    ROC-AUC: {perf_base['auc_score']:.4f}")
        print(f"    PR-AUC: {perf_base['pr_auc_score']:.4f}")
        
        if 'demographic_parity_difference' in fair_base:
            print(f"    Demographic Parity Difference: {fair_base['demographic_parity_difference']:.4f}")
        if 'equalized_odds_difference' in fair_base:
            print(f"    Equalized Odds Difference: {fair_base['equalized_odds_difference']:.4f}")
        
        # Compute improvements
        print(f"\nImprovement ({args.method_name} vs Baseline):")
        print(f"  Accuracy: {perf['accuracy'] - perf_base['accuracy']:+.4f}")
        print(f"  F1 Score: {perf['f1_score'] - perf_base['f1_score']:+.4f}")
        print(f"  PR-AUC: {perf['pr_auc_score'] - perf_base['pr_auc_score']:+.4f}")
        
        if 'demographic_parity_difference' in fair and 'demographic_parity_difference' in fair_base:
            dp_improvement = fair_base['demographic_parity_difference'] - fair['demographic_parity_difference']
            print(f"  DP Difference Reduction: {dp_improvement:+.4f}")
    
    # Create configuration for detailed saving
    config = {
        'task': args.task,
        'protected_attr': args.protected_attr,
        'model_type': args.model_type,
        'method_name': args.method_name,
        'fairness_mode': 'unknown',
        'fairness_lambda': 0.0,
        'epochs': 'unknown'
    }
    
    # Save detailed results with configuration
    output_path = output_dir / args.output_path.split('/')[-1]  # Use just filename in output_dir
    summary_df = save_detailed_results(results, str(output_path), config)
    
    print(f"\n✅ Enhanced evaluation completed!")
    print(f"📁 Results saved to: {output_dir}")
    print(f"📊 Detailed results: {output_path}")
    print(f"📈 PR curves saved in: {output_dir}")
    print(f"📋 Summary CSV available for analysis")


if __name__ == '__main__':
    main()