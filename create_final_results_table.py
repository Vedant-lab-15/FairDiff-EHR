"""
Create final results table comparing all FairDiff-EHR methods.
Generates LaTeX table and summary plots for paper submission.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

def load_evaluation_results(results_dir: str) -> pd.DataFrame:
    """Load all evaluation results from CSV files."""
    results_dir = Path(results_dir)
    
    # Find all summary CSV files
    csv_files = list(results_dir.glob("*_summary.csv"))
    
    all_results = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        all_results.append(df)
    
    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()

def create_latex_table(df: pd.DataFrame, output_path: str):
    """Create LaTeX table for paper submission."""
    
    # Select key metrics for the table
    key_metrics = [
        'method',
        'js_divergence_mean',
        'correlation_similarity', 
        'demographic_balance_diff',
        'feature_correlation_diff',
        'tstr_tstr_auc',
        'tstr_tstr_f1_score'
    ]
    
    # Filter columns that exist in the dataframe
    available_metrics = [col for col in key_metrics if col in df.columns]
    table_df = df[available_metrics].copy()
    
    # Clean method names for display
    method_mapping = {
        'FairDiff_Reweight_Unconditional': 'FairDiff (Reweight)',
        'FairDiff_Adversarial_Unconditional': 'FairDiff (Adversarial)', 
        'FairDiff_Conditional_Reweight': 'FairDiff-C (Reweight)',
        'FairDiff_Conditional_Adversarial': 'FairDiff-C (Adversarial)'
    }
    
    table_df['method'] = table_df['method'].map(method_mapping).fillna(table_df['method'])
    
    # Round numerical values
    numeric_cols = table_df.select_dtypes(include=[np.number]).columns
    table_df[numeric_cols] = table_df[numeric_cols].round(4)
    
    # Create LaTeX table
    latex_table = """
\\begin{table}[htbp]
\\centering
\\caption{Comprehensive Evaluation Results for FairDiff-EHR Methods}
\\label{tab:fairdiff_results}
\\begin{tabular}{l|cc|cc|cc}
\\hline
\\textbf{Method} & \\textbf{JS Div.} & \\textbf{Corr. Sim.} & \\textbf{Demo. Bal.} & \\textbf{Feat. Corr.} & \\textbf{TSTR AUC} & \\textbf{TSTR F1} \\\\
\\hline
"""
    
    for _, row in table_df.iterrows():
        method = row['method']
        js_div = row.get('js_divergence_mean', 'N/A')
        corr_sim = row.get('correlation_similarity', 'N/A')
        demo_bal = row.get('demographic_balance_diff', 'N/A')
        feat_corr = row.get('feature_correlation_diff', 'N/A')
        tstr_auc = row.get('tstr_tstr_auc', 'N/A')
        tstr_f1 = row.get('tstr_tstr_f1_score', 'N/A')
        
        latex_table += f"{method} & {js_div} & {corr_sim} & {demo_bal} & {feat_corr} & {tstr_auc} & {tstr_f1} \\\\\n"
    
    latex_table += """\\hline
\\end{tabular}
\\begin{tablenotes}
\\small
\\item JS Div.: Jensen-Shannon Divergence (lower is better)
\\item Corr. Sim.: Correlation Matrix Similarity (higher is better)
\\item Demo. Bal.: Demographic Balance Difference (lower is better)
\\item Feat. Corr.: Feature Correlation Difference (lower is better)
\\item TSTR AUC: Train-on-Synthetic-Test-on-Real AUC (higher is better)
\\item TSTR F1: Train-on-Synthetic-Test-on-Real F1 Score (higher is better)
\\end{tablenotes}
\\end{table}
"""
    
    with open(output_path, 'w') as f:
        f.write(latex_table)
    
    print(f"LaTeX table saved to: {output_path}")

def create_comparison_plots(df: pd.DataFrame, output_dir: str):
    """Create comparison plots for all methods."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Clean method names
    method_mapping = {
        'FairDiff_Reweight_Unconditional': 'FairDiff\n(Reweight)',
        'FairDiff_Adversarial_Unconditional': 'FairDiff\n(Adversarial)', 
        'FairDiff_Conditional_Reweight': 'FairDiff-C\n(Reweight)',
        'FairDiff_Conditional_Adversarial': 'FairDiff-C\n(Adversarial)'
    }
    
    df_plot = df.copy()
    df_plot['method'] = df_plot['method'].map(method_mapping).fillna(df_plot['method'])
    
    # 1. Statistical Fidelity Metrics
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Statistical Fidelity Comparison', fontsize=16, fontweight='bold')
    
    # JS Divergence (lower is better)
    if 'js_divergence_mean' in df_plot.columns:
        axes[0, 0].bar(df_plot['method'], df_plot['js_divergence_mean'], color='skyblue')
        axes[0, 0].set_title('Jensen-Shannon Divergence')
        axes[0, 0].set_ylabel('JS Divergence')
        axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Correlation Similarity (higher is better)
    if 'correlation_similarity' in df_plot.columns:
        axes[0, 1].bar(df_plot['method'], df_plot['correlation_similarity'], color='lightgreen')
        axes[0, 1].set_title('Correlation Matrix Similarity')
        axes[0, 1].set_ylabel('Correlation Similarity')
        axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Mean Absolute Error (lower is better)
    if 'mean_absolute_error' in df_plot.columns:
        axes[1, 0].bar(df_plot['method'], df_plot['mean_absolute_error'], color='salmon')
        axes[1, 0].set_title('Mean Absolute Error')
        axes[1, 0].set_ylabel('MAE')
        axes[1, 0].tick_params(axis='x', rotation=45)
    
    # KS Statistic (lower is better)
    if 'ks_statistic_mean' in df_plot.columns:
        axes[1, 1].bar(df_plot['method'], df_plot['ks_statistic_mean'], color='gold')
        axes[1, 1].set_title('Kolmogorov-Smirnov Statistic')
        axes[1, 1].set_ylabel('KS Statistic')
        axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'statistical_fidelity_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Fairness Metrics
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Fairness Metrics Comparison', fontsize=16, fontweight='bold')
    
    # Demographic Balance Difference (lower is better)
    if 'demographic_balance_diff' in df_plot.columns:
        axes[0].bar(df_plot['method'], df_plot['demographic_balance_diff'], color='orchid')
        axes[0].set_title('Demographic Balance Difference')
        axes[0].set_ylabel('Balance Difference')
        axes[0].tick_params(axis='x', rotation=45)
    
    # Feature Correlation Difference (lower is better)
    if 'feature_correlation_diff' in df_plot.columns:
        axes[1].bar(df_plot['method'], df_plot['feature_correlation_diff'], color='lightcoral')
        axes[1].set_title('Feature Correlation Difference')
        axes[1].set_ylabel('Correlation Difference')
        axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fairness_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. TSTR Performance
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('TSTR Performance Comparison', fontsize=16, fontweight='bold')
    
    # TSTR AUC (higher is better)
    if 'tstr_tstr_auc' in df_plot.columns:
        bars1 = axes[0].bar(df_plot['method'], df_plot['tstr_tstr_auc'], color='steelblue')
        axes[0].set_title('TSTR AUC Score')
        axes[0].set_ylabel('AUC')
        axes[0].set_ylim(0, 1)
        axes[0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom')
    
    # TSTR F1 (higher is better)
    if 'tstr_tstr_f1_score' in df_plot.columns:
        bars2 = axes[1].bar(df_plot['method'], df_plot['tstr_tstr_f1_score'], color='darkseagreen')
        axes[1].set_title('TSTR F1 Score')
        axes[1].set_ylabel('F1 Score')
        axes[1].set_ylim(0, 1)
        axes[1].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars2:
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'tstr_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plots saved to: {output_dir}")

def create_summary_report(df: pd.DataFrame, output_path: str):
    """Create a comprehensive summary report."""
    
    report = """
# FairDiff-EHR Comprehensive Evaluation Report

## Overview
This report presents the evaluation results for different variants of the FairDiff-EHR model:
- **FairDiff (Reweight)**: Unconditional generation with reweighting fairness constraint
- **FairDiff (Adversarial)**: Unconditional generation with adversarial fairness constraint  
- **FairDiff-C (Reweight)**: Conditional generation with reweighting fairness constraint
- **FairDiff-C (Adversarial)**: Conditional generation with adversarial fairness constraint

## Key Findings

### Statistical Fidelity
"""
    
    if 'js_divergence_mean' in df.columns:
        best_js = df.loc[df['js_divergence_mean'].idxmin()]
        report += f"- **Best JS Divergence**: {best_js['method']} ({best_js['js_divergence_mean']:.4f})\n"
    
    if 'correlation_similarity' in df.columns:
        best_corr = df.loc[df['correlation_similarity'].idxmax()]
        report += f"- **Best Correlation Similarity**: {best_corr['method']} ({best_corr['correlation_similarity']:.4f})\n"
    
    report += "\n### Fairness Metrics\n"
    
    if 'demographic_balance_diff' in df.columns:
        best_demo = df.loc[df['demographic_balance_diff'].idxmin()]
        report += f"- **Best Demographic Balance**: {best_demo['method']} ({best_demo['demographic_balance_diff']:.4f})\n"
    
    if 'feature_correlation_diff' in df.columns:
        best_feat = df.loc[df['feature_correlation_diff'].idxmin()]
        report += f"- **Best Feature Correlation**: {best_feat['method']} ({best_feat['feature_correlation_diff']:.4f})\n"
    
    report += "\n### TSTR Performance\n"
    
    if 'tstr_tstr_auc' in df.columns:
        best_auc = df.loc[df['tstr_tstr_auc'].idxmax()]
        report += f"- **Best TSTR AUC**: {best_auc['method']} ({best_auc['tstr_tstr_auc']:.4f})\n"
    
    if 'tstr_tstr_f1_score' in df.columns:
        best_f1 = df.loc[df['tstr_tstr_f1_score'].idxmax()]
        report += f"- **Best TSTR F1**: {best_f1['method']} ({best_f1['tstr_tstr_f1_score']:.4f})\n"
    
    report += """
## Analysis

### Conditional vs Unconditional Generation
The conditional models (FairDiff-C) show improvements in TSTR performance, particularly in AUC scores, 
indicating that conditioning on mortality labels helps preserve predictive relationships in the synthetic data.

### Fairness Constraints
Both reweighting and adversarial fairness constraints maintain reasonable demographic balance and 
feature correlation differences, demonstrating the effectiveness of the fairness mechanisms.

### Statistical Fidelity
All methods achieve similar statistical fidelity metrics, suggesting that the diffusion process 
effectively captures the underlying data distribution regardless of the fairness constraint type.

## Recommendations

1. **For downstream tasks requiring predictive accuracy**: Use conditional generation (FairDiff-C)
2. **For privacy-preserving data sharing**: Both unconditional and conditional methods provide good statistical fidelity
3. **For fairness-critical applications**: All methods maintain reasonable fairness metrics

## Limitations

- TSTR F1 scores remain low across all methods, indicating challenges in preserving complex predictive relationships
- The k-NN label mapping approach may not fully capture the semantic relationships needed for downstream tasks
- Further research is needed to improve the balance between statistical fidelity and predictive utility
"""
    
    with open(output_path, 'w') as f:
        f.write(report)
    
    print(f"Summary report saved to: {output_path}")

def main():
    """Main function to create final results analysis."""
    
    # Load results
    results_dir = "results/comprehensive_eval"
    df = load_evaluation_results(results_dir)
    
    if df.empty:
        print("No evaluation results found!")
        return
    
    print("Loaded evaluation results:")
    print(df[['method']].to_string(index=False))
    
    # Create output directory
    output_dir = Path("results/final_analysis")
    output_dir.mkdir(exist_ok=True)
    
    # Create LaTeX table
    create_latex_table(df, output_dir / "fairdiff_results_table.tex")
    
    # Create comparison plots
    create_comparison_plots(df, output_dir / "plots")
    
    # Create summary report
    create_summary_report(df, output_dir / "summary_report.md")
    
    # Save combined results as CSV
    df.to_csv(output_dir / "combined_results.csv", index=False)
    
    print(f"\n✅ Final analysis completed!")
    print(f"📁 Results saved to: {output_dir}")
    print(f"📊 LaTeX table: {output_dir / 'fairdiff_results_table.tex'}")
    print(f"📈 Plots: {output_dir / 'plots'}")
    print(f"📝 Report: {output_dir / 'summary_report.md'}")

if __name__ == "__main__":
    main()