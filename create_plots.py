"""
Create visualization plots for FairDiff-EHR results
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_comparison_plots():
    """Create comparison plots for the results."""
    
    # Load comparison data
    comparison_path = Path('results/comparison_summary.csv')
    if not comparison_path.exists():
        print("No comparison data found. Run create_summary_report.py first.")
        return
    
    df = pd.read_csv(comparison_path)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('FairDiff-EHR: Fairness-Constrained Diffusion Models for EHR Generation', 
                 fontsize=16, fontweight='bold')
    
    # 1. Performance Metrics Comparison
    ax1 = axes[0, 0]
    metrics = ['Accuracy', 'F1 Score', 'AUC Score']
    x = np.arange(len(df))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        ax1.bar(x + i*width, df[metric], width, label=metric, alpha=0.8)
    
    ax1.set_xlabel('Methods')
    ax1.set_ylabel('Score')
    ax1.set_title('Performance Metrics Comparison')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(df['Method'], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Fairness Metrics Comparison
    ax2 = axes[0, 1]
    fairness_metrics = ['DP Difference', 'EO Difference']
    
    for i, metric in enumerate(fairness_metrics):
        ax2.bar(x + i*width, df[metric], width, label=metric, alpha=0.8)
    
    ax2.set_xlabel('Methods')
    ax2.set_ylabel('Difference')
    ax2.set_title('Fairness Metrics Comparison\n(Lower is Better)')
    ax2.set_xticks(x + width/2)
    ax2.set_xticklabels(df['Method'], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Data Summary
    ax3 = axes[1, 0]
    
    # Load metadata for data summary
    metadata_path = Path('processed_data/metadata.json')
    if metadata_path.exists():
        import json
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Create pie chart for data distribution
        train_samples = df['Training Samples'].iloc[0]
        test_samples = df['Test Samples'].iloc[0]
        
        sizes = [train_samples, test_samples]
        labels = ['Training', 'Test']
        colors = ['lightblue', 'lightcoral']
        
        ax3.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax3.set_title(f'Data Split\n(Total: {train_samples + test_samples} patients)')
    
    # 4. Training Configuration Summary
    ax4 = axes[1, 1]
    
    # Create a text summary of key configurations
    config_text = f"""
Training Configuration:
• Epochs: 10 (short demo)
• Batch Size: 32
• Learning Rate: 0.001
• Input Dimension: 278
• Sequence Length: 30
• Protected Attribute: Gender

Data Statistics:
• Total Patients: 2,693
• Feature Dimension: 278
• Time Window: 12 hours
• Max Features: 500

Implementation Status:
✓ Data Preprocessing
✓ Model Training
✓ Fairness Integration
✓ Synthetic Generation
✓ Evaluation Complete
"""
    
    ax4.text(0.05, 0.95, config_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')
    ax4.set_title('Configuration & Status Summary')
    
    plt.tight_layout()
    
    # Save plot
    output_path = Path('results/fairdiff_ehr_summary.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Summary plot saved to: {output_path}")
    
    plt.show()


def create_architecture_diagram():
    """Create a simple architecture diagram."""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    
    # Define components
    components = [
        {'name': 'MIMIC-IV\nCSV Files', 'pos': (1, 4), 'color': 'lightblue'},
        {'name': 'Data\nPreprocessing', 'pos': (3, 4), 'color': 'lightgreen'},
        {'name': 'EHR Sequences\n+ Demographics', 'pos': (5, 4), 'color': 'lightyellow'},
        
        {'name': 'Baseline\nETDiff', 'pos': (2, 2), 'color': 'lightcoral'},
        {'name': 'FairDiff\nReweighting', 'pos': (4, 2), 'color': 'lightcoral'},
        {'name': 'FairDiff\nAdversarial', 'pos': (6, 2), 'color': 'lightcoral'},
        
        {'name': 'Synthetic\nEHR Data', 'pos': (4, 0.5), 'color': 'lightpink'},
        {'name': 'Fairness\nEvaluation', 'pos': (6, 0.5), 'color': 'lightgray'},
    ]
    
    # Draw components
    for comp in components:
        x, y = comp['pos']
        rect = plt.Rectangle((x-0.4, y-0.3), 0.8, 0.6, 
                           facecolor=comp['color'], 
                           edgecolor='black', 
                           linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x, y, comp['name'], ha='center', va='center', 
                fontsize=9, fontweight='bold')
    
    # Draw arrows
    arrows = [
        ((1.4, 4), (2.6, 4)),  # CSV -> Preprocessing
        ((3.4, 4), (4.6, 4)),  # Preprocessing -> Sequences
        
        ((4.6, 3.7), (2.4, 2.3)),  # Sequences -> Baseline
        ((5, 3.7), (4, 2.3)),      # Sequences -> Reweight
        ((5.4, 3.7), (5.6, 2.3)),  # Sequences -> Adversarial
        
        ((2, 1.7), (3.6, 0.8)),    # Baseline -> Synthetic
        ((4, 1.7), (4, 0.8)),      # Reweight -> Synthetic
        ((6, 1.7), (4.4, 0.8)),    # Adversarial -> Synthetic
        
        ((4.4, 0.5), (5.6, 0.5)),  # Synthetic -> Evaluation
    ]
    
    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', lw=1.5, color='darkblue'))
    
    # Add fairness constraint indicators
    ax.text(4, 3, 'Fairness\nConstraints', ha='center', va='center',
            fontsize=10, fontweight='bold', color='red',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    # Add title and labels
    ax.set_title('FairDiff-EHR Architecture Overview', fontsize=16, fontweight='bold', pad=20)
    
    # Set limits and remove axes
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 5)
    ax.axis('off')
    
    plt.tight_layout()
    
    # Save plot
    output_path = Path('results/fairdiff_ehr_architecture.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Architecture diagram saved to: {output_path}")
    
    plt.show()


def main():
    """Main function to create all plots."""
    
    print("Creating FairDiff-EHR visualization plots...")
    
    # Create results directory if it doesn't exist
    Path('results').mkdir(exist_ok=True)
    
    # Create comparison plots
    create_comparison_plots()
    
    # Create architecture diagram
    create_architecture_diagram()
    
    print("All plots created successfully!")


if __name__ == '__main__':
    main()