## Reproducibility Statement

### Dataset
- **Source**: MIMIC-IV dataset (publicly available with credentialed access)
- **Preprocessing**: 2,693 patients, 167 features, 30 timesteps, 8.7% mortality rate
- **Train/Test Split**: Stratified split maintaining mortality distribution
- **Data Files**: `processed_data/mimic_train.npz`, `processed_data/mimic_test.npz`

### Best Model Configuration
- **Architecture**: Enhanced ETDiff with MLP-based conditional embedding
- **Training**: 800 epochs, learning rate 3e-5, cosine annealing scheduler
- **Fairness**: Adversarial training with demographic parity constraint (lambda=0.1)
- **Conditional**: Mortality-aware generation with real label training
- **Optimization**: Gradient clipping (norm=1.0), warmup=50 epochs

### Key Hyperparameters
```python
# Model
input_dim=167, hidden_dim=128, num_layers=4, conditional=True

# Training  
epochs=800, lr=3e-5, batch_size=32, fairness_lambda=0.1
scheduler='cosine', warmup_epochs=50, gradient_clip_norm=1.0

# Evaluation
model_type='xgboost', n_estimators=1000, max_depth=12
use_smote=True, threshold_optimization=True
```

### Reproduction Commands
```bash
# 1. Preprocess MIMIC-IV data
python preprocess_mimic.py --input_dir data/ --output_dir processed_data/

# 2. Train best model
python etdiff_train.py --data_path processed_data/mimic_train.npz \
    --conditional --fairness --fairness_mode adversarial \
    --epochs 800 --lr 3e-5 --use_cosine_scheduler \
    --save_dir checkpoints/best_model --batch_size 32

# 3. Generate synthetic data
python generate_synthetic.py --checkpoint checkpoints/best_model/model_final.pt \
    --output synthetic_data/best_synthetic_5k.npz --num_samples 5000 --conditional

# 4. Evaluate with TSTR
python evaluation/fairness_eval.py \
    --synthetic_path synthetic_data/best_synthetic_5k.npz \
    --real_test_path processed_data/mimic_test.npz \
    --method_name "FairDiff-C-Adversarial" --model_type xgboost
```

### Expected Results
- **ROC-AUC**: 0.6375 ± 0.01
- **PR-AUC**: 0.2395 ± 0.01  
- **F1 Score**: 0.3673 ± 0.02
- **Training Time**: ~2 hours on single GPU
- **Generation Time**: ~35 minutes for 5k samples

### Random Seeds
- **Model Training**: seed=42
- **Data Splitting**: random_state=42
- **Evaluation**: random_state=42

All code and detailed instructions available at: [GitHub repository URL]