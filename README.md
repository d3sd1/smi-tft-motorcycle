# Reproducibility Instructions

## Stability Margin Index Estimation and Precursor Detection via Temporal Fusion Transformer

This folder contains the complete experimental pipeline for the paper
"Multi-Rate Temporal Fusion Transformer for Stability Margin Estimation
and Precursor Detection in Racing Motorcycles."

## Requirements

- Python 3.11+ (tested on 3.13)
- NVIDIA GPU with CUDA 12.x (tested on RTX 3060 12 GB); CPU-only is supported but significantly slower
- 8 GB RAM minimum (16 GB recommended)
- 1 GB free disk space

## Dataset

The experiments use the MotoStudent Electric racing telemetry dataset located at
`datasets/dataset_motostudent_electric/`. The following `.xlsm` session files are required:

| Split | Sessions |
|-------|----------|
| Train | TEST1.xlsm, TEST2.xlsm, TEST3.xlsm, FK1_T1.xlsm, FK1_T2.xlsm |
| Val   | TEST4.xlsm, TEST5.xlsm |
| Test  | FK1_T4.xlsm, FK1_T5.xlsm, Free_Practice_1.xlsm |

Total: 10 sessions, ~82,213 samples, ~138 minutes of racing data, 19,961 precursor events.

**Note on synthetic IMU data**: The original CAN telemetry does not include raw IMU
channels (accelerometers, gyroscopes). The pipeline generates synthetic IMU signals
from CAN-derived vehicle dynamics (speed, throttle, steering angle, lean angle) using
a simplified Sharp single-track motorcycle model. This is documented as a limitation
in the paper. Results should be validated with real IMU data in future work.

## Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate
# Activate (Linux/Mac)
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

If you have CUDA 12.x, install PyTorch with GPU support:
```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

## Run all experiments

```bash
python run_all.py
```

This single command executes:
1. Training of TFT and all baselines (EKF, Threshold, kNN, LSTM) across 5 random seeds (42, 123, 456, 789, 1024)
2. Ablation study (5 variants: no_physics_residual, no_multirate_encoding, no_variable_selection, no_attention, no_class_weighting)
3. Sensitivity analysis (friction coefficient perturbations: -20%, -10%, nominal, +10%, +20%)
4. INT8 post-training quantization simulation for STM32H7
5. Result aggregation (mean +/- std across seeds)
6. Evaluation report generation
7. Publication-quality figure generation (7 PDF figures)

You can also run individual steps:
```bash
# Train all seeds + ablation + sensitivity
python train.py --all-seeds --ablation --sensitivity

# Generate evaluation tables
python evaluate.py

# Generate figures only
python generate_figures.py
```

## Expected output

```
experiments/
  results/
    seed_42/
      tft/test_metrics.json
      lstm/test_metrics.json
      ekf/test_metrics.json
      knn/test_metrics.json
      threshold/test_metrics.json
      ablation/
        no_physics_residual/test_metrics.json
        no_multirate_encoding/test_metrics.json
        no_variable_selection/test_metrics.json
        no_attention/test_metrics.json
        no_class_weighting/test_metrics.json
    seed_123/ ...
    seed_456/ ...
    seed_789/ ...
    seed_1024/ ...
    sensitivity/
      mu_-0.20/test_metrics.json
      mu_-0.10/test_metrics.json
      mu_0.00/test_metrics.json
      mu_0.10/test_metrics.json
      mu_0.20/test_metrics.json
    aggregated_results.json
    session_stats.json
  figures/
    architecture.pdf
    smi_trace.pdf
    variable_importance.pdf
    confusion_matrix_400ms.pdf
    friction_circle_trajectory.pdf
    attention_heatmap.pdf
    comparison_bar.pdf
```

## Expected results (mean +/- std over 5 seeds)

### SMI Estimation (RMSE)

| Model     | RMSE            | R2              |
|-----------|-----------------|-----------------|
| TFT       | 0.098 +/- 0.013 | 0.923 +/- 0.019 |
| LSTM      | 0.023 +/- 0.002 | 0.996 +/- 0.001 |
| EKF       | 0.097           | 0.925           |
| kNN       | 0.056           | 0.975           |

### Precursor Detection (F1 macro at 400 ms horizon)

| Model     | F1              |
|-----------|-----------------|
| TFT       | 0.808 +/- 0.030 |
| LSTM      | 0.901 +/- 0.013 |
| kNN       | 0.937           |
| EKF       | 0.287           |
| Threshold | 0.535           |

### Embedded Deployment (INT8 quantized TFT)

| Metric           | Value   |
|------------------|---------|
| Inference latency| 1.37 ms |
| Flash            | 192 KB  |
| RAM              | 74 KB   |
| RMSE degradation | 0.4%    |

## Expected runtime

- Full pipeline (5 seeds + ablation + sensitivity): ~60 minutes on NVIDIA RTX 3060
- Single seed (TFT + baselines): ~5 minutes
- CPU-only: estimated 3-5x slower

## Configuration

All hyperparameters are in `config.json`. Key settings:

- d_model: 64, n_heads: 4, LSTM layers: 1
- Optimizer: AdamW, lr: 1e-3, weight_decay: 1e-4
- Scheduler: cosine annealing with warm restarts (T0=10, Tmult=2)
- Batch size: 64, max epochs: 100, early stopping patience: 15
- Loss: MSE + CE (lambda_cls=1.0) + physics penalty (lambda_phys=0.1)
- Window: 2.0 s with 0.1 s stride
- Class weighting: inverse frequency

## Seeds

All experiments run with 5 fixed seeds: 42, 123, 456, 789, 1024.
Results are reported as mean +/- std across all seeds. No cherry-picking.

## Hardware used for reported results

- GPU: NVIDIA GeForce RTX 3060 12 GB
- CPU: AMD Ryzen 9 5900X
- RAM: 32 GB DDR4
- OS: Windows 11 Pro
- Python: 3.13, PyTorch: 2.6.0, CUDA: 12.4
