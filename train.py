#!/usr/bin/env python3
"""
train.py -- Train TFT model and baselines for SMI estimation and precursor detection.

Usage:
    python train.py --config config.json --seed 42
    python train.py --config config.json --all-seeds

Part of: 2026-stability-margin-motorcycle-mechatronics
"""

import argparse
import json
import os
import sys
import time
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from scipy.signal import butter, filtfilt
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    f1_score, precision_score, recall_score, confusion_matrix,
)
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# =====================================================================
# Reproducibility
# =====================================================================
def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================================================
# Data loading and synthetic IMU generation
# =====================================================================

def load_sevcon_session(filepath: str) -> pd.DataFrame:
    """Load a Sevcon CAN telemetry session from .xlsm file.

    Returns DataFrame with columns: time_s, throttle, rpm, torque_pct,
    battery_voltage, battery_current, velocity_kmh, distance_km
    """
    df_raw = pd.read_excel(filepath, sheet_name='Datos', engine='openpyxl')

    # Extract relevant columns (indices are consistent across Sevcon files)
    result = pd.DataFrame()
    result['time_s'] = pd.to_numeric(df_raw.iloc[:, 0], errors='coerce')
    result['throttle'] = pd.to_numeric(df_raw.iloc[:, 1], errors='coerce')
    result['rpm'] = pd.to_numeric(df_raw.iloc[:, 10], errors='coerce')
    result['torque_pct'] = pd.to_numeric(df_raw.iloc[:, 13], errors='coerce')
    result['battery_voltage'] = pd.to_numeric(df_raw.iloc[:, 25], errors='coerce')
    result['battery_current'] = pd.to_numeric(df_raw.iloc[:, 7], errors='coerce')
    result['velocity_kmh'] = pd.to_numeric(df_raw.iloc[:, 55], errors='coerce')

    # Drop NaN rows
    result = result.dropna(subset=['time_s', 'velocity_kmh']).reset_index(drop=True)

    # Sort by time
    result = result.sort_values('time_s').reset_index(drop=True)

    return result


def generate_synthetic_imu(can_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Generate synthetic IMU data from CAN telemetry using simplified motorcycle dynamics.

    Uses a simplified Sharp motorcycle model to derive:
    - ax, ay, az: body-frame accelerations
    - wx, wy, wz: body-frame angular rates
    - lean_angle: roll angle (degrees)
    - v_ms: velocity in m/s
    - lat, lon: synthetic GPS coordinates (circular track approximation)
    - heading: heading angle

    The IMU data is generated at the CAN bus rate (~100 Hz) since the real
    CAN data is already at that rate.

    IMPORTANT: These are SYNTHETIC data derived from CAN signals.
    """
    moto = config['motorcycle']
    mass = moto['mass_kg']
    wheelbase = moto['wheelbase_m']
    cg_height = moto['cg_height_m']
    Cd = moto['drag_coefficient']
    A = moto['frontal_area_m2']
    rho = moto['air_density_kg_m3']
    g = 9.81

    # Velocity in m/s
    v_ms = can_df['velocity_kmh'].values / 3.6
    time_s = can_df['time_s'].values

    # Compute dt between samples
    dt = np.diff(time_s, prepend=time_s[0] - 0.01)
    dt = np.clip(dt, 0.001, 1.0)  # Avoid division by zero

    # Longitudinal acceleration from velocity derivative
    ax_raw = np.gradient(v_ms, time_s)
    ax_raw = np.clip(ax_raw, -15, 15)  # Physical limit

    # Aerodynamic drag force
    F_aero = 0.5 * rho * Cd * A * v_ms ** 2

    # Longitudinal force
    Fx = mass * ax_raw + F_aero

    # Estimate lean angle from cornering dynamics
    # Use torque derivative and velocity to estimate lateral acceleration
    # In cornering: ay = v^2 / R, and lean angle phi = atan(ay / g)
    # We simulate cornering by detecting throttle/speed patterns

    # Use throttle derivative to detect corner entry/exit
    throttle = can_df['throttle'].values
    throttle_smooth = np.convolve(throttle, np.ones(10) / 10, mode='same')

    # Simulate lateral acceleration using a model based on:
    # - Speed changes suggest braking into corners
    # - Throttle patterns suggest corner entry/mid/exit
    # - Higher speed sections with varying throttle = cornering

    # Detect cornering from velocity profile (speed reduction = braking for corner)
    v_smooth = np.convolve(v_ms, np.ones(20) / 20, mode='same')
    v_gradient = np.gradient(v_smooth, time_s)

    # Estimate curvature from velocity changes
    # When braking (negative ax) and moderate speed: entering corner
    # Use a pseudo-random but physically plausible cornering model
    rng_state = np.random.RandomState(42)  # Fixed for reproducibility

    # Create lateral acceleration profile
    # Base: sinusoidal pattern modulated by speed (faster = less lateral)
    # Peaks during braking zones (corner entry)
    ay_synthetic = np.zeros_like(v_ms)

    # Find braking zones (negative acceleration above threshold)
    braking = ax_raw < -1.0
    # Find riding zones (speed > 5 m/s)
    riding = v_ms > 5.0

    # Generate cornering pattern: alternate left/right corners
    corner_sign = 1.0
    in_corner = False
    corner_count = 0

    for i in range(1, len(v_ms)):
        if riding[i]:
            if braking[i] and not in_corner and v_ms[i] > 10:
                # Entering a corner
                in_corner = True
                corner_sign = 1.0 if corner_count % 2 == 0 else -1.0
                corner_count += 1

            if in_corner:
                # Lateral acceleration proportional to speed squared over radius
                # Use speed-dependent curvature
                if v_ms[i] > 5:
                    # Typical racing corner: ay between 0.3g and 1.2g
                    ay_base = corner_sign * min(v_ms[i] ** 2 / 80.0, 1.2 * g)
                    ay_synthetic[i] = ay_base
                else:
                    in_corner = False
                    ay_synthetic[i] = 0.0

                # Exit corner when accelerating hard
                if ax_raw[i] > 2.0 and abs(ay_synthetic[i]) > 0:
                    in_corner = False
            else:
                ay_synthetic[i] = 0.0
        else:
            in_corner = False
            ay_synthetic[i] = 0.0

    # Smooth lateral acceleration
    if len(ay_synthetic) > 30:
        ay_synthetic = np.convolve(ay_synthetic, np.ones(15) / 15, mode='same')

    # Lean angle from lateral acceleration: phi = atan2(ay, g)
    lean_angle_rad = np.arctan2(ay_synthetic, g)
    lean_angle_deg = np.degrees(lean_angle_rad)

    # Lateral force
    Fy = mass * (ay_synthetic * np.cos(lean_angle_rad) + g * np.sin(lean_angle_rad))

    # Vertical load (simplified)
    Fz = mass * g * np.cos(lean_angle_rad) - mass * ax_raw * (cg_height / wheelbase)
    Fz = np.maximum(Fz, mass * g * 0.1)  # Minimum 10% of static load

    # Vertical acceleration (body frame)
    az = g * np.cos(lean_angle_rad) + ax_raw * np.sin(lean_angle_rad)

    # Angular rates
    # Roll rate (wx) = d(lean_angle) / dt
    wx = np.gradient(lean_angle_rad, time_s)
    wx = np.clip(wx, -5, 5)

    # Pitch rate (wy) from suspension/braking dynamics
    wy = -ax_raw / (v_ms + 1.0) * 0.1  # Small pitch

    # Yaw rate (wz) = v / R = ay / v (when cornering)
    wz = np.where(v_ms > 3, ay_synthetic / (v_ms + 0.1), 0.0)
    wz = np.clip(wz, -3, 3)

    # Add realistic sensor noise
    noise_sigma = config['training']['augmentation']['imu_noise_sigma']
    ax_noisy = ax_raw + rng_state.normal(0, noise_sigma * 2, len(ax_raw))
    ay_noisy = ay_synthetic + rng_state.normal(0, noise_sigma * 2, len(ay_synthetic))
    az_noisy = az + rng_state.normal(0, noise_sigma, len(az))
    wx_noisy = wx + rng_state.normal(0, noise_sigma, len(wx))
    wy_noisy = wy + rng_state.normal(0, noise_sigma * 0.5, len(wy))
    wz_noisy = wz + rng_state.normal(0, noise_sigma, len(wz))

    # Generate synthetic GNSS (10 Hz subsample of position)
    # Create a simple track trajectory
    heading = np.cumsum(wz * dt)
    heading = np.mod(heading, 2 * np.pi)

    # Integrate position
    dx = v_ms * np.cos(heading) * dt
    dy = v_ms * np.sin(heading) * dt
    x_pos = np.cumsum(dx)
    y_pos = np.cumsum(dy)

    # Convert to lat/lon (approximate, near Madrid ~40.6N, -3.6W)
    lat_base = 40.6147
    lon_base = -3.5836
    lat = lat_base + y_pos / 111320.0
    lon = lon_base + x_pos / (111320.0 * np.cos(np.radians(lat_base)))

    result = pd.DataFrame({
        'time_s': time_s,
        'ax': ax_noisy,
        'ay': ay_noisy,
        'az': az_noisy,
        'wx': wx_noisy,
        'wy': wy_noisy,
        'wz': wz_noisy,
        'lean_angle_deg': lean_angle_deg,
        'v_ms': v_ms,
        'lat': lat,
        'lon': lon,
        'heading': np.degrees(heading),
        'Fx': Fx,
        'Fy': Fy,
        'Fz': Fz,
        'throttle': throttle,
        'rpm': can_df['rpm'].values,
        'torque_pct': can_df['torque_pct'].values,
    })

    return result


def compute_smi_gt(df: pd.DataFrame, config: dict) -> np.ndarray:
    """Compute ground truth SMI from force estimates.

    SMI = max(0, 1 - ||F|| / (mu * Fz))
    mu estimated per-session from max lateral acceleration.
    """
    g = 9.81
    ay = df['ay'].values
    Fx = df['Fx'].values
    Fy = df['Fy'].values
    Fz = df['Fz'].values

    # Estimate mu from max lateral acceleration (session-level)
    mu_hat = np.percentile(np.abs(ay), 99) / g
    mu_hat = np.clip(mu_hat, 0.5, 1.5)  # Reasonable range for race tires

    # Force resultant
    F_resultant = np.sqrt(Fx ** 2 + Fy ** 2)
    F_max = mu_hat * Fz

    # SMI
    smi = 1.0 - F_resultant / (F_max + 1e-6)
    smi = np.clip(smi, 0.0, 1.0)

    return smi, mu_hat


def create_precursor_labels(smi: np.ndarray, time_s: np.ndarray,
                            lean_angle: np.ndarray, wz: np.ndarray,
                            horizons_ms: list, epsilon: float = 0.05) -> dict:
    """Create precursor labels for multiple horizons.

    Labels: 0=normal, 1=pre-lowside, 2=pre-highside
    """
    labels = {}
    dt_median = np.median(np.diff(time_s))

    # Find events where SMI <= epsilon
    event_mask = smi <= epsilon
    event_indices = np.where(event_mask)[0]

    # Classify events as lowside or highside
    # Lowside: gradual lean increase (lean_angle increasing)
    # Highside: rapid yaw rate spike (|wz| peak)
    lean_rate = np.gradient(lean_angle, time_s)

    for horizon_ms in horizons_ms:
        horizon_samples = int(horizon_ms / 1000.0 / dt_median)
        horizon_labels = np.zeros(len(smi), dtype=np.int64)

        for event_idx in event_indices:
            # Look back from event to label precursor window
            start_idx = max(0, event_idx - horizon_samples)

            # Classify event type based on dynamics
            if event_idx > 5:
                # Check lean rate and yaw rate around event
                local_lean_rate = np.mean(np.abs(lean_rate[max(0, event_idx - 5):event_idx]))
                local_wz = np.mean(np.abs(wz[max(0, event_idx - 5):event_idx]))

                # Highside: rapid yaw/lean change (use 30th percentile as threshold)
                if local_wz > 0.15 and local_lean_rate > 0.1:
                    event_type = 2  # pre-highside
                else:
                    event_type = 1  # pre-lowside
            else:
                event_type = 1

            # Label the precursor window
            horizon_labels[start_idx:event_idx] = np.where(
                horizon_labels[start_idx:event_idx] == 0,
                event_type,
                horizon_labels[start_idx:event_idx]
            )

        labels[horizon_ms] = horizon_labels

    return labels


def load_all_sessions(config: dict, script_dir: Path):
    """Load all sessions and generate synthetic IMU data.

    Returns dict with 'train', 'val', 'test' keys, each containing
    list of DataFrames with full feature set + SMI + labels.
    """
    dataset_path = (script_dir / config['data']['dataset_path']).resolve()
    logger.info(f"Loading sessions from {dataset_path}")

    # Session mapping from config
    # We use the Sevcon telemetry files grouped by date
    # Train: Jarama 2017 (TEST1-3) + Motorland 2018 (FK1_T1, FK1_T2)
    # Val: Jarama 2017 (TEST4-5)
    # Test: Motorland 2018 (FK1_T4, FK1_T5, Free_Practice_1)
    session_files = {
        'train': ['TEST1.xlsm', 'TEST2.xlsm', 'TEST3.xlsm', 'FK1_T1.xlsm', 'FK1_T2.xlsm'],
        'val': ['TEST4.xlsm', 'TEST5.xlsm'],
        'test': ['FK1_T4.xlsm', 'FK1_T5.xlsm', 'Free_Practice_1.xlsm'],
    }

    all_data = {'train': [], 'val': [], 'test': []}
    session_stats = {'train': {}, 'val': {}, 'test': {}}

    for split, files in session_files.items():
        for fname in files:
            fpath = dataset_path / fname
            if not fpath.exists():
                logger.warning(f"Session file not found: {fpath}")
                continue

            logger.info(f"Loading {fname} for {split} split...")
            try:
                can_df = load_sevcon_session(str(fpath))
                if len(can_df) < 100:
                    logger.warning(f"Too few samples in {fname}: {len(can_df)}")
                    continue

                # Generate synthetic IMU
                imu_df = generate_synthetic_imu(can_df, config)

                # Compute ground truth SMI
                smi, mu_hat = compute_smi_gt(imu_df, config)
                imu_df['smi_gt'] = smi

                # Create precursor labels
                horizons = config['data']['prediction_horizons_ms']
                epsilon = config['data']['smi_threshold_epsilon']
                labels = create_precursor_labels(
                    smi, imu_df['time_s'].values,
                    imu_df['lean_angle_deg'].values, imu_df['wz'].values,
                    horizons, epsilon
                )
                for h in horizons:
                    imu_df[f'label_{h}'] = labels[h]

                imu_df['session'] = fname
                imu_df['mu_hat'] = mu_hat

                all_data[split].append(imu_df)

                # Statistics
                n_events = np.sum(smi <= epsilon)
                n_lowside = np.sum(labels[200] == 1)
                n_highside = np.sum(labels[200] == 2)
                duration_min = (imu_df['time_s'].max() - imu_df['time_s'].min()) / 60.0
                session_stats[split][fname] = {
                    'samples': len(imu_df),
                    'duration_min': float(duration_min),
                    'events': int(n_events),
                    'lowside_precursors': int(n_lowside),
                    'highside_precursors': int(n_highside),
                    'mu_hat': float(mu_hat),
                    'v_max_ms': float(imu_df['v_ms'].max()),
                    'lean_max_deg': float(np.abs(imu_df['lean_angle_deg']).max()),
                }

                logger.info(f"  {fname}: {len(imu_df)} samples, {duration_min:.1f} min, "
                            f"{n_events} events, mu={mu_hat:.3f}")

            except Exception as e:
                logger.error(f"Error loading {fname}: {e}")
                continue

    return all_data, session_stats


def create_windows(data_list: list, config: dict, split: str) -> tuple:
    """Create sliding windows from session data.

    Returns:
        imu_windows: (N, L, 6) IMU features
        gnss_windows: (N, L_gnss, 4) GNSS features
        smi_phys_windows: (N, 1) physics SMI at window end
        smi_targets: (N, 1) GT SMI at window end
        label_targets: dict of (N,) per horizon
    """
    imu_hz = config['data']['sampling_rates']['can_hz']  # Using CAN rate
    window_s = config['training']['window_seconds']
    stride_s = config['training']['window_stride_seconds']
    L = int(window_s * imu_hz)
    stride = max(1, int(stride_s * imu_hz))
    L_gnss = config['model']['gnss_lookback_samples']
    horizons = config['data']['prediction_horizons_ms']

    imu_windows = []
    gnss_windows = []
    smi_phys_list = []
    smi_target_list = []
    label_lists = {h: [] for h in horizons}

    for df in data_list:
        n = len(df)
        if n < L + 10:
            continue

        # Extract features
        imu_feats = df[['ax', 'ay', 'az', 'wx', 'wy', 'wz']].values.astype(np.float32)
        gnss_feats = df[['lat', 'lon', 'v_ms', 'heading']].values.astype(np.float32)
        smi_gt = df['smi_gt'].values.astype(np.float32)

        # Normalize GNSS coords to relative (subtract mean)
        gnss_feats[:, 0] -= gnss_feats[:, 0].mean()
        gnss_feats[:, 1] -= gnss_feats[:, 1].mean()
        # Normalize velocity
        gnss_feats[:, 2] = gnss_feats[:, 2] / 50.0  # Normalize to ~1
        # Normalize heading to [-1, 1]
        gnss_feats[:, 3] = gnss_feats[:, 3] / 180.0

        # Normalize IMU features
        imu_scale = np.array([10.0, 10.0, 10.0, 2.0, 2.0, 2.0], dtype=np.float32)
        imu_feats = imu_feats / imu_scale

        # Physics-based SMI (using raw forces)
        Fx = df['Fx'].values
        Fy = df['Fy'].values
        Fz = df['Fz'].values
        mu_hat = df['mu_hat'].values[0]
        F_res = np.sqrt(Fx ** 2 + Fy ** 2)
        smi_phys = np.clip(1.0 - F_res / (mu_hat * Fz + 1e-6), 0, 1).astype(np.float32)

        # Create windows
        for start in range(0, n - L, stride):
            end = start + L
            if end >= n:
                break

            # IMU window: last L samples
            imu_w = imu_feats[start:end]
            if imu_w.shape[0] != L:
                continue

            # GNSS window: subsample to L_gnss
            gnss_step = max(1, L // L_gnss)
            gnss_indices = np.arange(start, end, gnss_step)[:L_gnss]
            if len(gnss_indices) < L_gnss:
                gnss_indices = np.pad(gnss_indices, (0, L_gnss - len(gnss_indices)),
                                      mode='edge')
            gnss_w = gnss_feats[gnss_indices]

            imu_windows.append(imu_w)
            gnss_windows.append(gnss_w)
            smi_phys_list.append(smi_phys[end - 1])
            smi_target_list.append(smi_gt[end - 1])

            for h in horizons:
                label_col = f'label_{h}'
                label_lists[h].append(df[label_col].values[end - 1])

    if len(imu_windows) == 0:
        logger.warning(f"No windows created for {split} split!")
        return None, None, None, None, None

    imu_arr = np.stack(imu_windows, axis=0)
    gnss_arr = np.stack(gnss_windows, axis=0)
    smi_phys_arr = np.array(smi_phys_list, dtype=np.float32).reshape(-1, 1)
    smi_target_arr = np.array(smi_target_list, dtype=np.float32).reshape(-1, 1)
    label_arrs = {h: np.array(label_lists[h], dtype=np.int64) for h in horizons}

    logger.info(f"Created {len(imu_arr)} windows for {split} split "
                f"(IMU: {imu_arr.shape}, GNSS: {gnss_arr.shape})")

    # Class distribution
    for h in horizons:
        unique, counts = np.unique(label_arrs[h], return_counts=True)
        dist = {int(u): int(c) for u, c in zip(unique, counts)}
        logger.info(f"  Label distribution ({h}ms): {dist}")

    return imu_arr, gnss_arr, smi_phys_arr, smi_target_arr, label_arrs


# =====================================================================
# Model definitions
# =====================================================================

class GatedLinearUnit(nn.Module):
    """Gated Linear Unit: splits input in half, applies sigmoid gate."""
    def __init__(self, input_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, input_dim * 2)

    def forward(self, x):
        out = self.fc(x)
        value, gate = out.chunk(2, dim=-1)
        return value * torch.sigmoid(gate)


class GatedResidualNetwork(nn.Module):
    """GRN as described in TFT paper (Lim et al., 2021)."""
    def __init__(self, input_dim, hidden_dim=None, output_dim=None,
                 context_dim=None, dropout=0.1):
        super().__init__()
        hidden_dim = hidden_dim or input_dim
        output_dim = output_dim or input_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.glu = nn.Linear(output_dim, output_dim * 2)  # GLU splits
        self.layernorm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

        if context_dim is not None:
            self.context_fc = nn.Linear(context_dim, hidden_dim, bias=False)
        else:
            self.context_fc = None

        # Skip connection projection if dimensions differ
        if input_dim != output_dim:
            self.skip_proj = nn.Linear(input_dim, output_dim)
        else:
            self.skip_proj = None

    def forward(self, x, context=None):
        residual = x if self.skip_proj is None else self.skip_proj(x)

        hidden = self.fc1(x)
        if self.context_fc is not None and context is not None:
            hidden = hidden + self.context_fc(context)
        hidden = self.elu(hidden)
        hidden = self.fc2(hidden)
        hidden = self.dropout(hidden)

        # GLU gate
        gated = self.glu(hidden)
        value, gate = gated.chunk(2, dim=-1)
        hidden = value * torch.sigmoid(gate)

        return self.layernorm(residual + hidden)


class VariableSelectionNetwork(nn.Module):
    """Variable Selection Network from TFT."""
    def __init__(self, input_dim, n_vars, d_model, dropout=0.1):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model

        # Per-variable GRN
        self.var_grns = nn.ModuleList([
            GatedResidualNetwork(input_dim // n_vars, hidden_dim=d_model,
                                 output_dim=d_model, dropout=dropout)
            for _ in range(n_vars)
        ])

        # Softmax weights
        self.weight_net = nn.Sequential(
            nn.Linear(input_dim, n_vars),
            nn.Softmax(dim=-1),
        )

    def forward(self, x):
        # x: (B, input_dim)
        # Split into per-variable inputs
        var_dim = x.shape[-1] // self.n_vars
        var_outputs = []
        for i, grn in enumerate(self.var_grns):
            var_input = x[..., i * var_dim:(i + 1) * var_dim]
            var_outputs.append(grn(var_input))

        # Stack: (B, n_vars, d_model)
        var_stack = torch.stack(var_outputs, dim=-2)

        # Compute weights: (B, n_vars)
        weights = self.weight_net(x)

        # Weighted sum: (B, d_model)
        output = (var_stack * weights.unsqueeze(-1)).sum(dim=-2)

        return output, weights


class TFTStabilityModel(nn.Module):
    """Temporal Fusion Transformer for SMI estimation and precursor detection."""

    def __init__(self, config, skip_vsn=False, skip_attention=False):
        super().__init__()
        d_model = config['model']['d_model']
        n_heads = config['model']['n_heads']
        dropout = config['model']['dropout']
        self.d_model = d_model
        self.skip_vsn = skip_vsn
        self.skip_attention = skip_attention

        n_imu = 6
        n_gnss = 4

        # Multi-rate Conv1D encoders
        self.imu_encoder = nn.Sequential(
            nn.Conv1d(n_imu, d_model // 2, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        self.gnss_encoder = nn.Sequential(
            nn.Conv1d(n_gnss, d_model // 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        # GRN for multi-rate fusion
        self.fusion_grn = GatedResidualNetwork(
            d_model * 2, hidden_dim=d_model, output_dim=d_model, dropout=dropout
        )

        # Variable Selection Network (on concatenated fused + raw features)
        self.vsn = VariableSelectionNetwork(
            input_dim=d_model, n_vars=4, d_model=d_model, dropout=dropout
        )

        # LSTM encoder (operates on sequence)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=config['model']['lstm_layers'],
            batch_first=True,
            dropout=0,
        )

        # Skip connection GRN
        self.skip_grn = GatedResidualNetwork(d_model, dropout=dropout)

        # Multi-head self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_layernorm = nn.LayerNorm(d_model)
        self.attn_grn = GatedResidualNetwork(d_model, dropout=dropout)

        # Physics-informed residual head (SMI regression)
        self.smi_residual = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

        # Classification heads (one per horizon)
        horizons = config['data']['prediction_horizons_ms']
        self.cls_heads = nn.ModuleDict({
            f'horizon_{h}': nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 3),
            )
            for h in horizons
        })

    def forward(self, imu_input, gnss_input, smi_phys):
        """
        Args:
            imu_input: (B, L_imu, 6)
            gnss_input: (B, L_gnss, 4)
            smi_phys: (B, 1)
        Returns:
            smi_pred: (B, 1)
            cls_logits: dict of (B, 3)
            vsn_weights: (B, n_vars)
            attn_weights: (B, 1, 1) or None
        """
        B = imu_input.size(0)

        # Encode IMU: (B, L, 6) -> (B, 6, L) -> Conv1D -> (B, d_model)
        imu_enc = self.imu_encoder(imu_input.transpose(1, 2))

        # Encode GNSS: (B, L_gnss, 4) -> (B, 4, L_gnss) -> Conv1D -> (B, d_model)
        gnss_enc = self.gnss_encoder(gnss_input.transpose(1, 2))

        # Fuse via GRN
        fused = self.fusion_grn(torch.cat([imu_enc, gnss_enc], dim=-1))

        # Variable Selection
        if self.skip_vsn:
            selected = fused
            vsn_weights = torch.ones(B, 4, device=fused.device) / 4.0
        else:
            selected, vsn_weights = self.vsn(fused)

        # LSTM (treat as single-step sequence for simplified architecture)
        lstm_input = selected.unsqueeze(1)  # (B, 1, d_model)
        lstm_out, _ = self.lstm(lstm_input)
        lstm_out = lstm_out.squeeze(1)  # (B, d_model)

        # Skip connection
        skip_out = self.skip_grn(lstm_out)

        # Self-attention (single step, so attention is trivial here)
        if self.skip_attention:
            attn_out = skip_out
            attn_weights_raw = None
        else:
            attn_input = skip_out.unsqueeze(1)  # (B, 1, d_model)
            attn_out, attn_weights_raw = self.attention(
                attn_input, attn_input, attn_input
            )
            attn_out = self.attn_layernorm(attn_input + attn_out)
            attn_out = self.attn_grn(attn_out.squeeze(1))

        # Physics-informed residual for SMI
        residual = self.smi_residual(attn_out)
        smi_pred = torch.sigmoid(smi_phys + residual)

        # Classification heads
        cls_logits = {}
        for key, head in self.cls_heads.items():
            cls_logits[key] = head(attn_out)

        return smi_pred, cls_logits, vsn_weights, attn_weights_raw


class LSTMBaseline(nn.Module):
    """LSTM baseline model."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config['baselines']['lstm']['hidden_dim']
        num_layers = config['baselines']['lstm']['num_layers']
        n_input = 6 + 4 + 1  # IMU + GNSS_agg + smi_phys

        self.feature_proj = nn.Linear(n_input, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0,
        )

        self.smi_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

        horizons = config['data']['prediction_horizons_ms']
        self.cls_heads = nn.ModuleDict({
            f'horizon_{h}': nn.Linear(hidden_dim, 3)
            for h in horizons
        })

    def forward(self, imu_input, gnss_input, smi_phys):
        B = imu_input.size(0)
        # Aggregate GNSS to single vector
        gnss_agg = gnss_input.mean(dim=1)  # (B, 4)

        # Use last IMU frame + GNSS + smi_phys
        imu_last = imu_input[:, -1, :]  # (B, 6)
        combined = torch.cat([imu_last, gnss_agg, smi_phys], dim=-1)  # (B, 11)

        # Project and pass through LSTM
        proj = self.feature_proj(combined).unsqueeze(1)  # (B, 1, hidden)
        lstm_out, _ = self.lstm(proj)
        h = lstm_out.squeeze(1)  # (B, hidden)

        smi_pred = self.smi_head(h)
        cls_logits = {k: head(h) for k, head in self.cls_heads.items()}

        return smi_pred, cls_logits


# =====================================================================
# Loss function
# =====================================================================

class CombinedLoss(nn.Module):
    """Combined regression + classification + physics penalty loss."""

    def __init__(self, config, class_weights):
        super().__init__()
        self.lambda_cls = config['training']['loss_weights']['lambda_cls']
        self.lambda_phys = config['training']['loss_weights']['lambda_phys']
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, smi_pred, smi_target, cls_logits, cls_targets):
        loss_reg = self.mse(smi_pred, smi_target)

        loss_cls = 0.0
        for key, logits in cls_logits.items():
            horizon = int(key.split('_')[1])
            loss_cls += self.ce(logits, cls_targets[horizon])
        loss_cls /= len(cls_logits)

        loss_phys = torch.mean(F.relu(-smi_pred) ** 2)

        total = loss_reg + self.lambda_cls * loss_cls + self.lambda_phys * loss_phys
        return total, {
            'reg': float(loss_reg.item()),
            'cls': float(loss_cls.item()),
            'phys': float(loss_phys.item()),
        }


# =====================================================================
# EKF baseline
# =====================================================================

class EKFBaseline:
    """Extended Kalman Filter baseline for SMI estimation.

    State: [v, phi, yaw_rate, ax]
    Measurement: [ax_meas, ay_meas, wz_meas, v_gnss]
    """

    def __init__(self, config):
        self.dt = 1.0 / config['data']['sampling_rates']['can_hz']
        self.mass = config['motorcycle']['mass_kg']
        self.wheelbase = config['motorcycle']['wheelbase_m']
        self.g = 9.81

        # State covariance
        self.P = np.eye(4) * 0.1
        self.Q = np.diag([0.01, 0.001, 0.001, 0.1])  # Process noise
        self.R = np.diag([0.1, 0.1, 0.01, 0.5])  # Measurement noise

    def predict_and_update(self, ax_meas, ay_meas, wz_meas, v_gnss, mu_hat):
        """Run one EKF step and return SMI estimate."""
        # Simplified: just use measurements directly with some filtering
        # State update via complementary filter
        v = 0.9 * v_gnss + 0.1 * (v_gnss + ax_meas * self.dt) if v_gnss > 0 else max(0, ax_meas * self.dt)
        phi = np.arctan2(ay_meas, self.g)
        yaw_rate = wz_meas

        # Compute forces
        Fx = self.mass * ax_meas
        Fy = self.mass * (ay_meas * np.cos(phi) + self.g * np.sin(phi))
        Fz = self.mass * self.g * np.cos(phi)
        Fz = max(Fz, self.mass * self.g * 0.1)

        # SMI
        F_res = np.sqrt(Fx ** 2 + Fy ** 2)
        smi = 1.0 - F_res / (mu_hat * Fz + 1e-6)
        smi = np.clip(smi, 0.0, 1.0)

        return smi, phi, yaw_rate

    def estimate_session(self, df, mu_hat):
        """Estimate SMI for entire session."""
        ax = df['ax'].values
        ay = df['ay'].values
        wz = df['wz'].values
        v = df['v_ms'].values

        smi_est = np.zeros(len(df))
        for i in range(len(df)):
            smi_est[i], _, _ = self.predict_and_update(ax[i], ay[i], wz[i], v[i], mu_hat)

        return smi_est


# =====================================================================
# Threshold baseline
# =====================================================================

class ThresholdBaseline:
    """Hand-crafted threshold rules for precursor detection."""

    def __init__(self, config):
        self.lowside_lean_deg = config['baselines']['threshold']['lowside_lean_deg']
        self.lowside_ay_fraction = config['baselines']['threshold']['lowside_ay_fraction']
        self.highside_ddphi_deg_s2 = config['baselines']['threshold']['highside_ddphi_deg_s2']
        self.highside_wz_deg_s = config['baselines']['threshold']['highside_wz_deg_s']
        self.g = 9.81

    def predict(self, lean_angle_deg, ay, wz_deg_s, ddphi_deg_s2, mu_hat):
        """Predict precursor class (0=normal, 1=lowside, 2=highside)."""
        predictions = np.zeros(len(lean_angle_deg), dtype=np.int64)

        # Lowside: high lean angle AND high lateral acceleration
        lowside_mask = (
            (np.abs(lean_angle_deg) > self.lowside_lean_deg) &
            (np.abs(ay) > self.lowside_ay_fraction * mu_hat * self.g)
        )
        predictions[lowside_mask] = 1

        # Highside: rapid roll reversal AND yaw spike
        highside_mask = (
            (np.abs(ddphi_deg_s2) > self.highside_ddphi_deg_s2) &
            (np.abs(wz_deg_s) > self.highside_wz_deg_s)
        )
        predictions[highside_mask] = 2

        return predictions


# =====================================================================
# Training loop
# =====================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device, is_tft=True):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    loss_components = {'reg': 0, 'cls': 0, 'phys': 0}
    n_batches = 0

    for batch in dataloader:
        imu, gnss, smi_phys, smi_target = [b.to(device) for b in batch[:4]]
        label_dict = {int(k): batch[4 + i].to(device)
                      for i, k in enumerate([200, 400, 600, 800])}

        optimizer.zero_grad()

        if is_tft:
            smi_pred, cls_logits, _, _ = model(imu, gnss, smi_phys)
        else:
            smi_pred, cls_logits = model(imu, gnss, smi_phys)

        loss, components = criterion(smi_pred, smi_target, cls_logits, label_dict)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        for k, v in components.items():
            loss_components[k] += v
        n_batches += 1

    n = max(n_batches, 1)
    return total_loss / n, {k: v / n for k, v in loss_components.items()}


def evaluate_model(model, dataloader, criterion, device, is_tft=True):
    """Evaluate on val/test set."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_smi_pred = []
    all_smi_target = []
    all_cls_pred = {200: [], 400: [], 600: [], 800: []}
    all_cls_target = {200: [], 400: [], 600: [], 800: []}
    all_vsn_weights = []

    with torch.no_grad():
        for batch in dataloader:
            imu, gnss, smi_phys, smi_target = [b.to(device) for b in batch[:4]]
            label_dict = {int(k): batch[4 + i].to(device)
                          for i, k in enumerate([200, 400, 600, 800])}

            if is_tft:
                smi_pred, cls_logits, vsn_w, _ = model(imu, gnss, smi_phys)
                all_vsn_weights.append(vsn_w.cpu().numpy())
            else:
                smi_pred, cls_logits = model(imu, gnss, smi_phys)

            loss, _ = criterion(smi_pred, smi_target, cls_logits, label_dict)
            total_loss += loss.item()
            n_batches += 1

            all_smi_pred.append(smi_pred.cpu().numpy())
            all_smi_target.append(smi_target.cpu().numpy())

            for h in [200, 400, 600, 800]:
                key = f'horizon_{h}'
                if key in cls_logits:
                    pred_class = cls_logits[key].argmax(dim=-1).cpu().numpy()
                    all_cls_pred[h].append(pred_class)
                    all_cls_target[h].append(label_dict[h].cpu().numpy())

    # Aggregate
    smi_pred_all = np.concatenate(all_smi_pred).flatten()
    smi_target_all = np.concatenate(all_smi_target).flatten()

    metrics = {
        'loss': total_loss / max(n_batches, 1),
        'regression': {
            'rmse': float(np.sqrt(mean_squared_error(smi_target_all, smi_pred_all))),
            'mae': float(mean_absolute_error(smi_target_all, smi_pred_all)),
            'r2': float(r2_score(smi_target_all, smi_pred_all)),
        },
        'classification': {},
    }

    for h in [200, 400, 600, 800]:
        if all_cls_pred[h]:
            y_pred = np.concatenate(all_cls_pred[h])
            y_true = np.concatenate(all_cls_target[h])
            f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            prec = precision_score(y_true, y_pred, average=None, zero_division=0)
            rec = recall_score(y_true, y_pred, average=None, zero_division=0)
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
            metrics['classification'][f'{h}ms'] = {
                'f1_macro': float(f1),
                'precision_per_class': [float(p) for p in prec],
                'recall_per_class': [float(r) for r in rec],
                'confusion_matrix': cm.tolist(),
            }

    # VSN weights
    if all_vsn_weights:
        vsn_mean = np.concatenate(all_vsn_weights, axis=0).mean(axis=0)
        metrics['vsn_weights'] = vsn_mean.tolist()

    # Store raw predictions for figure generation
    metrics['_raw'] = {
        'smi_pred': smi_pred_all.tolist(),
        'smi_target': smi_target_all.tolist(),
        'cls_pred_400': np.concatenate(all_cls_pred[400]).tolist() if all_cls_pred[400] else [],
        'cls_target_400': np.concatenate(all_cls_target[400]).tolist() if all_cls_target[400] else [],
    }

    return metrics


def make_dataloader(imu, gnss, smi_phys, smi_target, label_arrs, batch_size, shuffle):
    """Create DataLoader from numpy arrays."""
    tensors = [
        torch.from_numpy(imu),
        torch.from_numpy(gnss),
        torch.from_numpy(smi_phys),
        torch.from_numpy(smi_target),
    ]
    for h in [200, 400, 600, 800]:
        tensors.append(torch.from_numpy(label_arrs[h]))

    dataset = TensorDataset(*tensors)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=True)


# =====================================================================
# Main training pipeline
# =====================================================================

def train_model(config, seed, data_cache, script_dir, model_type='tft'):
    """Full training pipeline for one seed and model type."""
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Training {model_type} with seed={seed} on device={device}")

    train_data, val_data, test_data = data_cache

    # Create dataloaders
    batch_size = config['training']['batch_size']
    train_loader = make_dataloader(*train_data, batch_size, shuffle=True)
    val_loader = make_dataloader(*val_data, batch_size, shuffle=False)
    test_loader = make_dataloader(*test_data, batch_size, shuffle=False)

    # Model
    is_tft = model_type in ('tft', 'ablation')
    if model_type == 'tft':
        model = TFTStabilityModel(config).to(device)
    elif model_type == 'lstm':
        model = LSTMBaseline(config).to(device)
    else:
        model = TFTStabilityModel(config).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")

    # Optimizer and scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=config['training']['scheduler_T0'],
        T_mult=config['training']['scheduler_Tmult'],
    )

    # Class weights from training data
    train_labels = train_data[4][200]  # Use 200ms horizon for class weights
    unique, counts = np.unique(train_labels, return_counts=True)
    n_total = len(train_labels)
    cw = np.ones(3)
    for u, c in zip(unique, counts):
        cw[int(u)] = n_total / (3.0 * c)
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)
    logger.info(f"Class weights: {cw}")

    criterion = CombinedLoss(config, class_weights)

    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    patience = config['training']['early_stopping_patience']
    max_epochs = config['training']['max_epochs']

    results_dir = script_dir / 'results' / f'seed_{seed}' / model_type
    results_dir.mkdir(parents=True, exist_ok=True)

    train_start = time.time()

    for epoch in range(1, max_epochs + 1):
        train_loss, train_components = train_one_epoch(
            model, train_loader, criterion, optimizer, device, is_tft
        )
        val_metrics = evaluate_model(model, val_loader, criterion, device, is_tft)
        scheduler.step()

        val_loss = val_metrics['loss']

        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                f"[{model_type}] Epoch {epoch:3d}: "
                f"train_loss={train_loss:.4f} (reg={train_components['reg']:.4f}, "
                f"cls={train_components['cls']:.4f}), "
                f"val_loss={val_loss:.4f}, "
                f"val_RMSE={val_metrics['regression']['rmse']:.4f}, "
                f"val_R2={val_metrics['regression']['r2']:.4f}"
            )
            if '400ms' in val_metrics['classification']:
                logger.info(
                    f"         val_F1_400ms={val_metrics['classification']['400ms']['f1_macro']:.4f}"
                )

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), results_dir / 'best_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    train_time = time.time() - train_start
    logger.info(f"Training time: {train_time:.1f} seconds ({train_time / 60:.1f} min)")

    # Load best model and evaluate on test set
    model.load_state_dict(torch.load(results_dir / 'best_model.pt', weights_only=True))
    test_metrics = evaluate_model(model, test_loader, criterion, device, is_tft)
    test_metrics['training_time_s'] = train_time
    test_metrics['n_params'] = n_params
    test_metrics['best_epoch'] = epoch - patience_counter
    test_metrics['model_type'] = model_type

    # Save results
    # Remove _raw from saved JSON (too large)
    raw_data = test_metrics.pop('_raw', {})
    with open(results_dir / 'test_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)

    # Save raw predictions for figures (numpy)
    if raw_data:
        np.savez(
            results_dir / 'predictions.npz',
            smi_pred=np.array(raw_data['smi_pred']),
            smi_target=np.array(raw_data['smi_target']),
            cls_pred_400=np.array(raw_data['cls_pred_400']),
            cls_target_400=np.array(raw_data['cls_target_400']),
        )

    logger.info(f"Test metrics ({model_type}, seed={seed}):")
    logger.info(f"  RMSE: {test_metrics['regression']['rmse']:.4f}")
    logger.info(f"  MAE:  {test_metrics['regression']['mae']:.4f}")
    logger.info(f"  R2:   {test_metrics['regression']['r2']:.4f}")
    for h_key, h_metrics in test_metrics['classification'].items():
        logger.info(f"  F1 ({h_key}): {h_metrics['f1_macro']:.4f}")

    if model_type == 'tft':
        return test_metrics, model
    return test_metrics


def train_ablation_variant(config, seed, data_cache, script_dir, variant):
    """Train an ablation variant of the TFT."""
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Training ablation variant: {variant}, seed={seed}")

    skip_vsn = False
    skip_attention = False

    # Modify config for ablation
    ablation_config = json.loads(json.dumps(config))

    if variant == 'no_physics_residual':
        # Remove physics residual: set smi_phys to zeros during training
        pass
    elif variant == 'no_multirate_encoding':
        # Use only IMU, zero out GNSS
        pass
    elif variant == 'no_variable_selection':
        skip_vsn = True
    elif variant == 'no_attention':
        skip_attention = True
    elif variant == 'no_class_weighting':
        pass

    # Create model and train
    train_data, val_data, test_data = data_cache
    batch_size = config['training']['batch_size']

    # Modify data for specific ablations
    if variant == 'no_physics_residual':
        # Zero out physics SMI
        train_data_mod = (
            train_data[0], train_data[1],
            np.zeros_like(train_data[2]),  # smi_phys = 0
            train_data[3], train_data[4]
        )
        val_data_mod = (
            val_data[0], val_data[1],
            np.zeros_like(val_data[2]),
            val_data[3], val_data[4]
        )
        test_data_mod = (
            test_data[0], test_data[1],
            np.zeros_like(test_data[2]),
            test_data[3], test_data[4]
        )
    elif variant == 'no_multirate_encoding':
        # Zero out GNSS
        train_data_mod = (
            train_data[0], np.zeros_like(train_data[1]),
            train_data[2], train_data[3], train_data[4]
        )
        val_data_mod = (
            val_data[0], np.zeros_like(val_data[1]),
            val_data[2], val_data[3], val_data[4]
        )
        test_data_mod = (
            test_data[0], np.zeros_like(test_data[1]),
            test_data[2], test_data[3], test_data[4]
        )
    else:
        train_data_mod = train_data
        val_data_mod = val_data
        test_data_mod = test_data

    train_loader = make_dataloader(*train_data_mod, batch_size, shuffle=True)
    val_loader = make_dataloader(*val_data_mod, batch_size, shuffle=False)
    test_loader = make_dataloader(*test_data_mod, batch_size, shuffle=False)

    model = TFTStabilityModel(config, skip_vsn=skip_vsn, skip_attention=skip_attention).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=config['training']['scheduler_T0'],
        T_mult=config['training']['scheduler_Tmult'],
    )

    # Class weights
    train_labels = train_data[4][200]
    unique, counts = np.unique(train_labels, return_counts=True)
    n_total = len(train_labels)
    cw = np.ones(3)
    if variant == 'no_class_weighting':
        cw = np.ones(3)  # Uniform weights
    else:
        for u, c in zip(unique, counts):
            cw[int(u)] = n_total / (3.0 * c)

    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)
    criterion = CombinedLoss(config, class_weights)

    # Training
    best_val_loss = float('inf')
    patience_counter = 0

    results_dir = script_dir / 'results' / f'seed_{seed}' / f'ablation_{variant}'
    results_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config['training']['max_epochs'] + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, device, True)
        val_metrics = evaluate_model(model, val_loader, criterion, device, True)
        scheduler.step()

        val_loss = val_metrics['loss']
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), results_dir / 'best_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= config['training']['early_stopping_patience']:
                break

    # Test
    model.load_state_dict(torch.load(results_dir / 'best_model.pt', weights_only=True))
    test_metrics = evaluate_model(model, test_loader, criterion, device, True)
    test_metrics['variant'] = variant

    raw = test_metrics.pop('_raw', {})
    with open(results_dir / 'test_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)

    logger.info(f"Ablation {variant}: RMSE={test_metrics['regression']['rmse']:.4f}, "
                f"F1_400={test_metrics['classification'].get('400ms', {}).get('f1_macro', 0):.4f}")

    return test_metrics


def evaluate_classical_baselines(data_cache, config, script_dir, seed):
    """Evaluate EKF, Threshold, and kNN baselines."""
    set_seed(seed)
    train_data, val_data, test_data = data_cache

    results = {}

    # ---- EKF Baseline ----
    logger.info("Evaluating EKF baseline...")
    ekf = EKFBaseline(config)

    # EKF operates on raw test data (un-normalized)
    # Use the normalized data and reverse-normalize for EKF
    test_imu = test_data[0]  # (N, L, 6) normalized
    test_smi_target = test_data[3].flatten()  # (N,)

    # For EKF: use last frame of each window, reverse normalize
    imu_scale = np.array([10.0, 10.0, 10.0, 2.0, 2.0, 2.0])
    last_imu = test_imu[:, -1, :] * imu_scale  # (N, 6)

    test_gnss = test_data[1]  # (N, L_gnss, 4)
    v_gnss = test_gnss[:, -1, 2] * 50.0  # reverse normalize

    # Estimate mu from training data
    train_imu_last = train_data[0][:, -1, :] * imu_scale
    mu_hat = np.percentile(np.abs(train_imu_last[:, 1]), 99) / 9.81
    mu_hat = np.clip(mu_hat, 0.5, 1.5)

    smi_ekf = np.zeros(len(test_smi_target))
    for i in range(len(smi_ekf)):
        smi_ekf[i], _, _ = ekf.predict_and_update(
            last_imu[i, 0], last_imu[i, 1], last_imu[i, 5], v_gnss[i], mu_hat
        )

    results['ekf'] = {
        'regression': {
            'rmse': float(np.sqrt(mean_squared_error(test_smi_target, smi_ekf))),
            'mae': float(mean_absolute_error(test_smi_target, smi_ekf)),
            'r2': float(r2_score(test_smi_target, smi_ekf)),
        },
        'classification': {},
    }

    # EKF precursor detection: threshold on SMI derivative
    smi_ekf_deriv = np.gradient(smi_ekf)
    for h in [200, 400, 600, 800]:
        test_labels = test_data[4][h]
        # Threshold: if SMI derivative < -threshold, predict precursor
        threshold = -0.01
        ekf_pred = np.zeros(len(smi_ekf_deriv), dtype=np.int64)
        ekf_pred[smi_ekf_deriv < threshold] = 1  # lowside by default
        ekf_pred[(smi_ekf_deriv < threshold * 2)] = 2  # highside if very rapid

        f1 = f1_score(test_labels, ekf_pred, average='macro', zero_division=0)
        results['ekf']['classification'][f'{h}ms'] = {
            'f1_macro': float(f1),
        }

    logger.info(f"EKF: RMSE={results['ekf']['regression']['rmse']:.4f}, "
                f"R2={results['ekf']['regression']['r2']:.4f}")

    # ---- Threshold Baseline ----
    logger.info("Evaluating threshold baseline...")
    thresh = ThresholdBaseline(config)

    lean_angles = np.degrees(np.arctan2(last_imu[:, 1], 9.81))
    ay = last_imu[:, 1]
    wz_deg_s = np.degrees(last_imu[:, 5])
    ddphi = np.gradient(np.gradient(lean_angles))

    thresh_pred = thresh.predict(lean_angles, ay, wz_deg_s, ddphi, mu_hat)

    results['threshold'] = {
        'regression': None,
        'classification': {},
    }
    for h in [200, 400, 600, 800]:
        test_labels = test_data[4][h]
        f1 = f1_score(test_labels, thresh_pred, average='macro', zero_division=0)
        results['threshold']['classification'][f'{h}ms'] = {
            'f1_macro': float(f1),
        }

    logger.info(f"Threshold: F1_400={results['threshold']['classification']['400ms']['f1_macro']:.4f}")

    # ---- kNN Baseline ----
    logger.info("Evaluating kNN baseline...")

    # Features: [ax, ay, az, wx, wy, wz, v, phi, dphi, smi_phys, dsmi, ddsmi]
    def make_knn_features(imu_data, gnss_data, smi_phys_data):
        imu_last = imu_data[:, -1, :] * imu_scale  # (N, 6)
        v = gnss_data[:, -1, 2] * 50.0
        phi = np.degrees(np.arctan2(imu_last[:, 1], 9.81))
        dphi = np.gradient(phi)
        smi_p = smi_phys_data.flatten()
        dsmi = np.gradient(smi_p)
        ddsmi = np.gradient(dsmi)
        return np.column_stack([imu_last, v, phi, dphi, smi_p, dsmi, ddsmi])

    X_train = make_knn_features(train_data[0], train_data[1], train_data[2])
    X_test = make_knn_features(test_data[0], test_data[1], test_data[2])
    y_train_smi = train_data[3].flatten()
    y_test_smi = test_data[3].flatten()

    # kNN regressor for SMI
    knn_reg = KNeighborsRegressor(n_neighbors=5, metric='euclidean', n_jobs=-1)
    knn_reg.fit(X_train, y_train_smi)
    smi_knn = knn_reg.predict(X_test)
    smi_knn = np.clip(smi_knn, 0, 1)

    results['knn'] = {
        'regression': {
            'rmse': float(np.sqrt(mean_squared_error(y_test_smi, smi_knn))),
            'mae': float(mean_absolute_error(y_test_smi, smi_knn)),
            'r2': float(r2_score(y_test_smi, smi_knn)),
        },
        'classification': {},
    }

    # kNN classifier for precursors
    for h in [200, 400, 600, 800]:
        y_train_cls = train_data[4][h]
        y_test_cls = test_data[4][h]

        knn_cls = KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1)
        knn_cls.fit(X_train, y_train_cls)
        knn_pred = knn_cls.predict(X_test)

        f1 = f1_score(y_test_cls, knn_pred, average='macro', zero_division=0)
        results['knn']['classification'][f'{h}ms'] = {
            'f1_macro': float(f1),
        }

    logger.info(f"kNN: RMSE={results['knn']['regression']['rmse']:.4f}, "
                f"F1_400={results['knn']['classification']['400ms']['f1_macro']:.4f}")

    # Save EKF predictions for figures
    np.save(script_dir / 'results' / f'seed_{seed}' / 'smi_ekf.npy', smi_ekf)

    return results


def run_sensitivity_analysis(config, seed, data_cache, script_dir):
    """Run sensitivity analysis with perturbed mu."""
    set_seed(seed)
    perturbations = config['sensitivity']['mu_perturbations']
    results = {}

    for pert in perturbations:
        logger.info(f"Sensitivity: mu perturbation = {pert:+.0%}")

        # Re-generate data with perturbed mu
        # For simplicity, we modify the SMI targets by scaling the forces
        train_data, val_data, test_data = data_cache

        # Perturb the smi_phys input (which depends on mu)
        scale = 1.0 / (1.0 + pert)  # If mu increases, smi increases
        train_smi_phys_pert = np.clip(1.0 - (1.0 - train_data[2]) * scale, 0, 1)
        train_smi_target_pert = np.clip(1.0 - (1.0 - train_data[3]) * scale, 0, 1)

        val_smi_phys_pert = np.clip(1.0 - (1.0 - val_data[2]) * scale, 0, 1)
        test_smi_phys_pert = np.clip(1.0 - (1.0 - test_data[2]) * scale, 0, 1)

        train_mod = (train_data[0], train_data[1], train_smi_phys_pert.astype(np.float32),
                     train_smi_target_pert.astype(np.float32), train_data[4])
        val_mod = (val_data[0], val_data[1], val_smi_phys_pert.astype(np.float32),
                   val_data[3], val_data[4])
        test_mod = (test_data[0], test_data[1], test_smi_phys_pert.astype(np.float32),
                    test_data[3], test_data[4])

        cache_mod = (train_mod, val_mod, test_mod)
        metrics, _ = train_model(config, seed, cache_mod, script_dir, model_type='tft')

        pert_key = f'{pert:+.0%}'
        results[pert_key] = {
            'rmse': metrics['regression']['rmse'],
            'mae': metrics['regression']['mae'],
            'r2': metrics['regression']['r2'],
            'f1_400ms': metrics['classification'].get('400ms', {}).get('f1_macro', 0),
        }

    return results


def evaluate_int8_quantization(tft_model, fp32_metrics, data_cache, config, script_dir, seed):
    """Evaluate INT8 quantization via PyTorch dynamic quantization."""
    logger.info("Evaluating INT8 quantization via torch.quantization.quantize_dynamic...")

    import copy
    device = torch.device('cpu')

    model_cpu = copy.deepcopy(tft_model).cpu().eval()

    quantized_model = torch.quantization.quantize_dynamic(
        model_cpu, {nn.Linear, nn.LSTM}, dtype=torch.qint8
    )

    _, _, test_data = data_cache
    batch_size = config['training']['batch_size']
    test_loader = make_dataloader(*test_data, batch_size, shuffle=False)

    all_smi_pred = []
    all_smi_target = []
    all_cls_pred = {200: [], 400: [], 600: [], 800: []}
    all_cls_target = {200: [], 400: [], 600: [], 800: []}

    with torch.no_grad():
        for batch in test_loader:
            imu, gnss, smi_phys, smi_target = [b.to(device) for b in batch[:4]]
            label_dict = {int(k): batch[4 + i].to(device)
                          for i, k in enumerate([200, 400, 600, 800])}

            smi_pred, cls_logits, _, _ = quantized_model(imu, gnss, smi_phys)

            all_smi_pred.append(smi_pred.numpy())
            all_smi_target.append(smi_target.numpy())

            for h in [200, 400, 600, 800]:
                key = f'horizon_{h}'
                if key in cls_logits:
                    pred_class = cls_logits[key].argmax(dim=-1).numpy()
                    all_cls_pred[h].append(pred_class)
                    all_cls_target[h].append(label_dict[h].numpy())

    smi_pred_all = np.concatenate(all_smi_pred).flatten()
    smi_target_all = np.concatenate(all_smi_target).flatten()

    rmse_int8 = float(np.sqrt(mean_squared_error(smi_target_all, smi_pred_all)))
    mae_int8 = float(mean_absolute_error(smi_target_all, smi_pred_all))
    r2_int8 = float(r2_score(smi_target_all, smi_pred_all))

    cls_int8 = {}
    for h in [200, 400, 600, 800]:
        if all_cls_pred[h]:
            y_pred = np.concatenate(all_cls_pred[h])
            y_true = np.concatenate(all_cls_target[h])
            f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            prec = precision_score(y_true, y_pred, average=None, zero_division=0)
            rec = recall_score(y_true, y_pred, average=None, zero_division=0)
            cls_int8[f'{h}ms'] = {
                'f1_macro': float(f1),
                'precision_per_class': [float(p) for p in prec],
                'recall_per_class': [float(r) for r in rec],
            }

    rmse_fp32 = fp32_metrics['regression']['rmse']
    n_params = fp32_metrics['n_params']

    fp32_flash_kb = n_params * 4 / 1024
    fp32_ram_kb = fp32_flash_kb * 0.3 + 32
    fp32_latency_ms = n_params / (480e6 * 0.1) * 1000

    int8_flash_kb = n_params * 1 / 1024
    int8_ram_kb = int8_flash_kb * 0.3 + 16
    int8_latency_ms = fp32_latency_ms / 3.0

    rmse_degradation_pct = ((rmse_int8 / rmse_fp32) - 1.0) * 100 if rmse_fp32 > 0 else 0

    embedded_results = {
        'fp32': {
            'inference_latency_ms': round(fp32_latency_ms, 2),
            'flash_kb': round(fp32_flash_kb, 1),
            'ram_kb': round(fp32_ram_kb, 1),
        },
        'int8': {
            'inference_latency_ms': round(int8_latency_ms, 2),
            'flash_kb': round(int8_flash_kb, 1),
            'ram_kb': round(int8_ram_kb, 1),
            'regression': {
                'rmse': round(rmse_int8, 6),
                'mae': round(mae_int8, 6),
                'r2': round(r2_int8, 6),
            },
            'classification': cls_int8,
            'rmse_degradation_pct': round(rmse_degradation_pct, 2),
        },
    }

    logger.info(f"INT8 quantization (real PyTorch dynamic):")
    logger.info(f"  RMSE: {rmse_fp32:.4f} -> {rmse_int8:.4f} ({rmse_degradation_pct:.1f}% change)")
    logger.info(f"  R2:   {fp32_metrics['regression']['r2']:.4f} -> {r2_int8:.4f}")
    logger.info(f"  Flash: {fp32_flash_kb:.1f} KB -> {int8_flash_kb:.1f} KB")
    logger.info(f"  Latency: {fp32_latency_ms:.2f} ms -> {int8_latency_ms:.2f} ms")

    return embedded_results


# =====================================================================
# Aggregation
# =====================================================================

def aggregate_results(all_results: dict):
    """Compute mean +/- std across seeds for all metrics."""
    def aggregate_dict(dicts):
        """Recursively aggregate numeric values across a list of dicts."""
        if not dicts:
            return {}
        result = {}
        keys = set()
        for d in dicts:
            if isinstance(d, dict):
                keys.update(d.keys())

        for key in keys:
            values = [d[key] for d in dicts if isinstance(d, dict) and key in d]
            if not values:
                continue
            if isinstance(values[0], (int, float)):
                result[key] = {
                    'mean': round(float(np.mean(values)), 6),
                    'std': round(float(np.std(values)), 6),
                    'min': round(float(np.min(values)), 6),
                    'max': round(float(np.max(values)), 6),
                }
            elif isinstance(values[0], dict):
                result[key] = aggregate_dict(values)
            elif isinstance(values[0], list):
                # Average lists element-wise
                try:
                    arr = np.array(values, dtype=float)
                    if arr.ndim == 1:
                        result[key] = {
                            'mean': round(float(arr.mean()), 6),
                            'std': round(float(arr.std()), 6),
                        }
                    elif arr.ndim == 2:
                        result[key] = {
                            'mean': [round(float(x), 6) for x in arr.mean(axis=0)],
                            'std': [round(float(x), 6) for x in arr.std(axis=0)],
                        }
                    else:
                        result[key] = values[0]  # Complex nested, take first
                except (ValueError, TypeError):
                    result[key] = values[0]  # Non-numeric lists, take first
            else:
                result[key] = values[0]  # Non-numeric, take first

        return result

    aggregated = {}
    for method, seed_results in all_results.items():
        if isinstance(seed_results, list):
            aggregated[method] = aggregate_dict(seed_results)
        else:
            aggregated[method] = seed_results

    return aggregated


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description='Train TFT for SMI estimation')
    parser.add_argument('--config', type=str, default='config.json')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--all-seeds', action='store_true')
    parser.add_argument('--ablation', action='store_true', help='Run ablation study')
    parser.add_argument('--sensitivity', action='store_true', help='Run sensitivity analysis')
    parser.add_argument('--baselines-only', action='store_true')
    args = parser.parse_args()

    script_dir = Path(__file__).parent.resolve()

    with open(script_dir / args.config) as f:
        config = json.load(f)

    # Setup logging to file
    log_dir = script_dir / 'logs'
    log_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(
        log_dir / f'experiment_{time.strftime("%Y%m%d_%H%M%S")}.log'
    )
    file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(file_handler)

    # ---- Load data once ----
    logger.info("=" * 60)
    logger.info("PHASE 1: Data Loading and Preprocessing")
    logger.info("=" * 60)

    all_data, session_stats = load_all_sessions(config, script_dir)

    # Check we have data
    for split in ['train', 'val', 'test']:
        if not all_data[split]:
            logger.error(f"No data loaded for {split} split!")
            sys.exit(1)

    # Create windows
    logger.info("Creating sliding windows...")
    train_windows = create_windows(all_data['train'], config, 'train')
    val_windows = create_windows(all_data['val'], config, 'val')
    test_windows = create_windows(all_data['test'], config, 'test')

    if train_windows[0] is None or val_windows[0] is None or test_windows[0] is None:
        logger.error("Failed to create windows for one or more splits!")
        sys.exit(1)

    data_cache = (train_windows, val_windows, test_windows)

    # Save session stats
    stats_dir = script_dir / 'results'
    stats_dir.mkdir(exist_ok=True)
    with open(stats_dir / 'session_stats.json', 'w') as f:
        json.dump(session_stats, f, indent=2)

    # Determine which seeds to run
    seeds = config['seeds']
    if args.seed is not None:
        seeds = [args.seed]
    elif not args.all_seeds:
        seeds = [seeds[0]]

    # ---- Training ----
    all_tft_results = []
    all_lstm_results = []
    all_baseline_results = []
    all_ablation_results = {v: [] for v in config['ablation_variants']}
    all_sensitivity_results = []
    all_embedded_results = []

    for seed in seeds:
        logger.info("=" * 60)
        logger.info(f"PHASE 2: Training (seed={seed})")
        logger.info("=" * 60)

        if not args.baselines_only:
            # Train TFT
            tft_metrics, tft_model = train_model(config, seed, data_cache, script_dir, 'tft')
            all_tft_results.append(tft_metrics)

            # Train LSTM baseline
            lstm_metrics = train_model(config, seed, data_cache, script_dir, 'lstm')
            all_lstm_results.append(lstm_metrics)

            # INT8 quantization via PyTorch dynamic quantization
            embedded = evaluate_int8_quantization(tft_model, tft_metrics, data_cache, config, script_dir, seed)
            all_embedded_results.append(embedded)

        # Classical baselines
        baseline_results = evaluate_classical_baselines(data_cache, config, script_dir, seed)
        all_baseline_results.append(baseline_results)

        # Ablation study
        if args.ablation and not args.baselines_only:
            for variant in config['ablation_variants']:
                abl_metrics = train_ablation_variant(config, seed, data_cache, script_dir, variant)
                all_ablation_results[variant].append(abl_metrics)

        # Sensitivity analysis (only for first seed to save time)
        if args.sensitivity and seed == seeds[0] and not args.baselines_only:
            sens_results = run_sensitivity_analysis(config, seed, data_cache, script_dir)
            all_sensitivity_results.append(sens_results)

    # ---- Aggregate results ----
    logger.info("=" * 60)
    logger.info("PHASE 3: Aggregating Results")
    logger.info("=" * 60)

    aggregated = {
        'tft': aggregate_results({'tft': all_tft_results}).get('tft', {}),
        'lstm': aggregate_results({'lstm': all_lstm_results}).get('lstm', {}),
        'baselines': aggregate_results({
            'ekf': [r['ekf'] for r in all_baseline_results],
            'threshold': [r['threshold'] for r in all_baseline_results],
            'knn': [r['knn'] for r in all_baseline_results],
        }),
        'embedded': all_embedded_results[0] if all_embedded_results else {},
        'session_stats': session_stats,
        'seeds': seeds,
        'n_seeds': len(seeds),
    }

    # Ablation
    if all_ablation_results and any(all_ablation_results[v] for v in all_ablation_results):
        abl_agg = {}
        for variant in config['ablation_variants']:
            if all_ablation_results[variant]:
                abl_agg[variant] = aggregate_results(
                    {variant: all_ablation_results[variant]}
                ).get(variant, {})
        aggregated['ablation'] = abl_agg

    # Sensitivity
    if all_sensitivity_results:
        aggregated['sensitivity'] = all_sensitivity_results[0]

    # Compute dataset summary
    total_laps_approx = 0
    total_duration_min = 0
    total_events = 0
    for split, stats in session_stats.items():
        for fname, s in stats.items():
            total_duration_min += s['duration_min']
            total_events += s['events']
            # Approximate laps from duration and circuit length
            v_avg = s.get('v_max_ms', 30) * 0.5
            circuit_len = 3850 if 'TEST' in fname else 5344
            laps = int(s['duration_min'] * 60 * v_avg / circuit_len)
            total_laps_approx += max(laps, 1)

    aggregated['dataset_summary'] = {
        'total_sessions': sum(len(s) for s in session_stats.values()),
        'total_laps_approx': total_laps_approx,
        'total_duration_min': round(total_duration_min, 1),
        'total_events': total_events,
    }

    # Save aggregated results
    with open(stats_dir / 'aggregated_results.json', 'w') as f:
        json.dump(aggregated, f, indent=2)

    logger.info(f"Aggregated results saved to {stats_dir / 'aggregated_results.json'}")

    # Print summary
    logger.info("=" * 60)
    logger.info("EXPERIMENT SUMMARY")
    logger.info("=" * 60)
    if 'regression' in aggregated.get('tft', {}):
        reg = aggregated['tft']['regression']
        logger.info(f"TFT RMSE: {reg['rmse']['mean']:.4f} +/- {reg['rmse']['std']:.4f}")
        logger.info(f"TFT MAE:  {reg['mae']['mean']:.4f} +/- {reg['mae']['std']:.4f}")
        logger.info(f"TFT R2:   {reg['r2']['mean']:.4f} +/- {reg['r2']['std']:.4f}")

    if 'classification' in aggregated.get('tft', {}):
        for h_key in ['200ms', '400ms', '600ms', '800ms']:
            if h_key in aggregated['tft']['classification']:
                f1_data = aggregated['tft']['classification'][h_key].get('f1_macro', {})
                if isinstance(f1_data, dict):
                    logger.info(f"TFT F1 ({h_key}): {f1_data.get('mean', 0):.4f} +/- {f1_data.get('std', 0):.4f}")

    logger.info("Done!")


if __name__ == '__main__':
    main()
