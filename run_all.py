#!/usr/bin/env python3
"""
run_all.py -- One-command orchestrator for all experiments.

Usage:
    python run_all.py                    # Full pipeline (all seeds + ablation)
    python run_all.py --skip-ablation    # Skip ablation study
    python run_all.py --seed 42          # Single seed only

Part of: 2026-stability-margin-motorcycle-mechatronics
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def run_command(cmd, description, timeout=3600):
    """Run a command, stream output, and check return code."""
    logger.info(f"\n{'=' * 60}")
    logger.info(f"STEP: {description}")
    logger.info(f"Command: {' '.join(cmd)}")
    logger.info(f"{'=' * 60}")

    start = time.time()
    result = subprocess.run(cmd, capture_output=False, text=True, timeout=timeout)
    elapsed = time.time() - start

    if result.returncode != 0:
        logger.error(f"FAILED after {elapsed:.1f}s (exit code {result.returncode})")
        return False
    else:
        logger.info(f"COMPLETED in {elapsed:.1f}s")
        return True


def main():
    parser = argparse.ArgumentParser(description='Run all experiments')
    parser.add_argument('--config', type=str, default='config.json')
    parser.add_argument('--skip-ablation', action='store_true')
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    script_dir = Path(__file__).parent.resolve()
    python = sys.executable
    config_path = str(script_dir / args.config)

    total_start = time.time()

    logger.info("=" * 60)
    logger.info("SMI-TFT EXPERIMENT SUITE")
    logger.info(f"Config: {config_path}")
    logger.info(f"Python: {python}")
    logger.info("=" * 60)

    # Step 1: Train TFT + LSTM + baselines
    train_cmd = [python, str(script_dir / 'train.py'), '--config', config_path]

    if args.seed is not None:
        train_cmd += ['--seed', str(args.seed)]
    else:
        train_cmd += ['--all-seeds']

    if not args.skip_ablation:
        train_cmd += ['--ablation']

    train_cmd += ['--sensitivity']

    success = run_command(train_cmd, "Training TFT + LSTM + Baselines + Ablation + Sensitivity",
                          timeout=7200)
    if not success:
        logger.error("Training failed. Aborting.")
        sys.exit(1)

    # Step 2: Evaluate and format results
    eval_cmd = [python, str(script_dir / 'evaluate.py'),
                '--results-dir', str(script_dir / 'results')]
    run_command(eval_cmd, "Evaluate and format results")

    # Step 3: Generate figures
    fig_cmd = [python, str(script_dir / 'generate_figures.py'),
               '--config', config_path,
               '--results-dir', str(script_dir / 'results')]
    run_command(fig_cmd, "Generate publication figures")

    # Step 4: Summary
    total_time = time.time() - total_start

    logger.info("\n" + "=" * 60)
    logger.info("ALL EXPERIMENTS COMPLETE")
    logger.info(f"Total time: {total_time:.1f}s ({total_time / 60:.1f} min)")
    logger.info("=" * 60)

    # Verify outputs
    expected = [
        script_dir / 'results' / 'aggregated_results.json',
        script_dir / 'figures' / 'architecture.pdf',
        script_dir / 'figures' / 'smi_trace.pdf',
        script_dir / 'figures' / 'variable_importance.pdf',
        script_dir / 'figures' / 'confusion_matrix_400ms.pdf',
        script_dir / 'figures' / 'friction_circle_trajectory.pdf',
        script_dir / 'figures' / 'attention_heatmap.pdf',
        script_dir / 'figures' / 'comparison_bar.pdf',
    ]

    all_ok = True
    for path in expected:
        if path.exists():
            size = path.stat().st_size
            logger.info(f"  [OK] {path.name} ({size / 1024:.1f} KB)")
        else:
            logger.warning(f"  [MISSING] {path.name}")
            all_ok = False

    if all_ok:
        logger.info("\nAll expected outputs generated successfully.")
    else:
        logger.warning("\nSome outputs are missing. Check logs for errors.")

    # Print key results
    agg_file = script_dir / 'results' / 'aggregated_results.json'
    if agg_file.exists():
        with open(agg_file) as f:
            results = json.load(f)

        logger.info("\nKEY RESULTS:")
        tft = results.get('tft', {}).get('regression', {})
        if tft:
            logger.info(f"  TFT RMSE: {tft.get('rmse', {}).get('mean', '?')} "
                        f"+/- {tft.get('rmse', {}).get('std', '?')}")
            logger.info(f"  TFT R2:   {tft.get('r2', {}).get('mean', '?')} "
                        f"+/- {tft.get('r2', {}).get('std', '?')}")


if __name__ == '__main__':
    main()
