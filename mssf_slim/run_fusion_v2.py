"""
Stage 8 Layer-5 Fusion & Classifier v2 Runner (`mssf_slim/run_fusion_v2.py`).

Implements Approach 1: runs `F1_true_branch_attn`, `F2_avail_gate`, `F3_bilinear_wide`,
and `F4_dual_warm_cold_ord` across all 10 folds (`0..9`, `--mode full`) on Split B & Split A
with `eval_test=True`, while keeping all outputs strictly isolated inside
`results_slim/fusion_v2/` (and synced to `/content/drive/MyDrive/DSE_results_slim_fusion_v2`)
so Stage 7 (`test_final`) artifacts are 100% preserved.

Checkpoint selection inside every fold strictly uses `val_select` Macro-F1 (`test` is never
used for early stopping or architecture selection), and `mssf_slim/summarize_fusion_v2.py`
automatically compares `F1..F4` against `slim_nodec` and all 5 external baselines from Stage 7.
"""

import os
import sys
import shutil
import argparse
import subprocess
from typing import List, Optional

from MSSF_plus.protocol import get_device, get_fold_list

from mssf_slim.configs import (
    DEFAULT_RESULTS_SLIM_DIR,
    FUSION_V2_EXPERIMENTS,
    SLIM_EXPERIMENTS,
    get_slim_config,
)
from mssf_slim.run_stage5 import _run_isolation_checks
from mssf_slim.run_stage7_test import _scrub_corrupted_artifacts
from mssf_slim.train import (
    _sync_method_dir,
    _try_restore_completed_fold,
    run_experiment,
    run_single_fold,
)


def run_fusion_v2_part(
    splits: List[str],
    mode: str,
    custom_folds: Optional[List[int]],
    exps_to_run: List[str],
    results_dir: str,
    drive_dir: Optional[str],
    device_arg: Optional[str],
    resume: bool,
) -> None:
    folds_list = get_fold_list(mode=mode, custom_folds=custom_folds)
    device = get_device(device_arg)
    overrides = {'eval_test': True}
    if device_arg is not None:
        overrides['device'] = device_arg

    os.makedirs(results_dir, exist_ok=True)
    _scrub_corrupted_artifacts(results_dir)
    _scrub_corrupted_artifacts(drive_dir)

    for split_type in splits:
        print(
            f"\n{'#' * 104}\n"
            f"# [STAGE 8 FUSION v2] SPLIT {split_type} | Folds={folds_list} | Configs={exps_to_run}\n"
            f"{'#' * 104}"
        )
        for fold in folds_list:
            for exp_name in exps_to_run:
                cfg = get_slim_config(exp_name, **overrides)
                assert cfg.get('eval_test', False) is True
                method_folder = f'{exp_name}_{split_type}'
                method_dir = os.path.join(results_dir, method_folder)

                if resume:
                    cached = _try_restore_completed_fold(
                        method_dir=method_dir,
                        drive_dir=drive_dir,
                        method_folder=method_folder,
                        fold=fold,
                        eval_test=True,
                    )
                    if cached is not None:
                        vm = cached['valsel_metrics']
                        tm = cached['test_metrics']
                        pgpu = float(cached.get('peak_gpu_mb', 0.0))
                        print(
                            f"  [RESUME] Skipping {method_folder} Fold {fold} "
                            f"(valsel F1={vm['MacroF1']:.4f} | TEST F1={tm['MacroF1']:.4f}, "
                            f"QWK={tm['QWK']:.4f}, PeakGPU={pgpu:.1f}MB)"
                        )
                        _sync_method_dir(method_dir, drive_dir, method_folder)
                        continue

                run_single_fold(
                    fold=fold,
                    split_type=split_type,
                    cfg=cfg,
                    device=device,
                    results_dir=results_dir,
                    verbose=True,
                )
                _sync_method_dir(method_dir, drive_dir, method_folder)

        for exp_name in exps_to_run:
            run_experiment(
                exp_name=exp_name,
                split_type=split_type,
                mode=mode,
                custom_folds=custom_folds,
                results_dir=results_dir,
                drive_dir=drive_dir,
                resume=True,
                cli_overrides=overrides,
                verbose=True,
            )


def run_fusion_v2_summarize_part(
    fusion_results_dir: str,
    fusion_drive_dir: Optional[str],
    stage7_slim_dir: str,
    stage7_slim_drive_dir: Optional[str],
    baseline_results_dir: str,
    baseline_drive_dir: Optional[str],
    splits: List[str],
    folds_list: List[int],
) -> None:
    out_raw = os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'fusion_v2_test_summarize_results.txt')
    out_md = os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'FUSION_V2_FINAL_REPORT.md')

    cmd = [
        sys.executable,
        "-m",
        "mssf_slim.summarize_fusion_v2",
        "--fusion_results_dir",
        fusion_results_dir,
        "--stage7_slim_dir",
        stage7_slim_dir,
        "--baseline_results_dir",
        baseline_results_dir,
        "--splits",
        *splits,
        "--folds",
        *[str(f) for f in folds_list],
        "--out_raw",
        out_raw,
        "--out_md",
        out_md,
    ]
    if fusion_drive_dir:
        cmd.extend(["--fusion_drive_dir", fusion_drive_dir])
    if stage7_slim_drive_dir:
        cmd.extend(["--stage7_slim_drive_dir", stage7_slim_drive_dir])
    if baseline_drive_dir:
        cmd.extend(["--baseline_drive_dir", baseline_drive_dir])

    subprocess.run(cmd, check=True)

    if fusion_drive_dir:
        os.makedirs(fusion_drive_dir, exist_ok=True)
        for src_p, dst_name in [
            (out_raw, 'fusion_v2_test_summarize_results.txt'),
            (out_md, 'FUSION_V2_FINAL_REPORT.md'),
        ]:
            if os.path.isfile(src_p):
                shutil.copy2(src_p, os.path.join(fusion_drive_dir, dst_name))


def main():
    parser = argparse.ArgumentParser(
        description='Stage 8 Layer-5 Fusion & Classifier v2 Runner (`F1 -> F4`, Approach 1: 10-Fold `val_select` + `test`).'
    )
    parser.add_argument(
        '--part',
        type=str,
        default='all',
        choices=['run', 'summarize', 'all'],
        help='Which stage part to execute (`run`: train/eval F1..F4; `summarize`: build tables; `all`: both)',
    )
    parser.add_argument('--splits', nargs='+', default=['B', 'A'], choices=['A', 'B'])
    parser.add_argument('--mode', type=str, default='full', choices=['quick', 'dev', 'full'])
    parser.add_argument('--folds', nargs='+', type=int, default=None)
    parser.add_argument(
        '--exps',
        nargs='+',
        default=list(FUSION_V2_EXPERIMENTS),
        choices=list(SLIM_EXPERIMENTS.keys()),
        help='Fusion v2 configurations to run (default: F1_true_branch_attn .. F4_dual_warm_cold_ord)',
    )
    parser.add_argument(
        '--results_dir',
        type=str,
        default=os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'fusion_v2'),
        help='Isolated local output directory for Fusion v2 (`results_slim/fusion_v2`)',
    )
    parser.add_argument(
        '--drive_dir',
        type=str,
        default='/content/drive/MyDrive/DSE_results_slim_fusion_v2',
        help='Isolated Google Drive mirror for Fusion v2',
    )
    parser.add_argument(
        '--stage7_slim_dir',
        type=str,
        default=os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'test_final'),
        help='Local Stage 7 `mssf_slim` directory containing `slim_nodec` reference',
    )
    parser.add_argument(
        '--stage7_slim_drive_dir',
        type=str,
        default='/content/drive/MyDrive/DSE_results_slim_test',
        help='Google Drive Stage 7 `mssf_slim` directory containing `slim_nodec` reference',
    )
    parser.add_argument(
        '--baseline_results_dir',
        type=str,
        default=os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'test_final_baselines'),
        help='Local Stage 7 external baselines directory',
    )
    parser.add_argument(
        '--baseline_drive_dir',
        type=str,
        default='/content/drive/MyDrive/DSE_results_v2_test',
        help='Google Drive Stage 7 external baselines directory',
    )
    parser.add_argument('--device', type=str, default=None, choices=['cpu', 'cuda', 'mps'])
    parser.add_argument('--resume', action='store_true', default=True)
    parser.add_argument('--no_resume', dest='resume', action='store_false')
    args = parser.parse_args()

    _run_isolation_checks(f"STAGE 8 FUSION v2: part={args.part}")

    drive_dir = args.drive_dir if (args.drive_dir and os.path.exists('/content/drive/MyDrive')) else (
        args.drive_dir if (args.drive_dir and os.path.isdir(args.drive_dir)) else None
    )
    s7_drive = args.stage7_slim_drive_dir if (
        args.stage7_slim_drive_dir and os.path.isdir(args.stage7_slim_drive_dir)
    ) else None
    base_drive = args.baseline_drive_dir if (
        args.baseline_drive_dir and os.path.isdir(args.baseline_drive_dir)
    ) else None

    folds_list = get_fold_list(mode=args.mode, custom_folds=args.folds)

    if args.part in ('run', 'all'):
        run_fusion_v2_part(
            splits=args.splits,
            mode=args.mode,
            custom_folds=args.folds,
            exps_to_run=list(dict.fromkeys(args.exps)),
            results_dir=args.results_dir,
            drive_dir=drive_dir,
            device_arg=args.device,
            resume=args.resume,
        )

    if args.part in ('summarize', 'all'):
        run_fusion_v2_summarize_part(
            fusion_results_dir=args.results_dir,
            fusion_drive_dir=drive_dir,
            stage7_slim_dir=args.stage7_slim_dir,
            stage7_slim_drive_dir=s7_drive,
            baseline_results_dir=args.baseline_results_dir,
            baseline_drive_dir=base_drive,
            splits=args.splits,
            folds_list=folds_list,
        )


if __name__ == '__main__':
    main()
