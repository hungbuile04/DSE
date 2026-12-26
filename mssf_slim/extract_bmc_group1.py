"""
BMC Bioinformatics Group-1 One-Shot Supplement Extractor (`mssf_slim/extract_bmc_group1.py`).

Extracts all 8 mandatory Group-1 numbers directly from existing 10-fold `.npy` / `.json`
artifacts and model definitions (ZERO retraining required):
  1. Ordinal Jump Error Severity (|y_hat - y| = 0, <=1, >=2, >=3, MAE) + 5x5 Confusion Matrix
     for MARA-DSE (`F1_true_branch_attn`) and all internal/external baselines (Split B & A test).
  2. Full 5-class F1 (`F1_c0..F1_c4`, Mean +/- Std) for MARA-DSE (`F1`) & all 5 external baselines.
  3. Multi-alpha Conformal curve (alpha in {0.05, 0.10, 0.15, 0.20}) + Class-Conditional Coverage
     (`Cov_c0..Cov_c4`, Mean +/- Std at alpha=0.10) for MARA-DSE (`F1`) on Split B & A test.
  4. Exact Layer-5 Cross-Batch Drift for `MSSF_v2_selfcorr`, `cand_A`, `slim_nodec`, and `F1..F4`.
  5. Exact Parameter Counts for all internal models + all 5 external baselines + `HSTrans`,
     along with `Time/Fold (Mean +/- Std)` and `Peak GPU (MB)` for MARA-DSE (`F1`).
  6. Paired 95% CIs (exact t-CI and 10,000-resample bootstrap) of paired Delta Macro-F1 and
     family-wise Holm-Bonferroni p_Holm across the full ablation family (14 tests).
  7. Raw vs `_thr` baseline comparison table (exact threshold calibration gain on 10-fold test).
  8. Reproducibility environment metadata (GPU model, PyTorch/CUDA/cuDNN/Python, exact 10-fold seeds).

Usage on Colab (reads directly from Google Drive or local synced dirs):
    python -m mssf_slim.extract_bmc_group1 \
        --fusion_dir /content/drive/MyDrive/DSE_results_slim_fusion_v2 \
        --stage7_dir /content/drive/MyDrive/DSE_results_slim_test \
        --baseline_dir /content/drive/MyDrive/DSE_results_v2_test \
        --out_md /content/DSE/results_slim/bmc_group1_supplement.md
"""

import os
import sys
import json
import platform
import argparse
import importlib.util
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch

from MSSF_plus.protocol import N_DRUGS, N_SIDES, load_fold_data
from MSSF_plus.metrics import compute_multiclass_metrics, aggregate_fold_metrics
from MSSF_plus.conformal import evaluate_all_conformal_methods

from mssf_slim.configs import FUSION_V2_EXPERIMENTS, SLIM_EXPERIMENTS
from mssf_slim.model import get_named_children_param_breakdown
from mssf_slim.summarize_results import _instantiate_model_for_cfg_name, _is_valid_npy_file
from mssf_slim.summarize_stage7_test import (
    _holm_bonferroni_adjust,
    _is_valid_json_file,
    _paired_wilcoxon_p,
    _win_tie_loss_str,
)
from mssf_slim.summarize_fusion_v2 import _measure_cross_batch_leakage


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXTERNAL_BASELINES_THR = [
    'SDPred_selfcorr_thr',
    'MGPred_selfcorr_thr',
    'MVSL-DSF_selfcorr_thr',
    'DSGAT_thr',
    'A3Net_thr',
]

EXTERNAL_BASELINES_RAW = [
    'SDPred_selfcorr',
    'MGPred_selfcorr',
    'MVSL-DSF_selfcorr',
    'DSGAT',
    'A3Net',
]

ABLATION_STAGE7_METHODS = [
    'slim_nodec',
    'cand_A',
    'slim_all_cnnshared',
    'slim_nodec_loo_no_vdrop',
    'slim_nodec_loo_no_C2',
    'slim_nodec_loo_no_C5',
    'slim_nodec_loo_no_all',
    'MSSF_v2_selfcorr',
]


def _resolve_method_dir(method: str, split: str, search_dirs: List[str]) -> Optional[str]:
    for d in search_dirs:
        if not d:
            continue
        cand = os.path.join(d, f'{method}_{split}')
        if os.path.isdir(cand):
            return cand
    return None


def _load_test_fold_arrays(
    method_dir: str, fold: int
) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[dict]]]:
    lbl_path = os.path.join(method_dir, f'fold_{fold}_labels.npy')
    prd_path = os.path.join(method_dir, f'fold_{fold}_preds.npy')
    prb_path = os.path.join(method_dir, f'fold_{fold}_probs.npy')
    sum_path = os.path.join(method_dir, f'fold_{fold}_summary.json')

    if not _is_valid_npy_file(lbl_path):
        return None
    y_raw = np.load(lbl_path).flatten()
    y_true = (
        np.clip(np.round(y_raw), 1, 5).astype(int) - 1
        if y_raw.min() >= 1
        else y_raw.astype(int)
    )

    probs = np.load(prb_path).astype(np.float32) if _is_valid_npy_file(prb_path) else None
    if probs is not None and probs.ndim == 2 and probs.shape[1] == 5:
        y_pred = np.argmax(probs, axis=1).astype(int)
    elif _is_valid_npy_file(prd_path):
        p_raw = np.load(prd_path).flatten()
        if p_raw.min() >= 1 and p_raw.max() <= 5 and np.allclose(p_raw, np.round(p_raw)):
            y_pred = p_raw.astype(int) - 1
        elif p_raw.min() >= 0 and p_raw.max() <= 4 and np.allclose(p_raw, np.round(p_raw)):
            y_pred = p_raw.astype(int)
        else:
            y_pred = np.clip(np.round(p_raw), 1, 5).astype(int) - 1
    else:
        return None

    s_json = None
    if _is_valid_json_file(sum_path):
        with open(sum_path, 'r', encoding='utf-8') as f:
            s_json = json.load(f)

    return y_true, y_pred, probs, s_json


def _paired_ci_95(diffs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float, float]:
    """Return (t_lo, t_hi, boot_lo, boot_hi) for 95% CI of paired differences."""
    n = len(diffs)
    mean = float(np.mean(diffs))
    if n < 2:
        return mean, mean, mean, mean
    sd = float(np.std(diffs, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_lo, t_hi = mean - t_crit * se, mean + t_crit * se

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    boot_lo, boot_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    return t_lo, t_hi, boot_lo, boot_hi


def _count_external_baseline_params() -> List[Tuple[str, str, str]]:
    """Count exact parameters of all 5 external baselines + HSTrans from repo code."""
    rows: List[Tuple[str, str, str]] = []

    def _fmt(m: torch.nn.Module) -> str:
        return f"{sum(p.numel() for p in m.parameters()):,}"

    # 1. SDPred
    try:
        sd_dir = os.path.join(REPO_DIR, 'SDPred')
        if sd_dir not in sys.path:
            sys.path.insert(0, sd_dir)
        from network import ConvNCF as SDConvNCF
        m = SDConvNCF(7500, 3976, 128, 512, dropout1=0.5, dropout2=0.5)
        rows.append(('SDPred', _fmt(m), 'embed_dim=128, 10D+4S views (7500, 3976)'))
    except Exception as e:
        rows.append(('SDPred', f'ERR ({e})', ''))

    # 2. MGPred
    try:
        import MSSF_plus.baselines_rerun.run_mgpred as rmg
        fd = load_fold_data(0, 'B')
        sf = rmg._load_mgpred_static_features()
        cfg = {'embed_dim': 64, 'N': 30, 'droprate': 0.5, 'beta_ema': 0.99, 'weight_decay': 0.0, 'profile_self_correction': True}
        m = rmg._build_mgpred_model_for_fold(fd.train, sf, cfg, torch.device('cpu'))
        rows.append(('MGPred', _fmt(m), 'embed_dim=64, 3 drug + 3 SE graph views'))
    except Exception as e:
        rows.append(('MGPred', f'ERR ({e})', ''))

    # 3. MVSL-DSF
    try:
        from MSSF_plus.baselines_rerun.dgl_shim import install_dgl_shim
        install_dgl_shim()
        import MSSF_plus.baselines_rerun.run_mvsl as rmv
        spec = importlib.util.spec_from_file_location('mv_net_bmc', os.path.join(REPO_DIR, 'MVSL-DSF', 'Network.py'))
        mv_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mv_mod)
        m = mv_mod.ConvNCF(
            ad_dim=[N_SIDES, N_DRUGS], drug_embed_dim=2048, side_embed_dim=[243],
            hid_embed_dim=64, dropout=0.5, **rmv.BASE_CONFIG_TEXTCNN
        )
        rows.append(('MVSL-DSF', _fmt(m), 'hid_dim=64, MedDRA 243-D'))
    except Exception as e:
        rows.append(('MVSL-DSF', f'ERR ({e})', ''))

    # 4 & 5. DSGAT & A3Net
    try:
        import MSSF_plus.baselines_rerun.run_dsgat_a3net as rda
        dsgat_net = rda._load_module_from_path('dsgat_net_bmc', os.path.join(REPO_DIR, 'DSGAT', 'Net.py'))
        a3_net = rda._load_module_from_path('a3_net_bmc', os.path.join(REPO_DIR, 'A-3Net-master', 'Net.py'))
        rows.append(('DSGAT', _fmt(dsgat_net.GAT3(input_dim=109, output_dim=200)), 'input_dim=109, output_dim=200'))
        rows.append(('A3Net', _fmt(a3_net.A3_Net(input_dim=109, output_dim=200)), 'input_dim=109, output_dim=200'))
    except Exception as e:
        rows.append(('DSGAT', f'ERR ({e})', 'Requires torch_geometric (run on Colab)'))
        rows.append(('A3Net', f'ERR ({e})', 'Requires torch_geometric (run on Colab)'))

    # 6. HSTrans
    try:
        hs_dir = os.path.join(REPO_DIR, 'HSTrans', 'HSTrans_original', 'HSTrans')
        if hs_dir not in sys.path:
            sys.path.insert(0, hs_dir)
        spec = importlib.util.spec_from_file_location('hs_net_bmc', os.path.join(hs_dir, 'Net.py'))
        hs_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hs_mod)
        rows.append(('HSTrans', _fmt(hs_mod.Trans()), 'BPE Transformer (3-fold val_select ref)'))
    except Exception as e:
        rows.append(('HSTrans', f'ERR ({e})', 'Requires subword_nmt (run on Colab)'))

    return rows


def main():
    parser = argparse.ArgumentParser(description='Extract all 8 BMC Bioinformatics Group-1 supplement items.')
    parser.add_argument('--fusion_dir', type=str, default='/content/drive/MyDrive/DSE_results_slim_fusion_v2')
    parser.add_argument('--stage7_dir', type=str, default='/content/drive/MyDrive/DSE_results_slim_test')
    parser.add_argument('--baseline_dir', type=str, default='/content/drive/MyDrive/DSE_results_v2_test')
    parser.add_argument('--folds', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--splits', type=str, nargs='+', default=['B', 'A'])
    parser.add_argument('--out_md', type=str, default=os.path.join(REPO_DIR, 'results_slim', 'bmc_group1_supplement.md'))
    args = parser.parse_args()

    search_dirs = [args.fusion_dir, args.stage7_dir, args.baseline_dir]
    lines: List[str] = [
        "# BMC Bioinformatics Group-1 Supplement — Automated Exact Extraction (`MARA-DSE` / `F1_true_branch_attn`)\n",
        "> Extracted directly from saved 10-fold `.npy`/`.json` test artifacts and model definitions (zero retraining).\n",
    ]

    # -------------------------------------------------------------------------
    # ITEM 8: Reproducibility Metadata
    # -------------------------------------------------------------------------
    lines.append("## Item 8. Reproducibility Environment & Protocol Metadata\n")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only (run on Colab GPU for exact CUDA/GPU string)"
    cuda_ver = torch.version.cuda if torch.cuda.is_available() else "N/A"
    cudnn_ver = str(torch.backends.cudnn.version()) if torch.cuda.is_available() else "N/A"
    lines.append(f"- **GPU**: `{gpu_name}`")
    lines.append(f"- **Python**: `{platform.python_version()}` | **PyTorch**: `{torch.__version__}` | **CUDA**: `{cuda_ver}` | **cuDNN**: `{cudnn_ver}`")
    lines.append(f"- **10-Fold Random Seeds (`seed = 42 + fold`)**: `{[42 + k for k in args.folds]}`")
    lines.append("- **Optimizer & Training**: `Adam(lr=1e-4, weight_decay=1e-5)`, `batch_size=512`, `epochs=50`, checkpoint selected strictly by `val_select` Macro-F1.\n")

    # -------------------------------------------------------------------------
    # ITEM 4 & ITEM 5: Cross-Batch Drift + Parameter Counts + Runtime (+/- Std)
    # -------------------------------------------------------------------------
    lines.append("## Item 4 & Item 5. Cross-Batch Drift (incl. Published Predecessor `MSSF_v2_selfcorr`) & Exact Parameter Counts\n")
    lines.append("### 4.1. Layer-5 Cross-Batch Drift & Internal Parameter Breakdown\n")
    lines.append("| Model | Total Params | Layer-5 Cross-Batch Diff |")
    lines.append("|---|---:|---|")
    for m_name in ['MSSF_v2_selfcorr', 'cand_A', 'slim_nodec', 'slim_all_cnnshared'] + list(FUSION_V2_EXPERIMENTS):
        if m_name not in SLIM_EXPERIMENTS:
            continue
        tot = get_named_children_param_breakdown(_instantiate_model_for_cfg_name(m_name))['TOTAL']
        drift = _measure_cross_batch_leakage(m_name)
        tag = f"`{drift:.6f}` (PASS: Exact 0)" if drift <= 1e-7 else f"`{drift:.6f}` (Batch-Mixed)"
        lines.append(f"| `{m_name}` | {tot:,} | {tag} |")
    lines.append("")

    lines.append("### 5.1. External Baseline Parameter Counts (`SDPred`, `MGPred`, `MVSL-DSF`, `DSGAT`, `A3Net`, `HSTrans`)\n")
    lines.append("| External Baseline | Total Params | Notes |")
    lines.append("|---|---:|---|")
    for b_name, p_str, note in _count_external_baseline_params():
        lines.append(f"| `{b_name}` | {p_str} | {note} |")
    lines.append("")

    # Collect per-fold metrics for all models across splits
    all_methods = (
        ['F1_true_branch_attn', 'F2_avail_gate', 'F3_bilinear_wide', 'F4_dual_warm_cold_ord']
        + ABLATION_STAGE7_METHODS
        + EXTERNAL_BASELINES_THR
        + EXTERNAL_BASELINES_RAW
    )
    collected: Dict[str, Dict[str, dict]] = {sp: {} for sp in args.splits}
    for sp in args.splits:
        for m in all_methods:
            mdir = _resolve_method_dir(m, sp, search_dirs)
            if mdir is None:
                continue
            per_fold_metrics = {}
            per_fold_jumps = []
            per_fold_times = []
            per_fold_gpus = []
            cm_sum = np.zeros((5, 5), dtype=np.int64)
            for k in args.folds:
                loaded = _load_test_fold_arrays(mdir, k)
                if loaded is None:
                    continue
                yt, yp, prb, s_json = loaded
                met = compute_multiclass_metrics(yt, yp, probs=prb)
                per_fold_metrics[k] = met
                abs_err = np.abs(yp - yt)
                per_fold_jumps.append({
                    'exact': float(np.mean(abs_err == 0)),
                    'adj': float(np.mean(abs_err <= 1)),
                    'large': float(np.mean(abs_err >= 2)),
                    'extreme': float(np.mean(abs_err >= 3)),
                    'mae': float(np.mean(abs_err)),
                })
                for t_i, p_i in zip(yt, yp):
                    cm_sum[int(t_i), int(p_i)] += 1
                if s_json is not None:
                    if s_json.get('elapsed_seconds') is not None:
                        per_fold_times.append(float(s_json['elapsed_seconds']))
                    if s_json.get('peak_gpu_mb') is not None:
                        per_fold_gpus.append(float(s_json['peak_gpu_mb']))
            if per_fold_metrics:
                collected[sp][m] = {
                    'mdir': mdir,
                    'by_fold': per_fold_metrics,
                    'jumps': per_fold_jumps,
                    'times': per_fold_times,
                    'gpus': per_fold_gpus,
                    'cm': cm_sum,
                }

    # Runtime +/- Std for MARA-DSE
    lines.append("### 5.2. MARA-DSE (`F1_true_branch_attn`) Runtime & Peak GPU (Mean ± Std across 10 Folds)\n")
    lines.append("| Split | Folds | Time/Fold (s) | Peak GPU (MB) |")
    lines.append("|---|---:|---:|---:|")
    for sp in args.splits:
        rec = collected[sp].get('F1_true_branch_attn')
        if rec and rec['times']:
            t_m, t_s = float(np.mean(rec['times'])), float(np.std(rec['times'], ddof=0))
            g_m = float(np.mean(rec['gpus'])) if rec['gpus'] else float('nan')
            g_s = float(np.std(rec['gpus'], ddof=0)) if rec['gpus'] else float('nan')
            lines.append(f"| Split {sp} | {len(rec['times'])} | {t_m:.1f} ± {t_s:.1f} | {g_m:.1f} ± {g_s:.1f} |")
        else:
            lines.append(f"| Split {sp} | 0 | (not found locally — run on Colab) | — |")
    lines.append("")

    # -------------------------------------------------------------------------
    # ITEM 1: Ordinal Jump Error Severity + Confusion Matrix
    # -------------------------------------------------------------------------
    lines.append("## Item 1. Ordinal Jump Error Severity ($|\\hat{y}-y| \\ge 2$) & Confusion Matrix for `MARA-DSE` (`F1`)\n")
    jump_order = ['F1_true_branch_attn', 'F4_dual_warm_cold_ord', 'slim_nodec', 'cand_A', 'MSSF_v2_selfcorr'] + EXTERNAL_BASELINES_THR
    for sp in args.splits:
        lines.append(f"### 1.{sp}. Split {sp} — Ordinal Jump Error Severity on Held-Out `test`\n")
        lines.append("| Method | Exact ($=0$) | Adjacent ($\\le 1$) | **Large Jump ($\\ge 2$)** | Extreme ($\\ge 3$) | MAE |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for m in jump_order:
            rec = collected[sp].get(m)
            if not rec:
                continue
            jm = rec['jumps']
            def _ms(key):
                arr = [x[key] for x in jm]
                return f"{np.mean(arr):.4f} ± {np.std(arr, ddof=0):.4f}"
            lines.append(f"| `{m}` | {_ms('exact')} | {_ms('adj')} | **{_ms('large')}** | {_ms('extreme')} | {_ms('mae')} |")
        lines.append("")
        f1_rec = collected[sp].get('F1_true_branch_attn')
        if f1_rec is not None:
            cm = f1_rec['cm']
            lines.append(f"#### Split {sp} — Row-Normalized Confusion Matrix: `MARA-DSE` (`F1_true_branch_attn`)\n")
            lines.append("| True \\ Pred | `c0` | `c1` | `c2` | `c3` | `c4` | Count |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for r in range(5):
                tot = int(cm[r].sum())
                probs_r = cm[r] / max(tot, 1)
                lines.append(
                    f"| **c{r}** | {probs_r[0]:.4f} | {probs_r[1]:.4f} | {probs_r[2]:.4f} | "
                    f"{probs_r[3]:.4f} | {probs_r[4]:.4f} | {tot:,} |"
                )
            lines.append("")

    # -------------------------------------------------------------------------
    # ITEM 2: Full 5-Class F1 (c0..c4, Mean +/- Std)
    # -------------------------------------------------------------------------
    lines.append("## Item 2. Full 5-Class Per-Class F1 (`c0..c4`, Mean ± Std) on Held-Out `test`\n")
    f1_order = ['F1_true_branch_attn', 'slim_nodec', 'MSSF_v2_selfcorr'] + EXTERNAL_BASELINES_THR + EXTERNAL_BASELINES_RAW
    for sp in args.splits:
        lines.append(f"### 2.{sp}. Split {sp} — Per-Class F1 (`c0..c4`)\n")
        lines.append("| Method | `F1_c0` | `F1_c1` | `F1_c2` | `F1_c3` | `F1_c4` | Macro-F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in f1_order:
            rec = collected[sp].get(m)
            if not rec:
                continue
            vals = list(rec['by_fold'].values())
            mean_d, std_d = aggregate_fold_metrics(vals)
            cols = [f"{mean_d[f'F1_c{c}']:.4f} ± {std_d[f'F1_c{c}']:.4f}" for c in range(5)]
            lines.append(f"| `{m}` | " + " | ".join(cols) + f" | {mean_d['MacroF1']:.4f} ± {std_d['MacroF1']:.4f} |")
        lines.append("")

    # -------------------------------------------------------------------------
    # ITEM 3: Multi-alpha Conformal Curve & Class-Conditional Coverage for MARA-DSE (F1)
    # -------------------------------------------------------------------------
    lines.append("## Item 3. `MARA-DSE` (`F1_true_branch_attn`) Multi-$\\alpha$ Conformal Curve & Class-Conditional Coverage\n")
    multi_alphas = [0.05, 0.10, 0.15, 0.20]
    for sp in args.splits:
        f1_rec = collected[sp].get('F1_true_branch_attn')
        if not f1_rec:
            lines.append(f"### 3.{sp}. Split {sp}: (artifacts not found locally — run on Colab)\n")
            continue
        mdir = f1_rec['mdir']
        by_alpha: Dict[float, Dict[str, List[dict]]] = {
            a: {cm_n: [] for cm_n in ['Ordinal_LAC', 'Ordinal_APS', 'LAC', 'APS']}
            for a in multi_alphas
        }
        for k in args.folds:
            vcal_lbl = os.path.join(mdir, f'fold_{k}_valcal_labels.npy')
            vcal_prb = os.path.join(mdir, f'fold_{k}_valcal_probs.npy')
            loaded = _load_test_fold_arrays(mdir, k)
            if loaded is None or not (_is_valid_npy_file(vcal_lbl) and _is_valid_npy_file(vcal_prb)):
                continue
            yt, _, prb, _ = loaded
            if prb is None:
                continue
            vc_raw = np.load(vcal_lbl).flatten()
            vc_freq = (vc_raw + 1) if vc_raw.min() == 0 else vc_raw
            vp = np.load(vcal_prb).astype(np.float32)
            fold_split = load_fold_data(k, sp)
            test_drug_ids = fold_split.test[:, 0].astype(int)
            for a in multi_alphas:
                res = evaluate_all_conformal_methods(
                    valcal_probs=vp,
                    valcal_labels_1_to_5=vc_freq,
                    test_probs=prb,
                    test_labels_1_to_5=yt + 1,
                    alpha=a,
                    seed=42 + k,
                    test_drug_ids=test_drug_ids,
                )
                for cm_n, cm_v in res.items():
                    if cm_n in by_alpha[a]:
                        by_alpha[a][cm_n].append(cm_v)

        lines.append(f"### 3.{sp}a. Split {sp} — Multi-$\\alpha$ Sensitivity Curve (`MARA-DSE` / `F1`)\n")
        lines.append("| Target $1-\\alpha$ ($\\alpha$) | C4 Method | Pair Coverage | Drug Cov Mean | Avg Set Size | Singleton Rate | Contiguity |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for a in multi_alphas:
            for cm_n in ['Ordinal_LAC', 'Ordinal_APS', 'LAC', 'APS']:
                lst = by_alpha[a][cm_n]
                if not lst:
                    continue
                pc = np.array([x['empirical_coverage'] for x in lst])
                dc = np.array([x['drug_coverage_mean'] for x in lst])
                sz = np.array([x['avg_set_size'] for x in lst])
                sg = np.array([x['singleton_rate'] for x in lst])
                cg = np.array([x['contiguity_rate'] for x in lst])
                lines.append(
                    f"| `{int(round((1-a)*100))}%` (`{a:.2f}`) | `{cm_n}` | "
                    f"{pc.mean():.4f} ± {pc.std():.4f} | {dc.mean():.4f} ± {dc.std():.4f} | "
                    f"{sz.mean():.4f} ± {sz.std():.4f} | {sg.mean():.4f} ± {sg.std():.4f} | {cg.mean():.4f} |"
                )
        lines.append("")

        lines.append(f"### 3.{sp}b. Split {sp} — Class-Conditional Coverage (`Cov_c0..Cov_c4`, $\\alpha=0.10$, `MARA-DSE` / `F1`)\n")
        lines.append("| C4 Method | `Cov_c0` (Very Rare) | `Cov_c1` (Rare) | `Cov_c2` (Infreq) | `Cov_c3` (Freq) | `Cov_c4` (Very Freq) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for cm_n in ['Ordinal_LAC', 'Ordinal_APS', 'LAC', 'APS']:
            lst = by_alpha[0.10][cm_n]
            if not lst:
                continue
            cols = []
            for c in range(5):
                arr = np.array([x[f'coverage_c{c}'] for x in lst if f'coverage_c{c}' in x and not np.isnan(x[f'coverage_c{c}'])])
                cols.append(f"{arr.mean():.4f} ± {arr.std():.4f}" if len(arr) else "—")
            lines.append(f"| `{cm_n}` | " + " | ".join(cols) + " |")
        lines.append("")

    # -------------------------------------------------------------------------
    # ITEM 6: Paired 95% CIs & Family-Wise Holm-Bonferroni Across Ablation Family
    # -------------------------------------------------------------------------
    lines.append("## Item 6. Paired 95% Confidence Intervals & Family-Wise Holm–Bonferroni $p_{\\text{Holm}}$ (Ablation Family)\n")
    ablation_compare = [
        'F1_true_branch_attn', 'F2_avail_gate', 'F3_bilinear_wide', 'F4_dual_warm_cold_ord',
        'cand_A', 'slim_all_cnnshared', 'slim_nodec_loo_no_vdrop', 'slim_nodec_loo_no_C2',
        'slim_nodec_loo_no_C5', 'slim_nodec_loo_no_all', 'MSSF_v2_selfcorr',
    ]
    fam_rows = []
    for sp in args.splits:
        anchor = collected[sp].get('slim_nodec')
        if not anchor:
            continue
        for m in ablation_compare:
            rec = collected[sp].get(m)
            if not rec:
                continue
            common_f = sorted(set(anchor['by_fold'].keys()) & set(rec['by_fold'].keys()))
            if len(common_f) < 2:
                continue
            a_arr = np.array([anchor['by_fold'][k]['MacroF1'] for k in common_f], dtype=np.float64)
            m_arr = np.array([rec['by_fold'][k]['MacroF1'] for k in common_f], dtype=np.float64)
            diffs = m_arr - a_arr
            t_lo, t_hi, b_lo, b_hi = _paired_ci_95(diffs)
            p_val = _paired_wilcoxon_p(diffs.tolist())
            wtl = _win_tie_loss_str(a_arr.tolist(), m_arr.tolist())
            fam_rows.append((sp, m, float(diffs.mean()), float(diffs.std(ddof=1)), t_lo, t_hi, b_lo, b_hi, wtl, p_val))

    if fam_rows:
        raw_p_map = {f"{r[0]}::{r[1]}": r[9] for r in fam_rows}
        p_adj_map = _holm_bonferroni_adjust(raw_p_map)
        lines.append(f"*Family-wise Holm–Bonferroni across all {len(fam_rows)} ablation tests vs `slim_nodec` (Split B & A combined):*\n")
        lines.append("| Split | Method vs `slim_nodec` | Paired $\\Delta$ F1 | 95% t-CI | 95% Bootstrap CI | W/T/L (`m` vs `slim_nodec`) | Wilcoxon $p$ | Family $p_{\\text{Holm}}$ |")
        lines.append("|---|---|---:|---|---|---|---:|---:|")
        for r in fam_rows:
            sp, m, dm, ds, tlo, thi, blo, bhi, wtl, pv = r
            ph = p_adj_map.get(f"{sp}::{m}")
            pv_s = f"`{pv:.4f}`" if pv is not None else "—"
            ph_s = f"`{ph:.4f}`" if ph is not None else "—"
            lines.append(
                f"| Split {sp} | `{m}` | {dm:+.4f} ± {ds:.4f} | `[{tlo:+.4f}, {thi:+.4f}]` | "
                f"`[{blo:+.4f}, {bhi:+.4f}]` | `{wtl}` | {pv_s} | {ph_s} |"
            )
        lines.append("")

    # -------------------------------------------------------------------------
    # ITEM 7: Raw vs _thr Threshold Calibration Gain Table
    # -------------------------------------------------------------------------
    lines.append("## Item 7. Raw vs Validation-Calibrated (`_thr`) External Baseline Comparison (10-Fold Held-Out `test`)\n")
    for sp in args.splits:
        lines.append(f"### 7.{sp}. Split {sp} — Threshold Calibration Gain ($\\Delta_{{\\text{{thr}}}}$ = `_thr` $-$ Raw)\n")
        lines.append("| Baseline | Raw Macro-F1 | `_thr` Macro-F1 | $\\Delta_{\\text{thr}}$ Macro-F1 | Raw `F1_c0` → `_thr` `F1_c0` | Raw `F1_c4` → `_thr` `F1_c4` | Raw MAE → `_thr` MAE |")
        lines.append("|---|---:|---:|---:|---|---|---|")
        for raw_m, thr_m in zip(EXTERNAL_BASELINES_RAW, EXTERNAL_BASELINES_THR):
            r_rec = collected[sp].get(raw_m)
            t_rec = collected[sp].get(thr_m)
            if not (r_rec and t_rec):
                continue
            rm, rs = aggregate_fold_metrics(list(r_rec['by_fold'].values()))
            tm, ts = aggregate_fold_metrics(list(t_rec['by_fold'].values()))
            gain = tm['MacroF1'] - rm['MacroF1']
            lines.append(
                f"| `{raw_m}` | {rm['MacroF1']:.4f} ± {rs['MacroF1']:.4f} | {tm['MacroF1']:.4f} ± {ts['MacroF1']:.4f} | "
                f"**{gain:+.4f}** | {rm['F1_c0']:.4f} → {tm['F1_c0']:.4f} | "
                f"{rm['F1_c4']:.4f} → {tm['F1_c4']:.4f} | {rm['MAE']:.4f} → {tm['MAE']:.4f} |"
            )
        lines.append("")

    # -------------------------------------------------------------------------
    # ITEM 9 (Group 2.3): Mondrian (Class-Conditional) Conformal on Split B & A
    # -------------------------------------------------------------------------
    lines.append("## Item 9 (Group 2.3). Mondrian (Class-Conditional) Conformal Prediction for `MARA-DSE` (`F1`, $\\alpha=0.10$)\n")

    def _eval_mondrian_fold(vcal_p: np.ndarray, vcal_y0: np.ndarray, test_p: np.ndarray, test_y0: np.ndarray, alpha: float = 0.10):
        n_cals = []
        q_hats = []
        for c in range(5):
            mask_c = (vcal_y0 == c)
            n_c = int(mask_c.sum())
            n_cals.append(n_c)
            if n_c == 0:
                q_hats.append(1.0)
            else:
                scores_c = 1.0 - vcal_p[mask_c, c]
                level = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / float(n_c))
                q_hats.append(float(np.quantile(scores_c, level, method='higher')))

        n_test = len(test_y0)
        # Raw Mondrian LAC sets: {c : 1 - p_c <= q_hat[c]}
        in_set = (1.0 - test_p) <= np.array(q_hats)[None, :]  # (N, 5)
        # Ensure non-empty by falling back to argmax mode if needed
        empty_rows = ~in_set.any(axis=1)
        if np.any(empty_rows):
            modes = np.argmax(test_p[empty_rows], axis=1)
            in_set[empty_rows, modes] = True

        # Contiguous Mondrian Ordinal_LAC hull: [min(S), max(S)]
        in_hull = np.zeros_like(in_set, dtype=bool)
        for i in range(n_test):
            idxs = np.where(in_set[i])[0]
            in_hull[i, idxs[0]:idxs[-1] + 1] = True

        def _summarize_sets(mask_mat: np.ndarray):
            cov_all = float(mask_mat[np.arange(n_test), test_y0].mean())
            sizes = mask_mat.sum(axis=1)
            avg_sz = float(sizes.mean())
            sgl = float((sizes == 1).mean())
            # Contiguity check
            contig = []
            for i in range(n_test):
                idxs = np.where(mask_mat[i])[0]
                contig.append(int((idxs[-1] - idxs[0] + 1) == len(idxs)))
            cov_cls = []
            for c in range(5):
                mc = (test_y0 == c)
                cov_cls.append(float(mask_mat[mc, c].mean()) if mc.any() else float('nan'))
            return cov_all, avg_sz, sgl, float(np.mean(contig)), cov_cls

        return n_cals, q_hats, _summarize_sets(in_set), _summarize_sets(in_hull)

    for sp in args.splits:
        f1_rec = collected[sp].get('F1_true_branch_attn')
        if not f1_rec:
            continue
        mdir = f1_rec['mdir']
        ncal_per_fold = []
        raw_res, hull_res = [], []
        for k in args.folds:
            vcal_lbl = os.path.join(mdir, f'fold_{k}_valcal_labels.npy')
            vcal_prb = os.path.join(mdir, f'fold_{k}_valcal_probs.npy')
            loaded = _load_test_fold_arrays(mdir, k)
            if loaded is None or not (_is_valid_npy_file(vcal_lbl) and _is_valid_npy_file(vcal_prb)):
                continue
            yt, _, prb, _ = loaded
            if prb is None:
                continue
            vc_raw = np.load(vcal_lbl).flatten()
            vc_y0 = (vc_raw - 1).astype(int) if vc_raw.min() >= 1 else vc_raw.astype(int)
            vp = np.load(vcal_prb).astype(np.float32)
            nc, _, r_m, h_m = _eval_mondrian_fold(vp, vc_y0, prb, yt, alpha=0.10)
            ncal_per_fold.append((k, nc))
            raw_res.append(r_m)
            hull_res.append(h_m)

        if ncal_per_fold:
            c0_counts = [x[1][0] for x in ncal_per_fold]
            lines.append(f"### 9.{sp}. Split {sp} — Calibration Sample Counts $n_{{\\text{{cal}}}}(c_0)$ & Mondrian Conformal Results\n")
            lines.append(
                f"- **Per-fold $n_{{\\text{{cal}}}}(c_0)$**: `{c0_counts}` "
                f"(Mean = `{np.mean(c0_counts):.1f} ± {np.std(c0_counts):.1f}`, Min = `{min(c0_counts)}`, Max = `{max(c0_counts)}`)\n"
            )
            lines.append("| Method (`MARA-DSE` / `F1`, $\\alpha=0.10$) | Pair Coverage | Avg Set Size | Singleton | Contiguity | `Cov_c0` | `Cov_c1` | `Cov_c2` | `Cov_c3` | `Cov_c4` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for label, res_list in [('Mondrian `LAC`', raw_res), ('Mondrian `Ordinal_LAC` (Hull)', hull_res)]:
                pc = np.array([x[0] for x in res_list])
                sz = np.array([x[1] for x in res_list])
                sg = np.array([x[2] for x in res_list])
                cg = np.array([x[3] for x in res_list])
                c_cols = []
                for c in range(5):
                    arr = np.array([x[4][c] for x in res_list if not np.isnan(x[4][c])])
                    c_cols.append(f"{arr.mean():.4f} ± {arr.std():.4f}" if len(arr) else "—")
                lines.append(
                    f"| {label} | {pc.mean():.4f} ± {pc.std():.4f} | **{sz.mean():.4f} ± {sz.std():.4f}** | "
                    f"{sg.mean():.4f} | {cg.mean():.4f} | " + " | ".join(c_cols) + " |"
                )
            lines.append("")

    # -------------------------------------------------------------------------
    # ITEM 10 (Group 2.4): Clinical Case Study on 5 Held-Out Cold-Start Drugs (Split B)
    # -------------------------------------------------------------------------
    lines.append("## Item 10 (Group 2.4). Clinical Case Study — 5 Held-Out Cold-Start Drugs (`Split B test`, `MARA-DSE` / `F1`)\n")
    f1_b = collected.get('B', {}).get('F1_true_branch_attn')
    if f1_b is not None:
        import csv
        import scipy.io
        drug_names = []
        csv_path = os.path.join(REPO_DIR, 'shared_data', 'drug_SMILES_750.csv')
        if os.path.isfile(csv_path):
            with open(csv_path, 'r', encoding='utf-8') as cf:
                for row in csv.reader(cf):
                    if row:
                        drug_names.append(row[0].strip())
        se_names = []
        mat_path = os.path.join(REPO_DIR, 'shared_data', 'side_effect_label_750.mat')
        if os.path.isfile(mat_path):
            mat_d = scipy.io.loadmat(mat_path)
            raw_se = mat_d.get('side_effect')
            if raw_se is not None:
                for item in raw_se.flatten():
                    se_names.append(str(item[0]) if isinstance(item, np.ndarray) and item.size > 0 else str(item))

        # Calibrate Ordinal_LAC quantile per fold and extract 5 diverse cold-start drugs
        mdir = f1_b['mdir']
        case_rows = []
        picked_drugs = set()
        for k in args.folds:
            if len(picked_drugs) >= 5:
                break
            vcal_lbl = os.path.join(mdir, f'fold_{k}_valcal_labels.npy')
            vcal_prb = os.path.join(mdir, f'fold_{k}_valcal_probs.npy')
            loaded = _load_test_fold_arrays(mdir, k)
            if loaded is None or not (_is_valid_npy_file(vcal_lbl) and _is_valid_npy_file(vcal_prb)):
                continue
            yt, yp, prb, _ = loaded
            if prb is None:
                continue
            vc_raw = np.load(vcal_lbl).flatten()
            vc_y0 = (vc_raw - 1).astype(int) if vc_raw.min() >= 1 else vc_raw.astype(int)
            vp = np.load(vcal_prb).astype(np.float32)

            # Compute Ordinal_LAC quantile (alpha=0.10) on val_calib
            n_cal = len(vc_y0)
            cal_scores = 1.0 - vp[np.arange(n_cal), vc_y0]
            q_level = min(1.0, np.ceil((n_cal + 1) * 0.90) / float(n_cal))
            q_hat = float(np.quantile(cal_scores, q_level, method='higher'))

            fold_split = load_fold_data(k, 'B')
            test_pairs = fold_split.test
            if len(test_pairs) != len(yt):
                continue

            # Pick 1 cold-start drug in this fold that has pairs across >= 4 distinct frequency classes
            d_ids = test_pairs[:, 0].astype(int)
            s_ids = test_pairs[:, 1].astype(int)
            for d_id in np.unique(d_ids):
                if int(d_id) in picked_drugs:
                    continue
                idxs = np.where(d_ids == d_id)[0]
                if len(np.unique(yt[idxs])) < 4 or len(idxs) < 15:
                    continue
                picked_drugs.add(int(d_id))
                d_name = drug_names[int(d_id)] if int(d_id) < len(drug_names) else f'Drug_{d_id}'
                # Select up to 4 representative pairs across classes [0, 1, 3, 4] (or available)
                for target_c in [0, 1, 3, 4]:
                    c_idxs = [ii for ii in idxs if yt[ii] == target_c]
                    if not c_idxs:
                        continue
                    # Pick the highest-confidence example for interpretability
                    best_i = max(c_idxs, key=lambda ii: float(prb[ii, yp[ii]]))
                    p_vec = prb[best_i]
                    # Greedy contiguous expansion from mode until score <= q_hat
                    mode = int(np.argmax(p_vec))
                    lo, hi = mode, mode
                    while (1.0 - p_vec[lo:hi + 1].sum()) > q_hat and (lo > 0 or hi < 4):
                        left_p = p_vec[lo - 1] if lo > 0 else -1.0
                        right_p = p_vec[hi + 1] if hi < 4 else -1.0
                        if left_p >= right_p:
                            lo -= 1
                        else:
                            hi += 1
                    se_id = int(s_ids[best_i])
                    se_name = se_names[se_id] if se_id < len(se_names) else f'SE_{se_id}'
                    true_1_5 = int(yt[best_i]) + 1
                    pred_1_5 = int(yp[best_i]) + 1
                    covered = (lo + 1) <= true_1_5 <= (hi + 1)
                    case_rows.append((
                        k, d_name, se_name, true_1_5, pred_1_5,
                        f"[{lo + 1}, {hi + 1}]", float(p_vec[mode]), "Yes" if covered else "No"
                    ))
                break

        if case_rows:
            lines.append("| Fold | Cold-Start Drug | Side Effect | True SIDER (1–5) | `MARA-DSE` $\\hat{y}$ | 90% Contiguous $[L, U]$ | $p(\\hat{y})$ | Covered? |")
            lines.append("|---:|---|---|---:|---:|---|---:|:---:|")
            for r in case_rows:
                lines.append(f"| {r[0]} | `{r[1]}` | `{r[2]}` | {r[3]} | {r[4]} | `{r[5]}` | {r[6]:.3f} | {r[7]} |")
            lines.append("")

    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    report = "\n".join(lines)
    with open(args.out_md, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"[DONE] Saved BMC Group-1 + Group-2 supplement to: {args.out_md} ({len(report):,} bytes)")


if __name__ == '__main__':
    main()
