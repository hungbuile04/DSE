"""
Stage 8 Layer-5 Fusion & Classifier v2 Summarizer (`mssf_slim/summarize_fusion_v2.py`).

Generates verbatim publication-ready Markdown reports (`fusion_v2_test_summarize_results.txt`
and `FUSION_V2_FINAL_REPORT.md`) comparing `F1_true_branch_attn` -> `F4_dual_warm_cold_ord`
against `slim_nodec`, internal references (`cand_A`, `slim_all_cnnshared`, `MSSF_v2_selfcorr`),
and the 5 external baselines on identical folds:

  0. Parameter Breakdown (`named_children()`) & Cross-Batch Invariance Verification (`F1..F4` vs `slim_nodec`).
  1. Strict Protocol `val_select` Model Selection Table (`F1..F4` vs `slim_nodec`) — selects the
     winning architecture strictly on `val_select` Macro-F1 before inspecting `test`.
  2. Held-Out `test` Layer-5 Fusion & Classifier Ablation Table (`Macro-F1`, `Weighted-F1`,
     `Accuracy`, `QWK`, `MAE`, `F1_c0..c4`, paired Wilcoxon vs `slim_nodec`, runtime & Peak GPU).
  3. Held-Out `test` Main Benchmark vs All 5 External Baselines (Wilcoxon + Holm-Bonferroni
     against the `val_select`-selected winner).
  4. Held-Out `test` C4 Contiguous Ordinal Conformal Prediction (`LAC`, `APS`, `Ordinal_LAC`, `Ordinal_APS`).
  5. Layer-5 Gate & 3x3 Inter-Branch Attention Interpretability Table (Warm vs Cold shift).
"""

import os
import sys
import glob
import json
import shutil
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from MSSF_plus.metrics import aggregate_fold_metrics

from mssf_slim.configs import (
    DEFAULT_RESULTS_SLIM_DIR,
    FUSION_V2_EXPERIMENTS,
    SLIM_EXPERIMENTS,
)
from mssf_slim.model import get_named_children_param_breakdown
from mssf_slim.summarize_results import (
    BASELINE_REPORT_ORDER,
    _instantiate_model_for_cfg_name,
    _is_valid_npy_file,
)
from mssf_slim.summarize_stage7_test import (
    _holm_bonferroni_adjust,
    _is_valid_json_file,
    _paired_wilcoxon_p,
    _win_tie_loss_str,
    collect_stage7_test_results,
)


ANCHOR_STAGE7_METHODS = [
    'slim_nodec',
    'cand_A',
    'slim_all_cnnshared',
    'MSSF_v2_selfcorr',
]


@torch.no_grad()
def _measure_cross_batch_leakage(exp_name: str) -> float:
    """
    Verify whether sample 0's eval output changes when samples 1..7 in the batch change.
    Legacy `Attention(384)` exhibits > 0 cross-batch mixing due to `.transpose(0, 1)` on 2D input,
    whereas `F1..F4` (`BranchFusionV2`) must achieve exact 0.000000 sample independence.
    """
    torch.manual_seed(42)
    model = _instantiate_model_for_cfg_name(exp_name).eval()
    b = 8
    f1_a = torch.randn(b, 128)
    f2_a = torch.randn(b, 128)
    f3_a = torch.randn(b, 128)
    d_av = torch.ones(b, model.n_drug_views)
    s_av = torch.ones(b, model.n_se_views)

    f1_b, f2_b, f3_b = f1_a.clone(), f2_a.clone(), f3_a.clone()
    f1_b[1:] = torch.randn(b - 1, 128)
    f2_b[1:] = torch.randn(b - 1, 128)
    f3_b[1:] = torch.randn(b - 1, 128)

    if model.fusion_mode == 'legacy':
        out_a = model.attention(torch.cat((f1_a, f2_a, f3_a), dim=1))
        out_b = model.attention(torch.cat((f1_b, f2_b, f3_b), dim=1))
    else:
        out_a, _, _ = model.attention(f1_a, f2_a, f3_a, d_av, s_av)
        out_b, _, _ = model.attention(f1_b, f2_b, f3_b, d_av, s_av)

    return float((out_a[0] - out_b[0]).abs().max().item())


def _collect_fusion_diagnostics_by_method(
    results_dir: str,
    split_type: str,
    methods: List[str],
    target_folds: List[int],
) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for m_name in methods:
        mdir = os.path.join(results_dir, f'{m_name}_{split_type}')
        if not os.path.isdir(mdir):
            continue
        diags = []
        for k in target_folds:
            spath = os.path.join(mdir, f'fold_{k}_summary.json')
            if _is_valid_json_file(spath):
                with open(spath, 'r', encoding='utf-8') as f:
                    sdata = json.load(f)
                fd = sdata.get('fusion_diagnostics')
                if isinstance(fd, dict):
                    diags.append(fd)
        if diags:
            out[m_name] = diags
    return out


def format_section0_architecture_and_invariance() -> str:
    lines = [
        "## 0. Layer-5 Architecture Parameter Breakdown & Cross-Batch Independence Audit\n",
        "| Configuration | `encoderConnection` | `encoderAddition` | `preprocess` | `crossProduction` | "
        "`attention` (Layer 5) | `det_projector` | `classifier` | **`TOTAL`** | **vs `slim_nodec`** | **Layer-5 Cross-Batch Diff** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ref_total = get_named_children_param_breakdown(_instantiate_model_for_cfg_name('slim_nodec'))['TOTAL']
    order = ['cand_A', 'slim_nodec'] + list(FUSION_V2_EXPERIMENTS)
    for m_name in order:
        if m_name not in SLIM_EXPERIMENTS:
            continue
        m_inst = _instantiate_model_for_cfg_name(m_name)
        bd = get_named_children_param_breakdown(m_inst)
        tot = bd['TOTAL']
        pct = 100.0 * (tot - ref_total) / float(ref_total)
        cb_diff = _measure_cross_batch_leakage(m_name)
        cb_tag = f"`{cb_diff:.6f}` (PASS: Exact 0)" if cb_diff <= 1e-7 else f"`{cb_diff:.6f}` (Batch-Mixed)"
        lines.append(
            f"| `{m_name}` | {bd.get('encoderConnection', 0):,} | {bd.get('encoderAddition', 0):,} | "
            f"{bd.get('preprocess', 0):,} | {bd.get('crossProduction', 0):,} | "
            f"{bd.get('attention', 0):,} | {bd.get('det_projector', 0):,} | "
            f"{bd.get('classifier', 0):,} | **{tot:,}** | `{pct:+.2f}%` | {cb_tag} |"
        )
    lines.append("")
    return "\n".join(lines)


def select_valsel_winner(
    merged_by_split: Dict[str, Dict[str, dict]],
    candidates: List[str],
    target_folds: List[int],
) -> Tuple[str, Dict[str, float]]:
    """
    Select the best configuration strictly using mean `val_select` Macro-F1 across available splits
    (prioritizing Split B + Split A average when both splits are present; tie-breaking by smaller params).
    """
    target_set = set(target_folds)
    scores: Dict[str, float] = {}
    for m_name in candidates:
        sp_means = []
        for sp in ['B', 'A']:
            col = merged_by_split.get(sp, {})
            if m_name not in col:
                continue
            vs_by_fold = col[m_name]['valsel']['by_fold']
            if target_set.issubset(set(vs_by_fold.keys())):
                sp_means.append(float(np.mean([vs_by_fold[f]['MacroF1'] for f in target_folds])))
        if sp_means:
            scores[m_name] = float(np.mean(sp_means))

    if not scores:
        return 'slim_nodec', {}

    best_m = max(
        scores.keys(),
        key=lambda m: (
            round(scores[m], 6),
            -get_named_children_param_breakdown(_instantiate_model_for_cfg_name(m))['TOTAL']
            if m in SLIM_EXPERIMENTS
            else 0,
        ),
    )
    return best_m, scores


def format_section1_valsel_selection(
    merged_by_split: Dict[str, Dict[str, dict]],
    target_folds: List[int],
    winner_name: str,
    joint_scores: Dict[str, float],
) -> str:
    fold_tag = f"Folds `{target_folds[0]}–{target_folds[-1]}` ($K={len(target_folds)}$)"
    lines = [
        f"## 1. Strict Protocol `val_select` Selection Table ({fold_tag})\n",
        f"> **Pre-Registered Selection Rule (`val_select` ONLY — `test` untouched during selection)**: "
        f"Selected Winner = **`{winner_name}`** "
        + (f"(Joint Mean `val_select` Macro-F1 = `{joint_scores[winner_name]:.4f}`).\n" if winner_name in joint_scores else ".\n"),
    ]
    target_set = set(target_folds)
    cands = ['slim_nodec'] + list(FUSION_V2_EXPERIMENTS)

    for sp in ['B', 'A']:
        col = merged_by_split.get(sp, {})
        if not col:
            continue
        lines.append(f"### 1.{1 if sp == 'B' else 2}. Split {sp} — `val_select` Fusion Progression ({fold_tag})")
        lines.append(
            "| Configuration | Params | `val_select` Macro-F1 | `val_select` QWK | `val_select` MAE | "
            "Paired $\\Delta_{\\text{val}}$ vs `slim_nodec` | W/T/L (`m` vs `slim_nodec`) | Wilcoxon $p$ |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

        ref_vs = (
            col['slim_nodec']['valsel']['by_fold']
            if ('slim_nodec' in col and target_set.issubset(set(col['slim_nodec']['valsel']['by_fold'].keys())))
            else {}
        )
        for m_name in cands:
            if m_name not in col:
                continue
            vs_map = col[m_name]['valsel']['by_fold']
            if not target_set.issubset(set(vs_map.keys())):
                continue
            sel = [vs_map[f] for f in target_folds]
            vm, vs = aggregate_fold_metrics(sel)
            p_cnt = col[m_name]['total_params']
            if ref_vs:
                m_vals = [float(vs_map[f]['MacroF1']) for f in target_folds]
                r_vals = [float(ref_vs[f]['MacroF1']) for f in target_folds]
                diffs = [m - r for m, r in zip(m_vals, r_vals)]
                d_str = f"{np.mean(diffs):+.4f} ± {np.std(diffs):.4f}"
                wtl = "—" if m_name == 'slim_nodec' else _win_tie_loss_str(r_vals, m_vals, higher_is_better=True)
                pw = _paired_wilcoxon_p(diffs)
                p_str = "`1.0000`" if m_name == 'slim_nodec' else (f"`{pw:.4f}`" if pw is not None else "N/A")
            else:
                d_str, wtl, p_str = "N/A", "N/A", "N/A"
            mark = " **(Selected)**" if m_name == winner_name else ""
            lines.append(
                f"| `{m_name}`{mark} | {p_cnt:,} | "
                f"**{vm['MacroF1']:.4f} ± {vs['MacroF1']:.4f}** | "
                f"{vm['QWK']:.4f} ± {vs['QWK']:.4f} | "
                f"{vm['MAE']:.4f} ± {vs['MAE']:.4f} | "
                f"{d_str} | `{wtl}` | {p_str} |"
            )
        lines.append("")
    return "\n".join(lines)


def format_section2_test_fusion_ablation(
    merged_by_split: Dict[str, Dict[str, dict]],
    target_folds: List[int],
) -> str:
    fold_tag = f"Folds `{target_folds[0]}–{target_folds[-1]}` ($K={len(target_folds)}$)"
    lines = [f"## 2. Layer-5 Fusion & Classifier Ablation on Held-Out `test` ({fold_tag})\n"]
    target_set = set(target_folds)
    order = ['slim_nodec'] + list(FUSION_V2_EXPERIMENTS) + ['cand_A', 'slim_all_cnnshared', 'MSSF_v2_selfcorr']

    for sp in ['B', 'A']:
        col = merged_by_split.get(sp, {})
        if not col:
            continue
        lines.append(f"### 2.{1 if sp == 'B' else 2}. Split {sp} — Held-Out `test` Fusion & Classifier Ablation")
        lines.append(
            "| Configuration | Params | `test` Macro-F1 | `test` Weighted-F1 | `test` QWK | `test` MAE | "
            "F1_c0 | F1_c4 | Paired $\\Delta_{\\text{test}}$ vs `slim_nodec` | W/T/L (`m` vs `slim_nodec`) | Wilcoxon $p$ | Time/Fold (s) | Peak GPU (MB) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        ref_t = (
            col['slim_nodec']['test_by_fold']
            if ('slim_nodec' in col and target_set.issubset(set(col['slim_nodec']['test_by_fold'].keys())))
            else {}
        )
        for m_name in order:
            if m_name not in col:
                continue
            entry = col[m_name]
            t_map = entry['test_by_fold']
            if not target_set.issubset(set(t_map.keys())):
                continue
            sel = [t_map[f] for f in target_folds]
            tm, ts = aggregate_fold_metrics(sel)
            if ref_t:
                m_vals = [float(t_map[f]['MacroF1']) for f in target_folds]
                r_vals = [float(ref_t[f]['MacroF1']) for f in target_folds]
                diffs = [m - r for m, r in zip(m_vals, r_vals)]
                d_str = f"{np.mean(diffs):+.4f} ± {np.std(diffs):.4f}"
                wtl = "—" if m_name == 'slim_nodec' else _win_tie_loss_str(r_vals, m_vals, higher_is_better=True)
                pw = _paired_wilcoxon_p(diffs)
                p_str = "`1.0000`" if m_name == 'slim_nodec' else (f"`{pw:.4f}`" if pw is not None else "N/A")
            else:
                d_str, wtl, p_str = "N/A", "N/A", "N/A"

            t_sec = (
                f"{entry['time_mean']:.1f} ± {entry['time_std']:.1f}"
                if not np.isnan(entry['time_mean'])
                else "N/A"
            )
            gpu_str = f"{entry['peak_gpu_max']:.1f}" if not np.isnan(entry['peak_gpu_max']) else "N/A"
            lines.append(
                f"| `{m_name}` | {entry['total_params']:,} | "
                f"**{tm['MacroF1']:.4f} ± {ts['MacroF1']:.4f}** | "
                f"{tm['WeightedF1']:.4f} ± {ts['WeightedF1']:.4f} | "
                f"{tm['QWK']:.4f} ± {ts['QWK']:.4f} | "
                f"{tm['MAE']:.4f} ± {ts['MAE']:.4f} | "
                f"{tm['F1_c0']:.4f} | {tm['F1_c4']:.4f} | "
                f"{d_str} | `{wtl}` | {p_str} | {t_sec} | {gpu_str} |"
            )
        lines.append("")
    return "\n".join(lines)


def format_section3_main_benchmark_vs_baselines(
    merged_by_split: Dict[str, Dict[str, dict]],
    base_by_split: Dict[str, Dict[str, dict]],
    target_folds: List[int],
    winner_name: str,
) -> str:
    fold_tag = f"Folds `{target_folds[0]}–{target_folds[-1]}` ($K={len(target_folds)}$)"
    lines = [
        f"## 3. Main Held-Out `test` Benchmark: `{winner_name}` vs External Baselines ({fold_tag})\n"
    ]
    target_set = set(target_folds)

    for sp in ['B', 'A']:
        col_s = merged_by_split.get(sp, {})
        col_b = base_by_split.get(sp, {})
        if not col_s and not col_b:
            continue
        ref_name = winner_name if winner_name in col_s else 'slim_nodec'
        ref_entry = col_s.get(ref_name)
        ref_fmap = (
            {f: float(ref_entry['test_by_fold'][f]['MacroF1']) for f in target_folds}
            if (ref_entry and target_set.issubset(set(ref_entry['test_by_fold'].keys())))
            else {}
        )

        lines.append(f"### 3.{1 if sp == 'B' else 2}. Split {sp} — Held-Out `test` Comparison vs `{ref_name}`")
        lines.append(
            f"| Group | Method | Folds | Macro-F1 | Weighted-F1 | Accuracy | QWK | MAE | "
            f"Paired $\\Delta$ F1 vs `{ref_name}` | W/T/L (`{ref_name}`) | Wilcoxon $p$ | Holm $p_{{\\text{{Holm}}}}$ |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        ordered_bases = [b for b in BASELINE_REPORT_ORDER if b in col_b] + sorted(
            [b for b in col_b.keys() if b not in BASELINE_REPORT_ORDER and b not in col_s]
        )
        thr_p_raw: Dict[str, Optional[float]] = {}
        all_p_raw: Dict[str, Optional[float]] = {}
        for b_name in ordered_bases:
            if b_name.startswith('HSTrans') and len(target_folds) > 3:
                continue
            b_entry = col_b[b_name]
            if not target_set.issubset(set(b_entry['test_by_fold'].keys())) or not ref_fmap:
                continue
            diffs = [float(b_entry['test_by_fold'][f]['MacroF1']) - ref_fmap[f] for f in target_folds]
            pv = _paired_wilcoxon_p(diffs)
            all_p_raw[b_name] = pv
            if b_name.endswith('_thr'):
                thr_p_raw[b_name] = pv

        holm_thr = _holm_bonferroni_adjust(thr_p_raw)
        holm_all = _holm_bonferroni_adjust(all_p_raw)

        internal_order = []
        for m in [ref_name, 'slim_nodec'] + list(FUSION_V2_EXPERIMENTS) + ['slim_all_cnnshared', 'MSSF_v2_selfcorr']:
            if m in col_s and m not in internal_order:
                internal_order.append(m)

        def _fmt(grp: str, m_name: str, entry: dict, is_ext: bool) -> Optional[str]:
            if not target_set.issubset(set(entry['test_by_fold'].keys())):
                return None
            sel = [entry['test_by_fold'][f] for f in target_folds]
            mm, ms = aggregate_fold_metrics(sel)
            if ref_fmap:
                c_vals = [float(entry['test_by_fold'][f]['MacroF1']) for f in target_folds]
                r_vals = [ref_fmap[f] for f in target_folds]
                diffs = [c - r for c, r in zip(c_vals, r_vals)]
                d_str = f"{np.mean(diffs):+.4f} ± {np.std(diffs):.4f}"
                wtl = "—" if m_name == ref_name else _win_tie_loss_str(c_vals, r_vals, higher_is_better=True)
                pw = _paired_wilcoxon_p(diffs)
                p_str = "`1.0000`" if m_name == ref_name else (f"`{pw:.4f}`" if pw is not None else "N/A")
                if is_ext:
                    ph = holm_thr.get(m_name) if m_name in holm_thr else holm_all.get(m_name)
                    ph_str = f"`{ph:.4f}`" if ph is not None else "N/A"
                else:
                    ph_str = "—"
            else:
                d_str, wtl, p_str, ph_str = "N/A", "N/A", "N/A", "N/A"
            return (
                f"| {grp} | `{m_name}` | `{len(target_folds)}` | "
                f"{mm['MacroF1']:.4f} ± {ms['MacroF1']:.4f} | "
                f"{mm['WeightedF1']:.4f} ± {ms['WeightedF1']:.4f} | "
                f"{mm['Accuracy']:.4f} ± {ms['Accuracy']:.4f} | "
                f"{mm['QWK']:.4f} ± {ms['QWK']:.4f} | "
                f"{mm['MAE']:.4f} ± {ms['MAE']:.4f} | "
                f"{d_str} | `{wtl}` | {p_str} | {ph_str} |"
            )

        for m_name in internal_order:
            row = _fmt("Ours / Internal", m_name, col_s[m_name], is_ext=False)
            if row:
                lines.append(row)
        for b_name in ordered_bases:
            if b_name.startswith('HSTrans') and len(target_folds) > 3:
                continue
            row = _fmt("External Baseline", b_name, col_b[b_name], is_ext=True)
            if row:
                lines.append(row)
        lines.append("")
    return "\n".join(lines)


def format_section4_conformal(
    merged_by_split: Dict[str, Dict[str, dict]],
    target_folds: List[int],
) -> str:
    lines = ["## 4. C4 Contiguous Ordinal Conformal Prediction on Held-Out `test` ($\\alpha = 0.10$)\n"]
    cands = ['slim_nodec'] + list(FUSION_V2_EXPERIMENTS)
    for sp in ['B', 'A']:
        col = merged_by_split.get(sp, {})
        if not col:
            continue
        lines.append(f"### 4.{1 if sp == 'B' else 2}. Split {sp} — Held-Out `test` Conformal Prediction ($\\alpha = 0.10$)")
        lines.append(
            "| Model | C4 Method | Pair Coverage | Drug Cov (Mean ± Std) | Avg Set Size | Singleton Rate | Contiguity |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for m_name in cands:
            if m_name not in col or not col[m_name]['test_conformal']:
                continue
            for c4_m in ['Ordinal_LAC', 'Ordinal_APS', 'LAC', 'APS']:
                c4_d = col[m_name]['test_conformal'].get(c4_m)
                if not c4_d:
                    continue
                cm, cs = c4_d['mean'], c4_d['std']
                lines.append(
                    f"| `{m_name}` | `{c4_m}` | "
                    f"{cm['empirical_coverage']:.4f} ± {cs['empirical_coverage']:.4f} | "
                    f"{cm['drug_coverage_mean']:.4f} ± {cm['drug_coverage_std']:.4f} | "
                    f"{cm['avg_set_size']:.4f} ± {cs['avg_set_size']:.4f} | "
                    f"{cm['singleton_rate']:.4f} ± {cs['singleton_rate']:.4f} | "
                    f"{cm['contiguity_rate']:.4f} |"
                )
        lines.append("")
    return "\n".join(lines)


def format_section5_gate_interpretability(
    fusion_results_dir: str,
    target_folds: List[int],
) -> str:
    lines = [
        "## 5. Layer-5 Gate & Inter-Branch Attention Interpretability (Warm vs Cold Shift)\n"
    ]
    any_data = False
    for sp in ['B', 'A']:
        diag_map = _collect_fusion_diagnostics_by_method(
            fusion_results_dir, sp, list(FUSION_V2_EXPERIMENTS), target_folds
        )
        if not diag_map:
            continue
        any_data = True
        lines.append(f"### 5.{1 if sp == 'B' else 2}. Split {sp} — Empirical Branch Gate Weights (`[EN-con, EN-add, CrossProd]`) & Regime `alpha_warm`")
        lines.append(
            "| Configuration | Regime | `w(EN-con)` | `w(EN-add)` | `w(CrossProd)` | Dual-Expert `alpha_warm` |"
        )
        lines.append("|---|---|---:|---:|---:|---:|")

        for m_name in FUSION_V2_EXPERIMENTS:
            if m_name not in diag_map:
                continue
            d_list = diag_map[m_name]
            for reg_key, reg_label in [
                ('train_warm_regime', 'Warm Regime (`D9,D10` present)'),
                ('train_counterfactual_cold_regime', 'Counterfactual Cold (`D9,D10 = 0`)'),
                ('eval_observed', f'Held-Out `test` Observed (Split {sp})'),
            ]:
                wb_folds = [
                    d[reg_key]['branch_weights_mean']
                    for d in d_list
                    if reg_key in d and 'branch_weights_mean' in d[reg_key]
                ]
                aw_folds = [
                    d[reg_key]['alpha_warm_mean']
                    for d in d_list
                    if reg_key in d and 'alpha_warm_mean' in d[reg_key]
                ]
                if not wb_folds and not aw_folds:
                    continue
                if wb_folds:
                    arr = np.asarray(wb_folds, dtype=np.float64)
                    w0 = f"{arr[:, 0].mean():.4f} ± {arr[:, 0].std():.4f}"
                    w1 = f"{arr[:, 1].mean():.4f} ± {arr[:, 1].std():.4f}"
                    w2 = f"{arr[:, 2].mean():.4f} ± {arr[:, 2].std():.4f}"
                else:
                    w0, w1, w2 = "1/3 (fixed)", "1/3 (fixed)", "1/3 (fixed)"
                if aw_folds:
                    aw_arr = np.asarray(aw_folds, dtype=np.float64)
                    aw_str = f"`{aw_arr.mean():.4f} ± {aw_arr.std():.4f}`"
                else:
                    aw_str = "—"
                lines.append(f"| `{m_name}` | {reg_label} | {w0} | {w1} | {w2} | {aw_str} |")
        lines.append("")

    if not any_data:
        lines.append("_No `fusion_diagnostics` JSON entries found yet._\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description='Summarize Stage 8 Layer-5 Fusion & Classifier v2 (`F1..F4`) results on `val_select` & `test`.'
    )
    parser.add_argument(
        '--fusion_results_dir',
        type=str,
        default=os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'fusion_v2'),
        help='Directory storing `F1..F4` fold outputs',
    )
    parser.add_argument(
        '--fusion_drive_dir',
        type=str,
        default=None,
        help='Optional Google Drive mirror for `F1..F4` outputs',
    )
    parser.add_argument(
        '--stage7_slim_dir',
        type=str,
        default=os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'test_final'),
        help='Stage 7 directory storing `slim_nodec` / `cand_A` / `slim_all_cnnshared` / `MSSF_v2_selfcorr`',
    )
    parser.add_argument(
        '--stage7_slim_drive_dir',
        type=str,
        default=None,
        help='Optional Google Drive mirror for Stage 7 `mssf_slim` outputs (`/content/drive/MyDrive/DSE_results_slim_test`)',
    )
    parser.add_argument(
        '--baseline_results_dir',
        type=str,
        default=os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'test_final_baselines'),
        help='Stage 7 directory storing external baseline `test` outputs',
    )
    parser.add_argument(
        '--baseline_drive_dir',
        type=str,
        default=None,
        help='Optional Google Drive mirror for Stage 7 external baselines (`/content/drive/MyDrive/DSE_results_v2_test`)',
    )
    parser.add_argument('--splits', nargs='+', default=['B', 'A'], choices=['A', 'B'])
    parser.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    parser.add_argument(
        '--out_raw',
        type=str,
        default=os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'fusion_v2_test_summarize_results.txt'),
    )
    parser.add_argument(
        '--out_md',
        type=str,
        default=os.path.join(DEFAULT_RESULTS_SLIM_DIR, 'FUSION_V2_FINAL_REPORT.md'),
    )
    args = parser.parse_args()

    target_folds = sorted(list(dict.fromkeys(args.folds)))
    merged_by_split: Dict[str, Dict[str, dict]] = {}
    base_by_split: Dict[str, Dict[str, dict]] = {}

    for sp in args.splits:
        col_fusion = collect_stage7_test_results(
            results_dir=args.fusion_results_dir,
            split_type=sp,
            only_folds=target_folds,
            only_methods=list(FUSION_V2_EXPERIMENTS) + list(ANCHOR_STAGE7_METHODS),
            drive_dir=args.fusion_drive_dir,
            compute_conformal=True,
        )
        col_anchor = collect_stage7_test_results(
            results_dir=args.stage7_slim_dir,
            split_type=sp,
            only_folds=target_folds,
            only_methods=list(ANCHOR_STAGE7_METHODS),
            drive_dir=args.stage7_slim_drive_dir,
            compute_conformal=True,
        )
        merged = dict(col_anchor)
        merged.update(col_fusion)
        merged_by_split[sp] = merged

        if args.baseline_results_dir or args.baseline_drive_dir:
            eff_bdir = args.baseline_results_dir or os.path.join(DEFAULT_RESULTS_SLIM_DIR, '_fusion_v2_base_cache')
            base_by_split[sp] = collect_stage7_test_results(
                results_dir=eff_bdir,
                split_type=sp,
                only_folds=target_folds,
                only_methods=None,
                drive_dir=args.baseline_drive_dir,
                compute_conformal=False,
            )
        else:
            base_by_split[sp] = {}

    winner_name, joint_scores = select_valsel_winner(
        merged_by_split=merged_by_split,
        candidates=['slim_nodec'] + list(FUSION_V2_EXPERIMENTS),
        target_folds=target_folds,
    )

    sections = [
        "# Stage 8 Layer-5 Fusion & Classifier v2 Evaluation Report (`F1 -> F4`)\n",
        format_section0_architecture_and_invariance(),
        format_section1_valsel_selection(merged_by_split, target_folds, winner_name, joint_scores),
        format_section2_test_fusion_ablation(merged_by_split, target_folds),
        format_section3_main_benchmark_vs_baselines(merged_by_split, base_by_split, target_folds, winner_name),
        format_section4_conformal(merged_by_split, target_folds),
        format_section5_gate_interpretability(args.fusion_results_dir, target_folds),
    ]
    report_body = "\n".join(sections)

    cmd_str = "python -m mssf_slim.summarize_fusion_v2 " + " ".join(sys.argv[1:])
    header = f"SCRIPT: mssf_slim/summarize_fusion_v2.py\nCOMMAND: {cmd_str}\n" + ("=" * 110) + "\n"
    full_txt = header + report_body

    for p in [args.out_raw, args.out_md]:
        if p:
            os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    if args.out_raw:
        with open(args.out_raw, 'w', encoding='utf-8') as f:
            f.write(full_txt)
    if args.out_md:
        with open(args.out_md, 'w', encoding='utf-8') as f:
            f.write(report_body)

    print(full_txt)


if __name__ == '__main__':
    main()
