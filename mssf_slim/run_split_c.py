"""
Group 2.2 Experiment: Side-Effect Cold-Start (`Split C`) Ablation for MedDRA S5 (`C2`).

Partitions the 994 SIDER side effects into K disjoint folds (default K=5; or K=10 via --n_folds 10)
under the strict leak-free 4-way Protocol v2 (`train / val_select / val_calib / test`), where
held-out test side effects have ZERO observed entries in `Y_train` (`S3 = S4 = 0`).

Compares `MARA-DSE` (`F1_true_branch_attn`):
  1. `MARA_DSE_plus_S5` (`c2_se_mode='plus_ontology'`, 5 SE views WITH MedDRA S5)
  2. `MARA_DSE_no_S5`   (`c2_se_mode='original'`,      4 SE views WITHOUT MedDRA S5)

Usage on Colab (~15 min for 5 folds on T4/A100):
    python -m mssf_slim.run_split_c \
        --n_folds 5 \
        --results_dir /content/DSE/results_slim/split_c \
        --drive_dir /content/drive/MyDrive/DSE_results_slim_split_c \
        --resume
"""

import os
import sys
import copy
import time
import json
import shutil
import pickle
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from MSSF_plus.protocol import (
    N_DRUGS,
    N_SIDES,
    SHARED_DIR,
    FoldSplit,
    set_global_seed,
    get_device,
    save_fold_predictions,
)
from MSSF_plus.metrics import compute_multiclass_metrics, aggregate_fold_metrics
from MSSF_plus.views import build_fold_views
from MSSF_plus.soft_labels import build_soft_targets
from MSSF_plus.data import build_dataloaders
from MSSF_plus.conformal import evaluate_all_conformal_methods

from mssf_slim.configs import get_slim_config
from mssf_slim.model import MSSFSlimModel, get_named_children_param_breakdown
from mssf_slim.losses import (
    compute_class_weights_from_train,
    logits_to_probs,
    MSSFSlimCriterion,
)
from mssf_slim.train import evaluate_loader
from mssf_slim.summarize_stage7_test import _paired_wilcoxon_p, _win_tie_loss_str


def load_all_positive_pairs() -> np.ndarray:
    """Load all 37,071 positive (drug_idx, se_idx, freq_1_to_5) pairs from SIDER."""
    pkl_path = os.path.join(SHARED_DIR, 'drug_side.pkl')
    with open(pkl_path, 'rb') as f:
        mat = pickle.load(f)
    mat = np.asarray(mat, dtype=np.float32)
    assert mat.shape == (N_DRUGS, N_SIDES), f"Expected ({N_DRUGS},{N_SIDES}), got {mat.shape}"
    rows, cols = np.where(mat > 0.0)
    freqs = mat[rows, cols]
    pairs = np.stack([rows, cols, freqs], axis=1).astype(np.float32)
    return pairs


def make_split_c_fold(all_pairs: np.ndarray, fold: int, n_folds: int = 5, seed: int = 42) -> FoldSplit:
    """
    Deterministic Side-Effect Cold-Start (`Split C`) 4-way partition:
      - Shuffle 994 side effects once with `seed`.
      - Fold `fold` holds out 1/n_folds of side effects as `test_se`.
      - Remaining side effects are split 80% `train_se` / 10% `valsel_se` / 10% `valcal_se`.
    """
    rng = np.random.default_rng(seed)
    perm_se = rng.permutation(N_SIDES)
    se_folds = np.array_split(perm_se, n_folds)
    test_se = np.sort(se_folds[fold])
    rem_se = np.concatenate([se_folds[i] for i in range(n_folds) if i != fold])

    # Deterministic per-fold split of remaining SEs into train (80%), valsel (10%), valcal (10%)
    rng_f = np.random.default_rng(seed + 1000 + fold)
    rem_perm = rng_f.permutation(rem_se)
    n_rem = len(rem_perm)
    n_vs = max(1, int(round(0.10 * n_rem)))
    n_vc = max(1, int(round(0.10 * n_rem)))
    valsel_se = np.sort(rem_perm[:n_vs])
    valcal_se = np.sort(rem_perm[n_vs:n_vs + n_vc])
    train_se = np.sort(rem_perm[n_vs + n_vc:])

    se_col = all_pairs[:, 1].astype(np.int64)
    tr_pairs = all_pairs[np.isin(se_col, train_se)]
    vs_pairs = all_pairs[np.isin(se_col, valsel_se)]
    vc_pairs = all_pairs[np.isin(se_col, valcal_se)]
    te_pairs = all_pairs[np.isin(se_col, test_se)]

    # Verify strict zero SE overlap
    assert len(set(train_se) & set(test_se)) == 0
    assert len(set(train_se) & set(valsel_se)) == 0
    assert len(set(train_se) & set(valcal_se)) == 0

    return FoldSplit(
        fold=fold,
        split_type='C',
        train=tr_pairs,
        valsel=vs_pairs,
        valcal=vc_pairs,
        test=te_pairs,
        train_drugs=np.unique(tr_pairs[:, 0].astype(np.int64)),
        valsel_drugs=np.unique(vs_pairs[:, 0].astype(np.int64)),
        valcal_drugs=np.unique(vc_pairs[:, 0].astype(np.int64)),
        test_drugs=np.unique(te_pairs[:, 0].astype(np.int64)),
    )


def train_one_split_c_fold(
    fold_split: FoldSplit,
    exp_name: str,
    use_meddra_s5: bool,
    se_vdrop_prob: float,
    device: torch.device,
    results_dir: str,
    epochs: int = 50,
    verbose: bool = True,
) -> dict:
    fold = fold_split.fold
    fold_seed = 42 + fold
    cfg = get_slim_config('F1_true_branch_attn')
    cfg['exp_name'] = exp_name
    cfg['c2_se_mode'] = 'plus_ontology' if use_meddra_s5 else 'original'
    cfg['epochs'] = int(epochs)
    cfg['eval_test'] = True

    set_global_seed(fold_seed)
    fold_views = build_fold_views(fold_split, cfg)
    soft_res = build_soft_targets(fold_split, fold_views, cfg)

    set_global_seed(fold_seed)
    train_loader, valsel_loader, valcal_loader, test_loader = build_dataloaders(
        fold_split, fold_views, soft_res, cfg, device=device
    )

    n_drug_views = len(fold_views.drug_view_names)
    n_se_views = len(fold_views.se_view_names)

    model = MSSFSlimModel(
        cfg=cfg,
        n_drug_views=n_drug_views,
        n_se_views=n_se_views,
        profile_drug_view_indices=fold_views.profile_drug_view_indices,
        profile_se_view_indices=fold_views.profile_se_view_indices,
        drug_side_train=fold_views.drug_side_train,
        n_clusters=soft_res.n_clusters,
    ).to(device)

    total_params = int(get_named_children_param_breakdown(model)['TOTAL'])
    class_weights = compute_class_weights_from_train(fold_split.train)
    criterion = MSSFSlimCriterion(
        cfg=cfg,
        n_drug_views=n_drug_views,
        n_se_views=n_se_views,
        class_weights=class_weights,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.get('lr', 1e-4)),
        weight_decay=float(cfg.get('weight_decay', 1e-5)),
    )

    best_valsel_f1 = -1.0
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    se_prof_idx = list(fold_views.profile_se_view_indices)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            drugs = batch['drug_feat'].to(device)
            sides = batch['se_feat'].to(device)
            d_avail = batch['drug_avail'].to(device)
            s_avail = batch['se_avail'].to(device)
            fb_d9 = batch['fallback_d9'].to(device)
            fb_d10 = batch['fallback_d10'].to(device)
            d_idx = batch['drug_idx'].to(device)
            s_idx = batch['se_idx'].to(device)
            y_lbl = batch['label'].to(device)
            y_soft = batch['soft_target'].to(device) if 'soft_target' in batch else None

            # Symmetric SE-profile view dropout during Split C training (masks S3, S4)
            if se_vdrop_prob > 0.0 and len(se_prof_idx) == 2:
                b_cur = sides.shape[0]
                s_drop = torch.rand(b_cur, device=device) < se_vdrop_prob
                if torch.any(s_drop):
                    sides_3d = sides.view(b_cur, n_se_views, N_SIDES).clone()
                    s_avail = s_avail.clone()
                    for si in se_prof_idx:
                        sides_3d[s_drop, si, :] = 0.0
                        s_avail[s_drop, si] = 0.0
                    sides = sides_3d.reshape(b_cur, n_se_views * N_SIDES)

            optimizer.zero_grad()
            logits, rec_con, rec_add, mu, logvar, _, _, _ = model(
                drugs, sides, drug_avail=d_avail, se_avail=s_avail,
                fallback_d9=fb_d9, fallback_d10=fb_d10,
                drug_idx=d_idx, se_idx=s_idx,
            )
            loss = criterion(
                logits=logits,
                rec_con=rec_con,
                rec_add=rec_add,
                batch_drug=drugs,
                batch_side=sides,
                hard_labels=y_lbl,
                soft_targets=y_soft,
                mu=mu,
                logvar=logvar,
                epoch=epoch,
            )
            loss.backward()
            optimizer.step()

        vs_met, _, _, _ = evaluate_loader(
            model, valsel_loader, loss_type='ce', device=device, expected_pairs=fold_split.valsel
        )
        if float(vs_met['MacroF1']) > best_valsel_f1:
            best_valsel_f1 = float(vs_met['MacroF1'])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
            print(
                f"  [{exp_name} Split C Fold {fold}] Ep {epoch:02d}/{epochs:02d} | "
                f"valsel F1={vs_met['MacroF1']:.4f} (best={best_valsel_f1:.4f} @ ep {best_epoch})"
            )

    elapsed = time.time() - t0
    model.load_state_dict(best_state)

    vs_final, vs_y, _, vs_p = evaluate_loader(model, valsel_loader, 'ce', device, fold_split.valsel)
    _, vc_y, _, vc_p = evaluate_loader(model, valcal_loader, 'ce', device, fold_split.valcal)
    te_final, te_y, te_pred, te_p = evaluate_loader(model, test_loader, 'ce', device, fold_split.test)

    c4_test = evaluate_all_conformal_methods(
        valcal_probs=vc_p,
        valcal_labels_1_to_5=vc_y + 1,
        test_probs=te_p,
        test_labels_1_to_5=te_y + 1,
        alpha=0.10,
        seed=fold_seed,
        test_drug_ids=fold_split.test[:, 0].astype(int),
    )

    mdir = os.path.join(results_dir, f'{exp_name}_C')
    os.makedirs(mdir, exist_ok=True)
    save_fold_predictions(
        method_dir=mdir,
        fold=fold,
        test_split=fold_split.test,
        y_true_class=te_y,
        y_pred_class=te_pred,
        probs_5class=te_p,
        valcal_true_class=vc_y,
        valcal_probs_5class=vc_p,
        valsel_true_class=vs_y,
        valsel_probs_5class=vs_p,
    )
    summary = {
        'exp_name': exp_name,
        'split_type': 'C',
        'fold': fold,
        'use_meddra_s5': use_meddra_s5,
        'se_vdrop_prob': se_vdrop_prob,
        'total_params': total_params,
        'best_epoch': best_epoch,
        'elapsed_seconds': elapsed,
        'n_train': int(len(fold_split.train)),
        'n_valsel': int(len(fold_split.valsel)),
        'n_valcal': int(len(fold_split.valcal)),
        'n_test': int(len(fold_split.test)),
        'valsel_metrics': vs_final,
        'test_metrics': te_final,
        'test_conformal_0.10': c4_test,
    }
    with open(os.path.join(mdir, f'fold_{fold}_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description='Run Split C (Side-Effect Cold-Start) MedDRA S5 ablation.')
    parser.add_argument('--n_folds', type=int, default=5, help='Number of SE cold-start folds (5 or 10).')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--se_vdrop', type=float, default=0.25, help='Symmetric SE-profile (S3,S4) dropout prob.')
    parser.add_argument('--results_dir', type=str, default=os.path.join(os.getcwd(), 'results_slim', 'split_c'))
    parser.add_argument('--drive_dir', type=str, default=None)
    parser.add_argument('--out_md', type=str, default=os.path.join(os.getcwd(), 'results_slim', 'split_c_meddra_report.md'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()

    device = get_device()
    all_pairs = load_all_positive_pairs()
    os.makedirs(args.results_dir, exist_ok=True)

    configs = [
        ('MARA_DSE_plus_S5', True),
        ('MARA_DSE_no_S5', False),
    ]
    results: Dict[str, List[dict]] = {name: [] for name, _ in configs}

    for fold in range(args.n_folds):
        fold_split = make_split_c_fold(all_pairs, fold=fold, n_folds=args.n_folds, seed=42)
        for exp_name, use_s5 in configs:
            mdir = os.path.join(args.results_dir, f'{exp_name}_C')
            spath = os.path.join(mdir, f'fold_{fold}_summary.json')
            if args.resume and os.path.isfile(spath):
                with open(spath, 'r', encoding='utf-8') as f:
                    s = json.load(f)
                print(f"[RESUME] Loaded {exp_name} Split C Fold {fold} (test F1={s['test_metrics']['MacroF1']:.4f})")
            else:
                s = train_one_split_c_fold(
                    fold_split=fold_split,
                    exp_name=exp_name,
                    use_meddra_s5=use_s5,
                    se_vdrop_prob=args.se_vdrop,
                    device=device,
                    results_dir=args.results_dir,
                    epochs=args.epochs,
                )
            results[exp_name].append(s)
            if args.drive_dir:
                dst = os.path.join(args.drive_dir, f'{exp_name}_C')
                os.makedirs(dst, exist_ok=True)
                shutil.copy2(spath, os.path.join(dst, f'fold_{fold}_summary.json'))

    # Format Markdown summary report
    lines = [
        f"# Split C (Side-Effect Cold-Start, $K={args.n_folds}$) — MedDRA `S5` (`C2`) Ablation Report\n",
        f"> Protocol: Disjoint side-effect 4-way split (`train/val_select/val_calib/test`, `S3 = S4 = 0` on held-out SEs), `MARA-DSE` (`F1_true_branch_attn`), symmetric SE-profile dropout `p={args.se_vdrop}`.\n",
        "## 1. Held-Out `test` Summary (Mean ± Std)\n",
        "| Model | SE Views | Params | Macro-F1 | Weighted-F1 | Accuracy | QWK | MAE | `F1_c0` | `F1_c4` | Time/Fold (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for exp_name, use_s5 in configs:
        recs = results[exp_name]
        tm, ts = aggregate_fold_metrics([r['test_metrics'] for r in recs])
        t_arr = np.array([r['elapsed_seconds'] for r in recs])
        n_v = 5 if use_s5 else 4
        params = recs[0]['total_params']
        lines.append(
            f"| `{exp_name}` | {n_v} | {params:,} | **{tm['MacroF1']:.4f} ± {ts['MacroF1']:.4f}** | "
            f"{tm['WeightedF1']:.4f} ± {ts['WeightedF1']:.4f} | {tm['Accuracy']:.4f} ± {ts['Accuracy']:.4f} | "
            f"{tm['QWK']:.4f} ± {ts['QWK']:.4f} | {tm['MAE']:.4f} ± {ts['MAE']:.4f} | "
            f"{tm['F1_c0']:.4f} | {tm['F1_c4']:.4f} | {t_arr.mean():.1f} ± {t_arr.std():.1f} |"
        )
    lines.append("")

    # Paired comparison (+S5 vs -S5)
    f1_plus = np.array([r['test_metrics']['MacroF1'] for r in results['MARA_DSE_plus_S5']])
    f1_no = np.array([r['test_metrics']['MacroF1'] for r in results['MARA_DSE_no_S5']])
    diffs = f1_plus - f1_no
    p_w = _paired_wilcoxon_p(diffs.tolist())
    if p_w is None and len(diffs) >= 2 and not np.allclose(diffs, 0.0):
        from scipy import stats as _sp_stats
        try:
            p_w = float(_sp_stats.wilcoxon(diffs).pvalue)
        except Exception:
            p_w = None
    wtl = _win_tie_loss_str(f1_no.tolist(), f1_plus.tolist())
    p_str = f"`{p_w:.4f}`" if p_w is not None else "N/A"
    lines.append("## 2. Paired Gain of MedDRA `S5` (`MARA_DSE_plus_S5` vs `MARA_DSE_no_S5`)\n")
    lines.append(f"- **Paired $\\Delta$ Macro-F1**: `{diffs.mean():+.4f} ± {diffs.std(ddof=1):.4f}`")
    lines.append(f"- **Win / Tie / Loss (`+S5` vs `-S5`)**: `{wtl}` | **Wilcoxon $p$**: {p_str}")
    lines.append(f"- **Per-fold `+S5` F1**: `{[round(float(x), 4) for x in f1_plus]}`")
    lines.append(f"- **Per-fold `-S5` F1**: `{[round(float(x), 4) for x in f1_no]}`\n")

    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    report = "\n".join(lines)
    with open(args.out_md, 'w', encoding='utf-8') as f:
        f.write(report)
    print("\n" + report)
    print(f"[DONE] Saved Split C report to: {args.out_md}")


if __name__ == '__main__':
    main()
