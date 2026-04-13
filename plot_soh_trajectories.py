#!/usr/bin/env python3
"""
plot_soh_trajectories.py — Standalone SoH Trajectory Re-Plotter
═══════════════════════════════════════════════════════════════════
Re-generates SoH trajectory and scatter plots from saved ML model
.pkl files and the raw dataset CSV. No re-training required.

ROOT CAUSE OF NORMALIZATION BUG (fixed here):
  During training, each cell is sub-sampled to 100 evenly-spaced
  cycles. The ML predictions therefore cover the FULL lifecycle
  (cycles 1 → N) in 100 steps.
  In the original plot code, the x-axis was taken as
    actual_cycles[:len(yp)]   → first 100 raw cycle numbers [1..100]
  …while the predictions spanned the entire degradation range
  (SoH 1.0 → 0.6+). This made the curve look steep/unnormalized.

  FIX: use the actual sampled cycle positions from the feature
  matrix (flat_n["cycle_position"]) as the x-axis for ML preds.

  Additional fix: clip ML predictions to [0.0, 1.05] to handle
  tree-model extrapolation beyond the training distribution.

Usage:
  python plot_soh_trajectories.py \
      --data_path  dataset_v2.csv \
      --results_dir results_v4 \
      --n_cells 4 \
      --smooth          # optional: Savitzky-Golay smoothing

Output:  <results_dir>/plots/replot/
"""

import os, sys, pickle, warnings, argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.signal import savgol_filter

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════
CELL_COL   = "cell_id"
CYCLE_COL  = "cycle"
EFC_COL    = "efc"
SOH_COL    = "SoH"
SOURCE_COL = "dataset_source"

KNOWN_ML = {"LightGBM", "XGBoost", "GradBoost"}
KNOWN_DL = {"Transformer", "LSTM_Attn", "TCN", "PINN", "HYBRID"}

COLORS = {
    "LightGBM":    "#2196F3",
    "XGBoost":     "#4CAF50",
    "GradBoost":   "#FF9800",
    "Transformer": "#9C27B0",
    "LSTM_Attn":   "#E91E63",
    "TCN":         "#00BCD4",
    "PINN":        "#795548",
    "HYBRID":      "#607D8B",
    "Actual":      "#212121",
}

SPLIT_LABELS = {
    "combined_80_20":      "Combined 80/20",
    "ISU_only":            "ISU-only",
    "UofM_only":           "UofM-only",
    "ISU_train_UofM_test": "ISU → UofM",
    "UofM_train_ISU_test": "UofM → ISU",
}

CANDIDATE_FEATURES = [
    "Q_discharge", "Q_charge", "coulombic_eff",
    "mean_dQdV_low", "var_dQdV_low",
    "mean_dQdV_mid", "var_dQdV_mid",
    "mean_dQdV_high", "var_dQdV_high",
    "ic_peak_volt", "ic_peak_height",
    "Q_physics", "Q_residual",
    "physics_Q0", "physics_a", "physics_b",
    "charge_rate", "discharge_rate", "mean_dod",
    "efc",
]

MAX_CELLS_PER_FLAT = 100   # mirrors original pipeline

# ═══════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════

def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) > 0.01
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = min(len(y_true), len(y_pred))
    yt, yp = y_true[:n], y_pred[:n]
    if n < 2:
        return dict(R2=np.nan, MAE=np.nan, RMSE=np.nan, MAPE=np.nan)
    return {
        "R2":   float(r2_score(yt, yp)) if np.std(yt) > 1e-6 else np.nan,
        "MAE":  float(mean_absolute_error(yt, yp)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAPE": mape(yt, yp),
    }

# ═══════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = df.dropna(subset=[SOH_COL, CYCLE_COL])
    df = df[(df[SOH_COL] >= 0.05) & (df[SOH_COL] <= 1.10)].copy()
    df = df.sort_values([CELL_COL, CYCLE_COL]).reset_index(drop=True)
    print(f"[data] Loaded {path}: {df.shape[0]:,} rows | "
          f"{df[CELL_COL].nunique()} cells | "
          f"SoH ∈ [{df[SOH_COL].min():.3f}, {df[SOH_COL].max():.3f}]")
    return df

# ═══════════════════════════════════════════════════════════════════
# EARLY-FEATURE ENGINEERING  (mirrors build_early_features)
# ═══════════════════════════════════════════════════════════════════

def build_early_features(df: pd.DataFrame, n_early: int) -> pd.DataFrame:
    """Replicate build_early_features from the main pipeline."""
    rows = []
    for cid, grp in df.groupby(CELL_COL):
        grp   = grp.sort_values(CYCLE_COL)
        early = grp.head(n_early)
        if len(early) < max(3, min(n_early, 3)):
            continue

        feat = {CELL_COL: cid, SOURCE_COL: grp[SOURCE_COL].iloc[0]}

        for col in CANDIDATE_FEATURES:
            if col not in grp.columns:
                feat[f"{col}_mean"] = np.nan
                feat[f"{col}_std"]  = np.nan
                continue
            vals = early[col].dropna()
            feat[f"{col}_mean"] = float(vals.mean()) if len(vals) else np.nan
            feat[f"{col}_std"]  = float(vals.std())  if len(vals) > 1 else 0.0

        cyc_arr = early[CYCLE_COL].values.astype(float)
        q_col   = "Q_discharge"
        q_arr   = early[q_col].dropna().values if q_col in grp.columns else np.array([])
        soh_arr = early[SOH_COL].values

        if len(q_arr) >= 2:
            try:
                s, i = np.polyfit(cyc_arr[:len(q_arr)], q_arr, 1)
                feat["Q_discharge_slope"]     = float(s)
                feat["Q_discharge_intercept"] = float(i)
            except Exception:
                feat["Q_discharge_slope"]     = 0.0
                feat["Q_discharge_intercept"] = float(q_arr[0]) if len(q_arr) else np.nan
        else:
            feat["Q_discharge_slope"]     = 0.0
            feat["Q_discharge_intercept"] = np.nan

        if len(soh_arr) >= 2:
            try:
                feat["SoH_slope"] = float(np.polyfit(cyc_arr[:len(soh_arr)], soh_arr, 1)[0])
            except Exception:
                feat["SoH_slope"] = 0.0
        else:
            feat["SoH_slope"] = 0.0

        feat["Q_early_drop"]   = float(q_arr[0]   - q_arr[-1])   if len(q_arr) >= 2   else 0.0
        feat["SoH_early_drop"] = float(soh_arr[0] - soh_arr[-1]) if len(soh_arr) >= 2 else 0.0

        ce = early["coulombic_eff"].dropna().values if "coulombic_eff" in grp.columns else np.array([])
        feat["ce_trend"] = float(ce[-1] - ce[0]) if len(ce) >= 2 else 0.0

        ic = early["ic_peak_volt"].dropna().values if "ic_peak_volt" in grp.columns else np.array([])
        feat["ic_peak_shift"] = float(ic[-1] - ic[0]) if len(ic) >= 2 else 0.0

        feat["initial_SoH"]  = float(soh_arr[0])
        feat["max_cycle"]    = float(grp[CYCLE_COL].max())
        feat["total_cycles"] = int(len(grp))
        rows.append(feat)

    return pd.DataFrame(rows)


def build_flat_matrix(df: pd.DataFrame,
                      early_df: pd.DataFrame,
                      feat_cols: List[str],
                      cell_ids: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Build the flat (cell×cycle) feature matrix for ML prediction.
    Each cell is sub-sampled to MAX_CELLS_PER_FLAT cycles (mirrors pipeline).
    cycle_position is set to the actual cycle number — this is the x-axis
    used for trajectory plotting (KEY FIX).
    """
    early_idx = early_df.set_index(CELL_COL)
    target_cells = cell_ids if cell_ids is not None else early_df[CELL_COL].tolist()

    rows = []
    for cid in target_cells:
        if cid not in early_idx.index:
            continue
        e_row  = early_idx.loc[cid]
        df_c   = df[df[CELL_COL] == cid].sort_values(CYCLE_COL)
        if len(df_c) > MAX_CELLS_PER_FLAT:
            idx   = np.linspace(0, len(df_c) - 1, MAX_CELLS_PER_FLAT, dtype=int)
            df_c  = df_c.iloc[idx]
        for _, c_row in df_c.iterrows():
            r = {f: e_row.get(f, np.nan) for f in feat_cols if f != "cycle_position"}
            r["cycle_position"] = c_row[CYCLE_COL]   # actual cycle (varies per row)
            r[SOH_COL]          = c_row[SOH_COL]
            r[CELL_COL]         = cid
            rows.append(r)
    return pd.DataFrame(rows)

# ═══════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════

def _infer_model_name(stem: str) -> str:
    for name in sorted(list(KNOWN_ML) + list(KNOWN_DL), key=len, reverse=True):
        if stem.startswith(name):
            return name
    return stem.split("_")[0]


def load_ml_models(results_dir: str,
                   split_filter: Optional[str] = None) -> List[dict]:
    """
    Load all sklearn/LGB/XGB .pkl files from <results_dir>/models/.
    Returns list of dicts: split, model_name, n_early, features, model.
    """
    model_dir = Path(results_dir) / "models"
    if not model_dir.exists():
        print(f"[warn] Models directory not found: {model_dir}")
        return []

    loaded = []
    for pkl_path in sorted(model_dir.rglob("*.pkl")):
        try:
            with open(pkl_path, "rb") as fh:
                data = pickle.load(fh)
            if "model" not in data or not hasattr(data["model"], "predict"):
                continue
            split_name = data.get("split", pkl_path.parent.name)
            if split_filter and split_name != split_filter:
                continue
            loaded.append({
                "path":       str(pkl_path),
                "split":      split_name,
                "model_name": _infer_model_name(pkl_path.stem),
                "n_early":    int(data.get("n_early", 30)),
                "features":   list(data.get("features", [])),
                "model":      data["model"],
            })
        except Exception as e:
            print(f"[warn] Could not load {pkl_path.name}: {e}")

    print(f"[models] Loaded {len(loaded)} ML models from {model_dir}")
    return loaded

# ═══════════════════════════════════════════════════════════════════
# PREDICTION  (with normalization fix)
# ═══════════════════════════════════════════════════════════════════

def predict_ml(model,
               flat_cell: pd.DataFrame,
               feat_cols: List[str],
               smooth: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict SoH for one cell using its flat feature matrix.

    Returns
    -------
    cycle_pos : 1-D array — the sampled cycle positions (x-axis)
    y_pred    : 1-D array — predicted SoH (clipped to [0.0, 1.05])

    KEY FIX — x-axis:
        cycle_pos comes from flat_cell["cycle_position"] (the actual
        sampled cycles), NOT from the head of actual_cycles[]. Using
        actual_cycles[:n] was the original bug that made predictions
        appear "not normalised" (100 sampled predictions were assigned
        to the first 100 cycles instead of the full lifecycle).

    KEY FIX — clipping:
        Tree models (LightGBM/XGBoost/GradBoost) can extrapolate
        outside the training SoH range. We clip to [0.0, 1.05].
    """
    X          = flat_cell[feat_cols].fillna(0).values
    cycle_pos  = flat_cell["cycle_position"].values

    y_pred = model.predict(X)
    y_pred = np.clip(y_pred, 0.0, 1.05)          # ← normalization fix

    if smooth and len(y_pred) >= 11:
        wl = min(21, len(y_pred) - (1 - len(y_pred) % 2))
        wl = max(wl, 5) if wl % 2 == 1 else max(wl - 1, 5)
        if wl >= 5 and wl < len(y_pred):
            y_pred = savgol_filter(y_pred, window_length=wl, polyorder=2)
            y_pred = np.clip(y_pred, 0.0, 1.05)

    return cycle_pos, y_pred

# ═══════════════════════════════════════════════════════════════════
# HELPERS FOR CELL SELECTION
# ═══════════════════════════════════════════════════════════════════

def pick_example_cells(df: pd.DataFrame,
                       candidate_ids,
                       n: int = 4) -> List[str]:
    candidate_ids = list(candidate_ids)
    sub   = df[df[CELL_COL].isin(candidate_ids)]
    isu   = sub[sub[SOURCE_COL] == "ISU-ILCC"][CELL_COL].unique().tolist()
    uofm  = sub[sub[SOURCE_COL] == "UofM"][CELL_COL].unique().tolist()
    half  = max(1, n // 2)
    chosen = isu[:half] + uofm[:half]
    if len(chosen) < n:
        extra = [c for c in candidate_ids if c not in chosen]
        chosen += extra[: n - len(chosen)]
    return chosen[:n]

# ═══════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════

def _metric_label(m: dict) -> str:
    parts = []
    if np.isfinite(m.get("R2", np.nan)):   parts.append(f"R²={m['R2']:.4f}")
    if np.isfinite(m.get("RMSE", np.nan)): parts.append(f"RMSE={m['RMSE']:.4f}")
    if np.isfinite(m.get("MAE", np.nan)):  parts.append(f"MAE={m['MAE']:.4f}")
    return "  ".join(parts)


def plot_trajectory_comparison(
    example_cells: List[str],
    actual_soh:    Dict[str, np.ndarray],
    actual_cyc:    Dict[str, np.ndarray],
    pred_cyc:      Dict[str, Dict[str, np.ndarray]],  # {mname: {cid: cycles}}
    pred_soh:      Dict[str, Dict[str, np.ndarray]],  # {mname: {cid: soh}}
    cell_source:   Dict[str, str],
    title:         str,
    save_path:     str,
    n_early:       int = 0,
) -> None:
    n_ex   = len(example_cells)
    fig, axes = plt.subplots(1, n_ex, figsize=(6 * n_ex, 5), sharey=True)
    axes   = [axes] if n_ex == 1 else list(axes)

    for ax, cid in zip(axes, example_cells):
        # ── Actual ──────────────────────────────────────────────
        if cid in actual_soh:
            ax.plot(actual_cyc.get(cid, np.arange(len(actual_soh[cid]))),
                    actual_soh[cid],
                    color=COLORS["Actual"], lw=2.5, zorder=10, label="Actual")

        # ── Each ML model  ───────────────────────────────────────
        for mname in pred_soh:
            if cid not in pred_soh[mname]:
                continue
            cyc_p = pred_cyc[mname][cid]   # ← FIX: sampled cycle positions
            yp    = pred_soh[mname][cid]
            ax.plot(cyc_p, yp,
                    color=COLORS.get(mname, "#999"),
                    lw=1.5, alpha=0.85, label=mname)

        ax.axhline(0.8, color="red", ls="--", lw=1, alpha=0.45, label="80% EoL")
        if n_early > 0:
            ax.axvline(n_early, color="green", ls=":", lw=1.4, alpha=0.6,
                       label=f"n_early={n_early}")

        src   = cell_source.get(cid, "")
        ax.set_title(f"{cid}  ({src})" if src else cid,
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Cycle", fontsize=10)
        ax.set_ylabel("SoH",   fontsize=10)
        ax.set_ylim(0.35, 1.12)
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(len(labels), 6), fontsize=9,
               bbox_to_anchor=(0.5, -0.10))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {Path(save_path).name}")


def plot_scatter_grid(
    pred_soh:   Dict[str, Dict[str, np.ndarray]],
    actual_soh: Dict[str, np.ndarray],
    title:      str,
    save_path:  str,
) -> None:
    model_names = list(pred_soh.keys())
    n    = len(model_names)
    if n == 0:
        return
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    axes_flat  = np.array(axes).flatten() if n > 1 else [axes]

    for ax, mname in zip(axes_flat, model_names):
        yt_all, yp_all = [], []
        for cid, yp in pred_soh[mname].items():
            if cid not in actual_soh:
                continue
            yt = actual_soh[cid]
            # align to the length of predictions (sampled points)
            # actual_soh has all cycles; we compare at common length
            n_min = min(len(yt), len(yp))
            # NOTE: for scatter only we just use the yp values vs
            # actual soh at the same number of points (no x-alignment needed)
            yt_all.extend(yt[:n_min].tolist())
            yp_all.extend(yp[:n_min].tolist())

        yt_arr = np.array(yt_all)
        yp_arr = np.array(yp_all)

        if len(yt_arr) < 2:
            ax.set_visible(False)
            continue

        m = metrics(yt_arr, yp_arr)
        ax.scatter(yt_arr, yp_arr, s=1.5, alpha=0.25,
                   color=COLORS.get(mname, "#2196F3"))
        lims = [max(0.35, min(yt_arr.min(), yp_arr.min()) - 0.02),
                min(1.12, max(yt_arr.max(), yp_arr.max()) + 0.02)]
        ax.plot(lims, lims, "k--", lw=1, alpha=0.5)
        ax.set_xlim(*lims); ax.set_ylim(*lims); ax.set_aspect("equal")
        ax.set_title(f"{mname}\n{_metric_label(m)}",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("Actual SoH", fontsize=9)
        ax.set_ylabel("Predicted SoH", fontsize=9)
        ax.grid(True, alpha=0.3)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {Path(save_path).name}")


def plot_r2_bar(results_csv: str, save_path: str) -> None:
    """Cross-split R² grouped bar chart from saved CSV."""
    df = pd.read_csv(results_csv)
    df = df[df["model"].isin(KNOWN_ML)]
    if df.empty:
        return

    pivot = df.groupby(["split", "model"])["global_R2"].max().unstack()
    split_order = [s for s in ["combined_80_20", "ISU_only", "UofM_only",
                                "ISU_train_UofM_test", "UofM_train_ISU_test"]
                   if s in pivot.index]
    pivot = pivot.reindex(split_order)

    model_names = list(pivot.columns)
    n_m   = len(model_names)
    x     = np.arange(len(split_order))
    width = 0.7 / max(1, n_m)

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, mname in enumerate(model_names):
        vals   = pivot[mname].fillna(0).values
        offset = (i - n_m / 2 + 0.5) * width
        bars   = ax.bar(x + offset, vals, width, alpha=0.85,
                        color=COLORS.get(mname, "#999"), label=mname)
        for bar, val in zip(bars, vals):
            if val > 0.02:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.01, f"{val:.3f}",
                        ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([SPLIT_LABELS.get(s, s) for s in split_order],
                       fontsize=11, rotation=15, ha="right")
    ax.set_ylabel("Best R²", fontsize=12)
    ax.set_ylim(0, 1.18)
    ax.set_title("ML Models — Best R² by Data Partition",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.axhline(0, color="black", lw=0.5)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {Path(save_path).name}")

# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Standalone SoH trajectory plotter (normalization fix applied)")
    ap.add_argument("--data_path",    default="dataset_v2.csv",
                    help="Path to raw dataset CSV")
    ap.add_argument("--results_dir",  default="results_v4",
                    help="Pipeline output directory (contains models/ & csv/)")
    ap.add_argument("--n_cells",      type=int, default=4,
                    help="Number of example cells per split")
    ap.add_argument("--smooth",       action="store_true",
                    help="Apply Savitzky-Golay smoothing to ML predictions")
    ap.add_argument("--split",        default=None,
                    help="Plot only this split name (default: all)")
    ap.add_argument("--n_early",      type=int, default=None,
                    help="Force a specific n_early (default: best from CSV)")
    args = ap.parse_args()

    OUT = Path(args.results_dir) / "plots" / "replot"
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"\n{'═'*60}")
    print(f"  SoH Trajectory Re-Plotter (normalization fix)")
    print(f"  Output → {OUT}/")
    print(f"{'═'*60}\n")

    # ── Load data ────────────────────────────────────────────────
    df = load_data(args.data_path)

    actual_soh_all: Dict[str, np.ndarray] = {}
    actual_cyc_all: Dict[str, np.ndarray] = {}
    cell_source:    Dict[str, str]         = {}
    for cid, grp in df.groupby(CELL_COL):
        g = grp.sort_values(CYCLE_COL)
        actual_soh_all[cid] = g[SOH_COL].values
        actual_cyc_all[cid] = g[CYCLE_COL].values
        cell_source[cid]    = g[SOURCE_COL].iloc[0]

    # ── Load ML models ───────────────────────────────────────────
    all_models = load_ml_models(args.results_dir, split_filter=args.split)
    if not all_models:
        print("[ERROR] No ML models found. Run the main pipeline first.")
        sys.exit(1)

    # ── Determine best n_early per split from results CSV ────────
    best_ne: Dict[str, int] = {}
    csv_path = Path(args.results_dir) / "csv" / "all_experiment_results.csv"
    if args.n_early is not None:
        for m in all_models:
            best_ne[m["split"]] = args.n_early
        print(f"[config] Forced n_early = {args.n_early} for all splits")
    elif csv_path.exists():
        res_df = pd.read_csv(csv_path)
        ml_res = res_df[res_df["model"].isin(KNOWN_ML)]
        for sname, grp in ml_res.groupby("split"):
            row = grp.loc[grp["global_R2"].idxmax()]
            best_ne[sname] = int(row["n_early"])
            print(f"[csv] Best n_early for '{sname}': "
                  f"{best_ne[sname]} (R²={row['global_R2']:.4f}, "
                  f"model={row['model']})")
    else:
        # fallback: largest n_early found in pkl files
        for m in all_models:
            sn = m["split"]
            best_ne[sn] = max(best_ne.get(sn, 0), m["n_early"])
        print(f"[config] No CSV found; using largest n_early per split: {best_ne}")

    # ── Group models by (split, n_early) ─────────────────────────
    config_map: Dict[Tuple, List[dict]] = defaultdict(list)
    for m in all_models:
        config_map[(m["split"], m["n_early"])].append(m)

    splits = sorted({m["split"] for m in all_models})

    # ── Per-split loop ───────────────────────────────────────────
    for split_name in splits:
        print(f"\n{'─'*60}")
        print(f"  SPLIT: {split_name}")

        # Determine n_early to use
        ne_options = sorted({m["n_early"] for m in all_models
                             if m["split"] == split_name})
        n_early = best_ne.get(split_name, max(ne_options))
        if n_early not in ne_options:
            n_early = max(ne_options)
            print(f"  [warn] Requested n_early not found; using {n_early}")
        print(f"  Using n_early = {n_early}")

        models_here = config_map[(split_name, n_early)]
        if not models_here:
            print(f"  [skip] No models for n_early={n_early}")
            continue

        # ── Build early features & flat matrix ───────────────────
        early_df = build_early_features(df, n_early)
        all_cids = early_df[CELL_COL].tolist()

        # Use feature list from first model (all models for same
        # split/n_early share the same feature columns)
        feat_cols = models_here[0]["features"]
        if not feat_cols:
            print(f"  [skip] Empty feature list")
            continue

        print(f"  Building flat matrix for {len(all_cids)} cells "
              f"({len(feat_cols)} features)…")
        flat_df = build_flat_matrix(df, early_df, feat_cols, all_cids)
        flat_idx = flat_df.groupby(CELL_COL)   # fast per-cell access

        # ── Predict for each model ────────────────────────────────
        pred_cyc: Dict[str, Dict[str, np.ndarray]] = {}
        pred_soh: Dict[str, Dict[str, np.ndarray]] = {}

        for m_dict in models_here:
            mname = m_dict["model_name"]
            model = m_dict["model"]
            mfeat = m_dict["features"]
            if not mfeat:
                continue
            pred_cyc[mname] = {}
            pred_soh[mname] = {}
            for cid in all_cids:
                if cid not in flat_idx.groups:
                    continue
                flat_cell = flat_idx.get_group(cid)
                cyc_p, yp = predict_ml(model, flat_cell, mfeat,
                                        smooth=args.smooth)
                pred_cyc[mname][cid] = cyc_p
                pred_soh[mname][cid] = yp

        if not pred_soh:
            print("  [skip] No predictions produced")
            continue

        print(f"  Predicted {len(all_cids)} cells × "
              f"{len(pred_soh)} models")

        # ── Pick example cells ────────────────────────────────────
        example_cells = pick_example_cells(df, all_cids, args.n_cells)
        print(f"  Example cells: {example_cells}")

        smooth_tag = " (SG-smoothed)" if args.smooth else ""
        split_label = SPLIT_LABELS.get(split_name, split_name)

        # ── PLOT 1: Trajectory comparison ─────────────────────────
        plot_trajectory_comparison(
            example_cells  = example_cells,
            actual_soh     = actual_soh_all,
            actual_cyc     = actual_cyc_all,
            pred_cyc       = pred_cyc,
            pred_soh       = pred_soh,
            cell_source    = cell_source,
            title          = (f"SoH Trajectories — {split_label} | "
                              f"n_early={n_early}{smooth_tag}"),
            save_path      = str(OUT / f"trajectory_{split_name}_ne{n_early}.png"),
            n_early        = n_early,
        )

        # ── PLOT 2: Actual vs Predicted scatter ───────────────────
        plot_scatter_grid(
            pred_soh   = pred_soh,
            actual_soh = actual_soh_all,
            title      = (f"Actual vs Predicted — {split_label} | "
                          f"n_early={n_early}{smooth_tag}"),
            save_path  = str(OUT / f"scatter_{split_name}_ne{n_early}.png"),
        )

    # ── PLOT 3: Cross-split R² bar chart ─────────────────────────
    if csv_path.exists():
        print(f"\n  Generating cross-split R² bar chart…")
        plot_r2_bar(str(csv_path),
                    str(OUT / "cross_split_R2_bar.png"))

    print(f"\n{'═'*60}")
    print(f"  Done. All plots saved to:")
    print(f"  {OUT}/")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
