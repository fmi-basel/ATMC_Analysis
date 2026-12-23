from __future__ import annotations

from itertools import product
from typing import Optional, Union

from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scanpy as sc
import numpy as np
import phenograph
import anndata

from Functions.Fcts_Base import remove_uns
from Functions.Fcts_Plotting import save_fig


"""
***
DIMRED / CLUSTERING FUNCTIONS
***
"""


def _as_dense_array(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def _flatten_vector(x):
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    return np.asarray(x).reshape(-1)


def _validate_dimred_feats(ad, dimred_feats, allow_none=False):
    if dimred_feats is None:
        if allow_none:
            return
        raise ValueError("dimred_feats is empty.")
    if not len(dimred_feats):
        raise ValueError("dimred_feats is empty.")
    missing = [f for f in dimred_feats if f not in ad.var_names]
    if missing:
        raise ValueError(f"Some features in dimred_feats not found: {missing}")


def _check_finite_matrix(matrix, err_msg):
    arr = _as_dense_array(matrix)
    if not np.isfinite(arr).all():
        raise ValueError(err_msg)


def _validate_color_percentiles(color_percentiles):
    if color_percentiles is None:
        return None
    if not isinstance(color_percentiles, (tuple, list)) or len(color_percentiles) != 2:
        raise ValueError("color_percentiles must be a tuple/list of length 2, e.g. (1, 99).")
    lo, hi = color_percentiles
    lo = float(lo)
    hi = float(hi)
    if not (0 <= lo < hi <= 100):
        raise ValueError("color_percentiles must satisfy 0 <= low < high <= 100.")
    return (lo, hi)


def _compute_color_limits(values, color_percentiles=(1, 99)):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None

    cp = _validate_color_percentiles(color_percentiles)
    if cp is None:
        return float(np.min(finite)), float(np.max(finite))

    vmin, vmax = np.percentile(finite, cp)
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return float(np.min(finite)), float(np.max(finite))

    if vmin == vmax:
        return float(np.min(finite)), float(np.max(finite))

    return float(vmin), float(vmax)


def _get_feature_matrix(ad, dimred_feats=None, representation=None, allow_obsm=False, copy=True):
    """
    Returns
    -------
    ad_sub : AnnData
    matrix : matrix-like
    use_rep : str
        "X" or an obsm key
    rep_kind : str
        one of {"X", "layer", "obsm"}
    """
    if representation is None:
        ad_sub = ad[:, dimred_feats].copy() if dimred_feats is not None else (ad.copy() if copy else ad)
        return ad_sub, ad_sub.X, "X", "X"

    if representation in ad.layers:
        ad_sub = ad[:, dimred_feats].copy() if dimred_feats is not None else (ad.copy() if copy else ad)
        ad_sub.X = ad_sub.layers[representation].copy() if copy else ad_sub.layers[representation]
        return ad_sub, ad_sub.X, "X", "layer"

    if representation in ad.obsm:
        if not allow_obsm:
            raise ValueError(
                f"Representation '{representation}' is in ad.obsm, but this function expects X/layer-style feature matrices."
            )
        ad_sub = ad.copy() if copy else ad
        return ad_sub, ad_sub.obsm[representation], representation, "obsm"

    raise ValueError(f"Representation '{representation}' not found in ad.layers or ad.obsm.")


def _get_plot_vector(ad, feat, representation=None):
    if feat in ad.obs.columns:
        return ad.obs[feat], "obs"

    if feat in ad.var_names:
        if representation is not None and representation in ad.layers:
            vec = ad[:, feat].layers[representation]
        else:
            vec = ad[:, feat].X
        return _flatten_vector(vec), "var"

    return None, "missing"


def _get_2d_coords_for_plotting(ad, visualize_on=None, fallback_matrix=None, fallback_to_pca=True, random_state=0):
    def _get_coords_from_obsm(key):
        if key in ad.obsm:
            X = ad.obsm[key]
            if X.ndim == 2 and X.shape[1] >= 2:
                return X[:, :2], key
        return None, None

    if visualize_on is not None:
        coords, name = _get_coords_from_obsm(visualize_on)
        if coords is not None:
            return coords, name
        if not fallback_to_pca:
            raise ValueError(f"Requested visualize_on='{visualize_on}' not available or not 2D.")

    for key in ["X_umap", "X_tsne", "X_pca", "X_diffmap"]:
        coords, name = _get_coords_from_obsm(key)
        if coords is not None:
            return coords, name

    if not fallback_to_pca or fallback_matrix is None:
        raise ValueError("No 2D embedding available for plotting and fallback_to_pca is False.")

    M = _as_dense_array(fallback_matrix)
    if not np.isfinite(M).all():
        raise ValueError("Fallback PCA input contains non-finite values.")

    tmp = anndata.AnnData(X=M)
    sc.pp.pca(tmp, n_comps=2, random_state=random_state, copy=False)
    return tmp.obsm["X_pca"][:, :2], "PCA(2) fallback"


def select_dimred_features(ad, remove_features, condition_cols=("Medium", "Cell_line", "ABs", "Other"),
                           plate_col="Barcode", well_col="Well", exclude_saturated=True, max_mode_fraction=0.95,
                           max_well_effect=0.3, min_reliability=0.2, max_correlation=0.9, n_splits=20, seed=0,
                           plot=True):
    """Select the features used for dimensionality reduction and clustering.

    Each feature gets the first reason that applies (table in ad.uns["feature_selection"]):
    1. "missing values": NaN for some objects, e.g. a staining missing from an antibody mix;
       PCA/UMAP/clustering cannot handle NaN.
    2. "removed by name": the name contains one of remove_features.
    3. "saturated": listed in ad.uns["saturated_features"] by check_saturation (if exclude_saturated).
    4. "near-constant": one value in more than max_mode_fraction of the objects (e.g. mostly 0).
    5. "well effect": the share of the variance within a condition that comes from differences between
       its replicate wells (intraclass correlation) is above max_well_effect. Organoids of one condition
       should not depend on their well; a high share points to technical variation (e.g. uneven
       staining) that would make wells instead of biology shape the embedding.
    6. "not reproducible": the split-half reliability of the differences between conditions is below
       min_reliability. On each plate, the wells of every condition are split randomly into two halves,
       and the condition means of the two halves are correlated over conditions (Spearman-Brown
       corrected, averaged over n_splits splits). Low = the condition differences are mostly noise.
       Features without any condition effect also score low; min_reliability=None keeps them.
    7. "redundant with <feature>": |Spearman correlation| > max_correlation with a kept, more reliable
       feature. Redundant features would count the same property several times in a PCA.

    All statistics use rank-based normal scores within plates (within plate x condition for the well
    effect), so they do not depend on log1p/Yeo-Johnson, skew or plate shifts.

    Parameters:
    - ad (anndata.AnnData): Input object; ad.X is inspected.
    - remove_features (list of str): Substrings; any feature whose name contains one is dropped.
    - condition_cols (list of str): Columns in ad.obs that together define a condition.
    - plate_col, well_col (str): Columns in ad.obs with the plate ID and the well name.
    - exclude_saturated (bool): Drop ad.uns["saturated_features"].
    - max_mode_fraction (float): Largest allowed share of the most common value.
    - max_well_effect (float or None): Largest allowed well effect (0-1); None skips this step.
    - min_reliability (float or None): Smallest allowed split-half reliability; None skips this step.
    - max_correlation (float or None): Largest allowed |correlation| with a kept feature; None skips it.
    - n_splits (int), seed (int): Random splits for the reliability.
    - plot (bool): Plot well effect vs. reliability of the features.

    Returns:
    - used_features (list of str): Feature names safe to pass as `dimred_feats`.
    """
    from Functions.Fcts_QC import _BLUE, _GRAY, _GRAY_LIGHT, _INK_SECONDARY, _condition_labels, _normal_scores

    df = ad.to_df().astype(np.float64)
    reason = pd.Series("", index=df.columns, dtype=object)

    def assign(mask, text):
        reason[(reason == "").to_numpy() & np.asarray(mask, dtype=bool)] = text

    assign(df.isna().any(), "missing values")
    assign([any(rf in f for rf in remove_features) for f in df.columns], "removed by name")
    if exclude_saturated:
        assign(df.columns.isin(list(ad.uns.get("saturated_features", []))), "saturated")
    mode_fraction = df.apply(lambda c: c.value_counts(normalize=True).iloc[0] if c.notna().any() else np.nan)
    assign(mode_fraction > max_mode_fraction, "near-constant")

    candidates = list(reason.index[reason == ""])
    plate = ad.obs[plate_col].astype(str).to_numpy()
    well = ad.obs[well_col].astype(str).to_numpy()
    condition = _condition_labels(ad.obs, [c for c in condition_cols if c in ad.obs.columns])
    well_effect = pd.Series(np.nan, index=df.columns)
    reliability = pd.Series(np.nan, index=df.columns)
    if candidates:
        X = df[candidates]
        scores = _normal_scores(X, plate)
        well_effect[candidates] = _well_effect(_normal_scores(X, [plate, condition]), plate, condition, well)
        reliability[candidates] = _split_half_reliability(scores, plate, condition, well, n_splits, seed)
        if max_well_effect is not None:
            assign(well_effect > max_well_effect, "well effect")
        if min_reliability is not None:
            assign(reliability < min_reliability, "not reproducible")

        remaining = list(reliability[reason == ""].sort_values(ascending=False, na_position="last").index)
        if max_correlation is not None and len(remaining) > 1:
            rng = np.random.default_rng(seed)
            rows = rng.choice(len(scores), size=min(len(scores), 5000), replace=False)
            # Pearson correlation of normal scores ~ Spearman correlation
            corr = np.abs(np.corrcoef(scores[remaining].to_numpy()[rows], rowvar=False))
            kept = []
            for j, feat in enumerate(remaining):
                if kept and np.nanmax(corr[j, kept]) > max_correlation:
                    reason[feat] = f"redundant with {remaining[kept[int(np.nanargmax(corr[j, kept]))]]}"
                else:
                    kept.append(j)

    selection = pd.DataFrame({"reason": reason.replace("", "kept"), "mode_fraction": mode_fraction,
                              "well_effect": well_effect, "reliability": reliability})
    ad.uns["feature_selection"] = selection
    used_features = list(reason.index[reason == ""])

    summary = selection["reason"].str.replace(r"^redundant with .*", "redundant", regex=True).value_counts()
    print(f"Selected {len(used_features)} of {len(df.columns)} features. Dropped: "
          + ", ".join(f"{n} {r}" for r, n in summary.items() if r != "kept") + ". See ad.uns['feature_selection'].")
    if not used_features:
        import warnings
        warnings.warn("select_dimred_features: no features remain after filtering. Check the thresholds.")

    if plot and candidates:
        tested = selection.loc[candidates]
        groups = [("kept", tested["reason"] == "kept", _BLUE),
                  ("well effect / not reproducible", tested["reason"].isin(["well effect", "not reproducible"]), _GRAY),
                  ("redundant", tested["reason"].str.startswith("redundant"), _GRAY_LIGHT)]
        fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
        for label, mask, color in groups:
            ax.scatter(tested.loc[mask, "well_effect"], tested.loc[mask, "reliability"], s=14, color=color,
                       edgecolors="white", linewidths=0.4, label=f"{label} ({int(mask.sum())})")
        if max_well_effect is not None:
            ax.axvline(max_well_effect, color=_INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)))
        if min_reliability is not None:
            ax.axhline(min_reliability, color=_INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)))
        ax.set_xlabel("Well effect (share of within-condition variance between replicate wells)")
        ax.set_ylabel("Split-half reliability of condition differences")
        ax.legend(frameon=False, loc="lower right")
        fig.suptitle("Feature selection (dashed: thresholds)")
        plt.show()
    return used_features


def _well_effect(scores, plate, condition, well):
    """Intraclass correlation of the replicate wells within plate x condition (pooled one-way ANOVA)."""
    well_mean = scores.groupby([plate, well]).transform("mean")
    group_mean = scores.groupby([plate, condition]).transform("mean")
    n = len(scores)
    n_wells = len(pd.MultiIndex.from_arrays([plate, well]).unique())
    n_groups = len(pd.MultiIndex.from_arrays([plate, condition]).unique())
    if n_wells <= n_groups or n <= n_wells:
        return pd.Series(np.nan, index=scores.columns)
    ms_between = ((well_mean - group_mean) ** 2).sum() / (n_wells - n_groups)
    ms_within = ((scores - well_mean) ** 2).sum() / (n - n_wells)
    n0 = n / n_wells
    return ((ms_between - ms_within) / (ms_between + (n0 - 1) * ms_within)).clip(lower=0)


def _split_half_reliability(scores, plate, condition, well, n_splits, seed):
    """Spearman-Brown corrected correlation of condition means between random halves of their wells."""
    profiles = scores.groupby([plate, well]).mean()
    keys = pd.DataFrame({"condition": condition}).groupby([plate, well]).first().reset_index()
    keys.columns = ["plate", "well", "condition"]
    usable = (keys.groupby(["plate", "condition"])["well"].transform("size") >= 2).to_numpy()
    if usable.sum() < 6:
        return pd.Series(np.nan, index=scores.columns)
    rng = np.random.default_rng(seed)
    correlations = []
    for _ in range(n_splits):
        order = rng.permutation(len(keys))
        half = np.empty(len(keys), dtype=int)
        half[order] = keys.iloc[order].groupby(["plate", "condition"]).cumcount().to_numpy() % 2
        groups = [keys["plate"].to_numpy()[usable], keys["condition"].to_numpy()[usable], half[usable]]
        means = profiles[usable].groupby(groups).mean()
        a, b = means.xs(0, level=2), means.xs(1, level=2)
        # Only differences between conditions within a plate count
        a = a - a.groupby(level=0).transform("mean")
        b = b - b.groupby(level=0).transform("mean")
        correlations.append(a.corrwith(b))
    r = pd.concat(correlations, axis=1).mean(axis=1)
    return 2 * r / (1 + r)


def compute_PCA(
    ad,
    plot_feat,
    number_components=20,
    dimred_feats=None,
    representation=None,
    clip=None,
    palette="magma",
    save_plot=False,
    dot_size=5,
    alpha=0.7,
    color_percentiles=(1, 99),
):
    """Run PCA and plot consecutive principal-component pairs coloured by chosen features.

    Parameters:
    - ad (anndata.AnnData): Input object. Not modified; a copy is returned.
    - plot_feat (str or list of str): Features to colour by. Each may be an obs column
      (categorical hue) or a var name (continuous colour map).
    - number_components (int): Number of principal components to compute.
    - dimred_feats (list of str or None): Features to run PCA on; None uses all of them.
    - representation (str or None): Key in ad.layers to use instead of ad.X (e.g. "robust_scaled").
    - clip (float or None): Clip the values to [-clip, clip] before the PCA, e.g. 10 for a scaled
      layer (SD units). PCA maximizes variance, so a few extreme organoids in one feature can
      otherwise take over a component. None: no clipping.
    - palette (str): Colour map for continuous features.
    - save_plot (bool): Save the figures to ad.uns["plot_dir"].
    - dot_size (float), alpha (float): Scatter point size and opacity.
    - color_percentiles (tuple or None): Percentile range for continuous colour limits.

    Returns:
    - ad (anndata.AnnData): Copy with X_pca in .obsm, PCs in .varm and pca info in .uns.
    """
    if isinstance(plot_feat, str):
        plot_feat = [plot_feat]

    if number_components < 2:
        raise ValueError("number_components must be at least 2.")

    color_percentiles = _validate_color_percentiles(color_percentiles)

    if dimred_feats is not None:
        _validate_dimred_feats(ad, dimred_feats, allow_none=True)

    ad = ad.copy()

    ad_pca, data, _, _ = _get_feature_matrix(
        ad,
        dimred_feats=dimred_feats,
        representation=representation,
        allow_obsm=False,
        copy=True,
    )

    _check_finite_matrix(data, "Input data contains non-finite values. Please preprocess or filter before PCA.")

    if clip is not None:
        data = _as_dense_array(data)
        clipped = np.abs(data) > clip
        print(f"Clipped {clipped.sum()} values ({clipped.mean():.2%}) in {clipped.any(axis=0).sum()} of "
              f"{data.shape[1]} features to ±{clip:g} before the PCA.")
        ad_pca.X = np.clip(data, -clip, clip)

    ad_pca.obsm.pop("X_pca", None)
    ad_pca.uns.pop("pca", None)
    ad_pca.varm.pop("PCs", None)

    n_comps_max = min(ad_pca.n_obs, ad_pca.n_vars)
    if number_components > n_comps_max:
        raise ValueError(f"number_components={number_components} exceeds min(n_obs, n_vars)={n_comps_max}.")

    sc.pp.pca(
        ad_pca,
        n_comps=number_components,
        layer=None,
        random_state=0,
        copy=False,
    )

    ad.obsm["X_pca"] = ad_pca.obsm["X_pca"].copy()
    ad.uns["pca"] = ad_pca.uns.get("pca", {}).copy()

    if dimred_feats is None:
        ad.varm["PCs"] = ad_pca.varm["PCs"].copy()
    else:
        comps = ad_pca.varm["PCs"].shape[1]
        pcs_full = np.full((ad.n_vars, comps), np.nan, dtype=np.float32)
        sel_idx = [ad.var_names.get_loc(f) for f in dimred_feats]
        pcs_full[sel_idx, :] = ad_pca.varm["PCs"]
        ad.varm["PCs"] = pcs_full

    pcs = ad.obsm["X_pca"]
    var_ratio = np.asarray(ad.uns["pca"].get("variance_ratio", []))

    n_pc_pairs = pcs.shape[1] // 2
    n_feats = len(plot_feat)

    fig, ax = plt.subplots(
        nrows=n_pc_pairs,
        ncols=n_feats,
        figsize=(4 * n_feats, 3.5 * n_pc_pairs),
        gridspec_kw={"hspace": 0.4, "wspace": 0.5},
        squeeze=False,
    )
    fig.subplots_adjust(top=0.90, wspace=0.5, hspace=0.4)

    for col, feat in enumerate(plot_feat):
        iterator = 1
        for row in range(n_pc_pairs):
            axis = ax[row, col]
            values, kind = _get_plot_vector(ad, feat, representation=representation)

            if kind == "obs":
                hue_data = values
                n_cat = hue_data.nunique() if hasattr(hue_data, "nunique") else None
                palette_used = "tab10" if n_cat is not None and n_cat <= 10 else "Set2"
                sns.scatterplot(
                    ax=axis,
                    x=pcs[:, iterator - 1],
                    y=pcs[:, iterator],
                    hue=hue_data,
                    s=dot_size,
                    alpha=alpha,
                    palette=palette_used,
                    legend="brief" if row == 0 else False,
                    edgecolor="none",
                )
            elif kind == "var":
                vmin, vmax = _compute_color_limits(values, color_percentiles=color_percentiles)
                scatter = axis.scatter(
                    pcs[:, iterator - 1],
                    pcs[:, iterator],
                    c=values,
                    cmap=palette,
                    s=dot_size,
                    alpha=alpha,
                    edgecolor="none",
                    vmin=vmin,
                    vmax=vmax,
                )
                if row == 0:
                    divider = make_axes_locatable(axis)
                    cax = divider.append_axes("right", size="5%", pad=0.05)
                    cbar = fig.colorbar(scatter, cax=cax, orientation="vertical")
                    cbar.ax.tick_params(labelsize=8)
            else:
                axis.text(0.5, 0.5, f"Feature '{feat}' not found", ha="center", va="center", fontsize=10)
                axis.set_axis_off()
                iterator += 2   # keep the PC pairing in step with the row index
                continue

            x_var = float(var_ratio[iterator - 1] * 100.0) if var_ratio.size >= iterator else np.nan
            y_var = float(var_ratio[iterator] * 100.0) if var_ratio.size >= iterator + 1 else np.nan

            axis.set_xlabel(f"PC{iterator}\nExplained var: {x_var:.2f}%", fontsize=9)
            axis.set_ylabel(f"PC{iterator + 1}\nExplained var: {y_var:.2f}%", fontsize=9)
            axis.tick_params(left=True, bottom=True, labelsize=8)
            axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
            axis.set_title(feat if row == 0 else "", fontsize=12 if row == 0 else None, y=1.03 if row == 0 else None)
            axis.set_xticklabels([])
            axis.set_yticklabels([])
            iterator += 2

    if save_plot:
        save_fig(fig, ad.uns["plot_dir"], "PCA", dpi=300)

    if "PCs" in ad.varm and ad.varm["PCs"] is not None:
        n_loadings = ad.varm["PCs"].shape[1]
        comps = [f"PC{i + 1}" for i in range(n_loadings)]
        mask = ~np.isnan(ad.varm["PCs"]).any(axis=1)

        pca_loadings = pd.DataFrame(
            ad.varm["PCs"][mask, :n_loadings],
            index=ad.var_names[mask],
            columns=comps,
        )

        fig, ax = plt.subplots(1, 1, figsize=(6, 15))
        sns.heatmap(
            pca_loadings,
            ax=ax,
            cmap="RdBu_r",
            center=0,
            robust=True,
            cbar=True,
            cbar_kws={"shrink": 0.5},
        )
        ax.set_title("PCA Loadings", fontsize=16, y=1.02)
        ax.xaxis.set_ticks_position("bottom")
        ax.tick_params(axis="x", labelrotation=45, labelsize=10)
        fig.subplots_adjust(top=0.97, bottom=0.08, left=0.18, right=0.95)

        if save_plot:
            save_fig(fig, ad.uns["plot_dir"], "PCA_Heatmap", dpi=300)

    return ad


def compute_DC(
    ad,
    plot_feat,
    number_components=20,
    n_neighbors=15,
    dimred_feats=None,
    representation=None,
    palette="magma",
    save_plot=False,
    dot_size=5,
    alpha=0.7,
    color_percentiles=(1, 99),
):
    """Run a diffusion map and plot consecutive diffusion-component pairs.

    The first diffusion component is constant and is skipped, so plotting starts at DC2.

    Parameters:
    - ad (anndata.AnnData): Input object. Not modified; a copy is returned.
    - plot_feat (str or list of str): Features to colour by (obs column or var name).
    - number_components (int): Number of diffusion components to compute.
    - n_neighbors (int): Neighbourhood size for the underlying kNN graph.
    - dimred_feats (list of str or None): Features to use; None uses all of them.
    - representation (str or None): Key in ad.layers, or in ad.obsm (e.g. "X_pca").
    - palette, save_plot, dot_size, alpha, color_percentiles: As in compute_PCA.

    Returns:
    - ad (anndata.AnnData): Copy with X_diffmap in .obsm and diffmap_evals in .uns.
    """
    if isinstance(plot_feat, str):
        plot_feat = [plot_feat]

    color_percentiles = _validate_color_percentiles(color_percentiles)
    _validate_dimred_feats(ad, dimred_feats, allow_none=True)

    ad = ad.copy()

    ad_sub, data, use_rep, _ = _get_feature_matrix(
        ad,
        dimred_feats=dimred_feats,
        representation=representation,
        allow_obsm=True,
        copy=True,
    )

    _check_finite_matrix(data, "Input data contains non-finite values. Please preprocess or filter before diffusion mapping.")

    ad_sub.uns.pop("neighbors", None)
    ad_sub.obsm.pop("X_diffmap", None)
    ad_sub.uns.pop("diffmap_evals", None)

    sc.pp.neighbors(ad_sub, n_neighbors=n_neighbors, use_rep=use_rep)
    sc.tl.diffmap(ad_sub, n_comps=number_components)

    diffmap_all = ad_sub.obsm["X_diffmap"].copy()
    ad.obsm["X_diffmap"] = diffmap_all
    ad.uns["diffmap_evals"] = ad_sub.uns["diffmap_evals"].copy()

    start_idx = 1
    end_idx = min(number_components + 1, diffmap_all.shape[1])
    pcs = diffmap_all[:, start_idx:end_idx]

    n_dc_pairs = pcs.shape[1] // 2
    n_feats = len(plot_feat)

    fig, ax = plt.subplots(
        nrows=n_dc_pairs,
        ncols=n_feats,
        figsize=(4 * n_feats, 3.5 * n_dc_pairs),
        gridspec_kw={"hspace": 0.4, "wspace": 0.3},
        squeeze=False,
    )
    fig.subplots_adjust(top=0.95, wspace=0.3, hspace=0.4)

    for col, feat in enumerate(plot_feat):
        idx = 0
        for row in range(n_dc_pairs):
            axis = ax[row, col]
            values, kind = _get_plot_vector(ad, feat, representation=representation)

            if kind == "obs":
                hue_data = values
                n_cat = hue_data.nunique() if hasattr(hue_data, "nunique") else None
                palette_used = "tab10" if n_cat is not None and n_cat <= 10 else "Set2"
                sns.scatterplot(
                    ax=axis,
                    x=pcs[:, idx],
                    y=pcs[:, idx + 1],
                    hue=hue_data,
                    s=dot_size,
                    alpha=alpha,
                    palette=palette_used,
                    legend="brief" if row == 0 else False,
                    edgecolor="none",
                )
            elif kind == "var":
                vmin, vmax = _compute_color_limits(values, color_percentiles=color_percentiles)
                scatter = axis.scatter(
                    pcs[:, idx],
                    pcs[:, idx + 1],
                    c=values,
                    cmap=palette,
                    s=dot_size,
                    alpha=alpha,
                    edgecolor="none",
                    vmin=vmin,
                    vmax=vmax,
                )
                if row == 0:
                    divider = make_axes_locatable(axis)
                    cax = divider.append_axes("right", size="5%", pad=0.05)
                    cbar = fig.colorbar(scatter, cax=cax, orientation="vertical")
                    cbar.ax.tick_params(labelsize=8)
            else:
                axis.text(0.5, 0.5, f"Feature '{feat}' not found", ha="center", va="center", fontsize=10)
                axis.set_axis_off()
                idx += 2
                continue

            axis.set_xlabel(f"DC{idx + 1}", fontsize=9)
            axis.set_ylabel(f"DC{idx + 2}", fontsize=9)
            axis.tick_params(left=True, bottom=True, labelsize=8)
            axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
            axis.set_title(feat if row == 0 else "", fontsize=12 if row == 0 else None)
            axis.set_xticklabels([])
            axis.set_yticklabels([])
            idx += 2

    if save_plot:
        save_fig(fig, ad.uns["plot_dir"], "DiffusionComponents", dpi=300)

    return ad


def compute_UMAP(
    ad,
    plot_feat,
    n_neighbors,
    min_dist,
    dimred_feats,
    save_plot=False,
    representation=None,
    palette="magma",
    dot_size=5,
    alpha=0.7,
    color_percentiles=(1, 99),
):
    """Run UMAP, optionally sweeping several parameter combinations.

    Passing lists for n_neighbors and/or min_dist plots every combination as a grid. Only one
    embedding can be stored, so .obsm["X_umap"] holds the last combination computed; the
    function prints which one that was.

    Parameters:
    - ad (anndata.AnnData): Input object. Not modified; a copy is returned.
    - plot_feat (str or list of str): Features to colour by. In a sweep only the first is used.
    - n_neighbors (int or list of int): UMAP neighbourhood size(s).
    - min_dist (float or list of float): UMAP minimum distance(s).
    - dimred_feats (list of str): Features to use. Ignored when `representation` is an obsm key.
    - save_plot (bool): Save the figure to ad.uns["plot_dir"].
    - representation (str or None): Key in ad.layers, or in ad.obsm (e.g. "X_pca").
    - palette, dot_size, alpha, color_percentiles: As in compute_PCA.

    Returns:
    - ad (anndata.AnnData): Copy with X_umap in .obsm.
    """
    ad = remove_uns(ad, keys_to_remove=["ome_zarr_dict", "ome_zarr_df"])
    _validate_dimred_feats(ad, dimred_feats, allow_none=False)
    color_percentiles = _validate_color_percentiles(color_percentiles)

    ad = ad.copy()

    if isinstance(plot_feat, str):
        plot_feat = [plot_feat]
    if isinstance(n_neighbors, int):
        n_neighbors = [n_neighbors]
    if isinstance(min_dist, (int, float)):
        min_dist = [min_dist]

    combos = list(product(n_neighbors, min_dist))
    nrows = len(min_dist)
    ncols = len(n_neighbors)

    if len(combos) == 1:
        fig, ax_grid = plt.subplots(1, len(plot_feat), figsize=(4 * len(plot_feat), 4))
        if len(plot_feat) == 1:
            ax_grid = [ax_grid]
        fig.subplots_adjust(top=0.82, wspace=0.25)
    else:
        fig, ax_grid = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows), squeeze=False)
        fig.subplots_adjust(top=0.92, wspace=0.25, hspace=0.25)

    coords = None
    last_ad_sub = None

    for n, d in combos:
        ad_sub, data, use_rep, _ = _get_feature_matrix(
            ad,
            dimred_feats=dimred_feats,
            representation=representation,
            allow_obsm=True,
            copy=True,
        )
        _check_finite_matrix(data, "Input data contains non-finite values. Please preprocess or filter before UMAP.")

        ad_sub.uns.pop("neighbors", None)
        ad_sub.obsm.pop("X_umap", None)

        sc.pp.neighbors(ad_sub, n_neighbors=n, use_rep=use_rep)
        sc.tl.umap(ad_sub, min_dist=d)

        coords = ad_sub.obsm["X_umap"].copy()
        last_ad_sub = ad_sub

        if len(combos) == 1:
            for col, feat in enumerate(plot_feat):
                ax = ax_grid[col]
                values, kind = _get_plot_vector(ad, feat, representation=representation)

                if kind == "obs":
                    sns.scatterplot(
                        ax=ax,
                        x=coords[:, 0],
                        y=coords[:, 1],
                        hue=values,
                        s=dot_size,
                        alpha=alpha,
                        palette="pastel",
                        legend=True,
                        edgecolor="none",
                    )
                elif kind == "var":
                    vmin, vmax = _compute_color_limits(values, color_percentiles=color_percentiles)
                    scatter = ax.scatter(
                        coords[:, 0],
                        coords[:, 1],
                        c=values,
                        cmap=palette,
                        s=dot_size,
                        alpha=alpha,
                        edgecolor="none",
                        vmin=vmin,
                        vmax=vmax,
                    )
                    cb = fig.colorbar(scatter, ax=ax, orientation="horizontal", pad=0.02)
                    cb.set_label(feat)
                else:
                    ax.set_title(f"{feat} (not found)", fontsize=14)

                if kind != "missing":
                    ax.set_title(str(feat), fontsize=12)
                ax.set_axis_off()

            fig.suptitle(
                f"UMAP (Neighbors={n}, MinDist={d}, rep={representation if representation is not None else 'X'})",
                fontsize=18,
                y=0.98,
            )
        else:
            row = min_dist.index(d)
            col_index = n_neighbors.index(n)
            ax = ax_grid[row][col_index]
            feat = plot_feat[0]
            values, kind = _get_plot_vector(ad, feat, representation=representation)

            if kind == "obs":
                sns.scatterplot(
                    ax=ax,
                    x=coords[:, 0],
                    y=coords[:, 1],
                    hue=values,
                    s=dot_size,
                    alpha=alpha,
                    palette="pastel",
                    legend=False,
                    edgecolor="none",
                )
                ax.set_title(f"n={n}, min_dist={d}, {feat}", fontsize=10)
            elif kind == "var":
                vmin, vmax = _compute_color_limits(values, color_percentiles=color_percentiles)
                scatter = ax.scatter(
                    coords[:, 0],
                    coords[:, 1],
                    c=values,
                    cmap=palette,
                    s=dot_size,
                    alpha=alpha,
                    edgecolor="none",
                    vmin=vmin,
                    vmax=vmax,
                )
                ax.set_title(f"n={n}, min_dist={d}, {feat}", fontsize=10)
                fig.colorbar(scatter, ax=ax, orientation="horizontal", pad=0.02)
            else:
                ax.set_title(f"{feat} (not found)", fontsize=10)

            ax.set_axis_off()

    if save_plot:
        save_fig(fig, ad.uns["plot_dir"], "UMAP" if len(combos) == 1 else "UMAP_grid", dpi=300)

    # Only one embedding can live in .obsm; when sweeping, that is the last combination.
    if coords is not None:
        ad.obsm["X_umap"] = coords
        if len(combos) > 1:
            n, d = combos[-1]
            print(f"ad.obsm['X_umap'] holds the last combination plotted: n_neighbors={n}, min_dist={d}.")
    if last_ad_sub is not None and "umap" in last_ad_sub.uns:
        ad.uns["umap"] = last_ad_sub.uns["umap"].copy()

    plt.show()
    return ad


def compute_tSNE(
    ad,
    plot_feat,
    dimred_feats,
    perplexity=30.0,
    learning_rate=200.0,
    save_plot=False,
    representation=None,
    early_exaggeration=12.0,
    random_state=0,
    metric="euclidean",
    palette="magma",
    dot_size=5,
    alpha=0.7,
    color_percentiles=(1, 99),
):
    """Run t-SNE, optionally sweeping perplexity and learning rate.

    Passing lists for perplexity and/or learning_rate plots every combination as a grid. Only
    one embedding can be stored, so .obsm["X_tsne"] holds the last combination computed; the
    function prints which one that was.

    Parameters:
    - ad (anndata.AnnData): Input object. Not modified; a copy is returned.
    - plot_feat (str or list of str): Features to colour by. In a sweep only the first is used.
    - dimred_feats (list of str): Features to use. Ignored when `representation` is an obsm key.
    - perplexity (float or list of float): t-SNE perplexity; must be < number of objects.
    - learning_rate (float or list of float): t-SNE learning rate.
    - save_plot (bool): Save the figure to ad.uns["plot_dir"].
    - representation (str or None): Key in ad.layers, or in ad.obsm (e.g. "X_pca").
    - early_exaggeration (float), random_state (int), metric (str): Passed to scanpy's t-SNE.
    - palette, dot_size, alpha, color_percentiles: As in compute_PCA.

    Returns:
    - ad (anndata.AnnData): Copy with X_tsne in .obsm.
    """
    ad = remove_uns(ad, keys_to_remove=["ome_zarr_dict", "ome_zarr_df"])
    _validate_dimred_feats(ad, dimred_feats, allow_none=False)
    color_percentiles = _validate_color_percentiles(color_percentiles)

    ad = ad.copy()

    if isinstance(plot_feat, str):
        plot_feat = [plot_feat]
    if isinstance(perplexity, (int, float)):
        perplexity = [float(perplexity)]
    if isinstance(learning_rate, (int, float)):
        learning_rate = [float(learning_rate)]

    combos = list(product(perplexity, learning_rate))
    nrows = len(perplexity)
    ncols = len(learning_rate)

    if len(combos) == 1:
        fig, ax_grid = plt.subplots(1, len(plot_feat), figsize=(4 * len(plot_feat), 4))
        if len(plot_feat) == 1:
            ax_grid = [ax_grid]
        fig.subplots_adjust(top=0.82, wspace=0.25)
    else:
        fig, ax_grid = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows), squeeze=False)
        fig.subplots_adjust(top=0.92, wspace=0.25, hspace=0.25)

    coords = None

    for ppx, lr in combos:
        ad_sub, data, use_rep, _ = _get_feature_matrix(
            ad,
            dimred_feats=dimred_feats,
            representation=representation,
            allow_obsm=True,
            copy=True,
        )
        _check_finite_matrix(data, "Input data contains non-finite values. Please preprocess or filter before t-SNE.")

        ad_sub.obsm.pop("X_tsne", None)

        if ppx >= ad_sub.n_obs:
            raise ValueError(f"perplexity ({ppx}) must be less than the number of cells ({ad_sub.n_obs}).")

        sc.tl.tsne(
            ad_sub,
            use_rep=use_rep,  # "X" explicitly: with None, scanpy uses X_pca above 50 features
            n_pcs=None,
            perplexity=ppx,
            learning_rate=lr,
            early_exaggeration=early_exaggeration,
            random_state=random_state,
            metric=metric,
            use_fast_tsne=False,
        )

        coords = ad_sub.obsm["X_tsne"].copy()

        if len(combos) == 1:
            for col, feat in enumerate(plot_feat):
                ax = ax_grid[col]
                values, kind = _get_plot_vector(ad, feat, representation=representation)

                if kind == "obs":
                    sns.scatterplot(
                        ax=ax,
                        x=coords[:, 0],
                        y=coords[:, 1],
                        hue=values,
                        s=dot_size,
                        alpha=alpha,
                        palette="pastel",
                        legend=True,
                        edgecolor="none",
                    )
                elif kind == "var":
                    vmin, vmax = _compute_color_limits(values, color_percentiles=color_percentiles)
                    scatter = ax.scatter(
                        coords[:, 0],
                        coords[:, 1],
                        c=values,
                        cmap=palette,
                        s=dot_size,
                        alpha=alpha,
                        edgecolor="none",
                        vmin=vmin,
                        vmax=vmax,
                    )
                    cb = fig.colorbar(scatter, ax=ax, orientation="horizontal", pad=0.02)
                    cb.set_label(feat)
                else:
                    ax.set_title(f"{feat} (not found)", fontsize=14)
                ax.set_axis_off()

            fig.suptitle(f"t-SNE (Perplexity={ppx}, LR={lr})", fontsize=18, y=0.98)
        else:
            row = perplexity.index(ppx)
            col_index = learning_rate.index(lr)
            ax = ax_grid[row][col_index]
            feat = plot_feat[0]
            values, kind = _get_plot_vector(ad, feat, representation=representation)

            if kind == "obs":
                sns.scatterplot(
                    ax=ax,
                    x=coords[:, 0],
                    y=coords[:, 1],
                    hue=values,
                    s=dot_size,
                    alpha=alpha,
                    palette="pastel",
                    legend=False,
                    edgecolor="none",
                )
                ax.set_title(f"perp={ppx}, lr={lr}, {feat}", fontsize=10)
            elif kind == "var":
                vmin, vmax = _compute_color_limits(values, color_percentiles=color_percentiles)
                scatter = ax.scatter(
                    coords[:, 0],
                    coords[:, 1],
                    c=values,
                    cmap=palette,
                    s=dot_size,
                    alpha=alpha,
                    edgecolor="none",
                    vmin=vmin,
                    vmax=vmax,
                )
                ax.set_title(f"perp={ppx}, lr={lr}, {feat}", fontsize=10)
                fig.colorbar(scatter, ax=ax, orientation="horizontal", pad=0.02)
            else:
                ax.set_title(f"{feat} (not found)", fontsize=10)

            ax.set_axis_off()

    if save_plot:
        save_fig(fig, ad.uns["plot_dir"], "tSNE" if len(combos) == 1 else "tSNE_grid", dpi=300)

    # Only one embedding can live in .obsm; when sweeping, that is the last combination.
    if coords is not None:
        ad.obsm["X_tsne"] = coords
        if len(combos) > 1:
            ppx, lr = combos[-1]
            print(f"ad.obsm['X_tsne'] holds the last combination plotted: perplexity={ppx}, learning_rate={lr}.")

    return ad


_EMBEDDING_KEYS = {"pca": "X_pca", "umap": "X_umap", "tsne": "X_tsne", "dc": "X_diffmap", "diffmap": "X_diffmap"}
_EMBEDDING_LABELS = {"X_pca": "PC", "X_umap": "UMAP", "X_tsne": "tSNE", "X_diffmap": "DC"}


def _neighbourhood_correlation(values, neighbours):
    """Correlation of each object's rank with the mean rank of its neighbours (~0: scattered, 1: smooth)."""
    ranks = pd.Series(values).rank().to_numpy()
    ranks = ranks - np.nanmean(ranks)
    neighbour_mean = np.nanmean(ranks[neighbours], axis=1)
    ok = np.isfinite(ranks) & np.isfinite(neighbour_mean)
    if ok.sum() < 3 or np.nanstd(ranks[ok]) == 0:
        return np.nan
    return float(np.corrcoef(ranks[ok], neighbour_mean[ok])[0, 1])


def plot_features_on_embedding(
    ad,
    basis="umap",
    features=None,
    representation=None,
    components=(1, 2),
    color_percentiles=(1, 99),
    sort_by_structure=True,
    n_neighbors=15,
    ncols=5,
    panel_size=2.2,
    palette="magma",
    dot_size=5,
    alpha=0.8,
    random_state=0,
    save_plot=False,
):
    """Plot a computed embedding once per feature, coloured by that feature, as an ncols x N gallery.

    Meant for checking which features shape the embedding, e.g. a single feature that forms an
    island or stripe on its own (artificial structure). Each panel has its own colour scale from
    the color_percentiles of that feature. Points are drawn in random order, so no group of
    organoids systematically covers another.

    Each panel title shows the neighbourhood correlation: the correlation of each organoid's rank
    in the feature with the mean rank of its n_neighbors nearest neighbours in the plotted 2D
    embedding. ~0: the feature is scattered over the embedding; close to 1: it varies smoothly
    across it, i.e. it shapes the layout. Not defined for categorical obs columns.

    Parameters:
    - ad (anndata.AnnData): Object with the embedding in .obsm. Not modified.
    - basis (str): "umap", "pca", "dc"/"diffmap", "tsne" or any 2D+ key in ad.obsm.
    - features (list of str or None): Var names and/or obs columns (e.g. "Well") to colour by.
      None: the features kept by select_dimred_features (ad.uns["feature_selection"]).
    - representation (str or None): Key in ad.layers to take the feature values from, ideally the
      one the embedding was computed on. None: ad.X.
    - components (tuple of 2 int): 1-based components to plot, e.g. (3, 4) for PC3/PC4. For the
      diffusion map the constant first component is skipped, so DC1 is the first informative one
      (as in compute_DC).
    - color_percentiles (tuple or None): Percentile range of each feature mapped to the colour
      map, e.g. (1, 99) or (5, 95); values outside get the end colours. None: min/max.
    - sort_by_structure (bool): Order panels by neighbourhood correlation, highest first.
      False: keep the order of features.
    - n_neighbors (int): Neighbours in the 2D embedding for the neighbourhood correlation.
    - ncols (int): Panels per row.
    - panel_size (float): Width and height of one panel in inches.
    - palette (str): Colour map for continuous features.
    - dot_size (float), alpha (float): Scatter point size and opacity.
    - random_state (int): Seed for the drawing order.
    - save_plot (bool): Save the figure to ad.uns["plot_dir"].

    Returns:
    - scores (pd.Series): Neighbourhood correlation per feature, in the plotted order.
    """
    from sklearn.neighbors import NearestNeighbors

    key = _EMBEDDING_KEYS.get(basis.lower(), basis)
    if key not in ad.obsm:
        raise ValueError(f"Embedding '{key}' not found in ad.obsm. Available: {list(ad.obsm.keys())}")
    if representation is not None and representation not in ad.layers:
        raise ValueError(f"Representation '{representation}' not found in ad.layers.")
    color_percentiles = _validate_color_percentiles(color_percentiles)

    if features is None:
        if "feature_selection" not in ad.uns:
            raise ValueError("features is None and ad.uns['feature_selection'] is missing; pass features.")
        selection = ad.uns["feature_selection"]
        features = list(selection.index[selection["reason"] == "kept"])
    elif isinstance(features, str):
        features = [features]
    missing = [f for f in features if f not in ad.var_names and f not in ad.obs.columns]
    if missing:
        raise ValueError(f"Features not found in ad.var_names or ad.obs: {missing}")

    # The first diffusion component is constant, so DC1 is column 1 (as in compute_DC)
    offset = 1 if key == "X_diffmap" else 0
    cols = [c - 1 + offset for c in components]
    emb = _as_dense_array(ad.obsm[key])
    if len(cols) != 2 or min(cols) < 0 or max(cols) >= emb.shape[1]:
        raise ValueError(f"components={components} out of range for '{key}' with shape {emb.shape}.")
    coords = emb[:, cols]

    neighbours = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(coords).kneighbors(coords)[1][:, 1:]
    values, scores = {}, {}
    for feat in features:
        vec, kind = _get_plot_vector(ad, feat, representation=representation)
        categorical = kind == "obs" and not pd.api.types.is_numeric_dtype(vec)
        values[feat] = pd.Categorical(vec) if categorical else np.asarray(vec, dtype=float)
        scores[feat] = np.nan if categorical else _neighbourhood_correlation(values[feat], neighbours)
    scores = pd.Series(scores, name="neighbourhood_correlation")
    if sort_by_structure:
        scores = scores.sort_values(ascending=False, na_position="last")

    ncols = min(ncols, len(scores))
    nrows = int(np.ceil(len(scores) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols, panel_size * nrows + 0.8),
                             squeeze=False, layout="constrained")
    order = np.random.default_rng(random_state).permutation(ad.n_obs)
    cmap = plt.get_cmap(palette).with_extremes(bad="lightgray")
    label = _EMBEDDING_LABELS.get(key, key)

    for ax, (feat, score) in zip(axes.flat, scores.items()):
        vec = values[feat]
        if isinstance(vec, pd.Categorical):
            n_cat = len(vec.categories)
            colors = sns.color_palette("tab10" if n_cat <= 10 else "tab20" if n_cat <= 20 else "husl", n_cat)
            # Missing values have code -1 and get the appended gray
            point_colors = np.vstack([colors, [0.83, 0.83, 0.83]])[vec.codes[order]]
            ax.scatter(coords[order, 0], coords[order, 1], c=point_colors, s=dot_size, alpha=alpha,
                       edgecolor="none", rasterized=True)
            if n_cat <= 20:
                handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=3) for c in colors]
                # More than 10 entries would cover the points, so they go to the right of the panel
                place = {"loc": "best"} if n_cat <= 10 else {"loc": "upper left", "bbox_to_anchor": (1.0, 1.0)}
                ax.legend(handles, [str(c) for c in vec.categories], frameon=False, fontsize=5,
                          handletextpad=0.1, **place)
            ax.set_title(feat, fontsize=7)
        else:
            vmin, vmax = _compute_color_limits(vec, color_percentiles=color_percentiles)
            ax.scatter(coords[order, 0], coords[order, 1], c=vec[order], cmap=cmap, vmin=vmin, vmax=vmax,
                       s=dot_size, alpha=alpha, edgecolor="none", plotnonfinite=True, rasterized=True)
            ax.set_title(f"{feat}\nr = {score:.2f}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{label}{components[0]}", fontsize=6, labelpad=1)
        ax.set_ylabel(f"{label}{components[1]}", fontsize=6, labelpad=1)
    for ax in axes.flat[len(scores):]:
        ax.set_axis_off()

    if not all(isinstance(v, pd.Categorical) for v in values.values()):
        # fraction and pad are relative to the whole grid; keep both a few tenths of an inch for any number of rows
        grid_height = panel_size * nrows
        cbar = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap), ax=axes, location="bottom",
                            fraction=min(0.15, 0.4 / grid_height), pad=min(0.05, 0.15 / grid_height),
                            shrink=0.3, aspect=40)
        cbar.set_ticks([0, 1], labels=["min", "max"] if color_percentiles is None else
                       [f"≤ p{color_percentiles[0]:g}", f"≥ p{color_percentiles[1]:g}"])
        cbar.set_label("Feature value (each panel scaled separately)", fontsize=6)
    fig.suptitle(f"Features on {key} ({representation or 'X'}); r = neighbourhood correlation, "
                 f"{n_neighbors} neighbours", fontsize=8)

    if save_plot:
        save_fig(fig, ad.uns["plot_dir"], f"Features_on_{key}", dpi=300)
    plt.show()
    return scores


def compute_kmeans(
    ad,
    n_clusters,
    dimred_feats,
    save_plot=False,
    representation=None,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=0,
    visualize_on=None,
    fallback_to_pca=True,
    point_size=6,
):
    """Cluster objects with k-means, optionally for several values of k.

    Parameters:
    - ad (anndata.AnnData): Input object. Not modified; a copy is returned.
    - n_clusters (int or list of int): Number of clusters; a list computes each in turn.
    - dimred_feats (list of str): Features to cluster on. Ignored when `representation` is obsm.
    - save_plot (bool): Save the figure to ad.uns["plot_dir"].
    - representation (str or None): Key in ad.layers, or in ad.obsm (e.g. "X_pca").
    - init, n_init, max_iter, random_state: Passed through to sklearn's KMeans.
    - visualize_on (str or None): obsm key used for the scatter plot; None auto-picks X_umap,
      X_tsne, X_pca or X_diffmap, in that order.
    - fallback_to_pca (bool): If no embedding exists, compute a 2-component PCA for plotting.
    - point_size (float): Scatter point size.

    Returns:
    - ad (anndata.AnnData): Copy with "kmeans_labels_{k}" per k in .obs, plus "kmeans_labels"
      holding the last k computed.
    """
    ad = remove_uns(ad, keys_to_remove=["ome_zarr_dict", "ome_zarr_df"])
    _validate_dimred_feats(ad, dimred_feats, allow_none=False)

    ad = ad.copy()

    if isinstance(n_clusters, int):
        n_clusters = [n_clusters]

    _, M, _, _ = _get_feature_matrix(
        ad,
        dimred_feats=dimred_feats,
        representation=representation,
        allow_obsm=True,
        copy=True,
    )

    M = _as_dense_array(M)
    _check_finite_matrix(M, "KMeans input contains non-finite values.")

    coords, coords_name = _get_2d_coords_for_plotting(
        ad,
        visualize_on=visualize_on,
        fallback_matrix=M,
        fallback_to_pca=fallback_to_pca,
        random_state=random_state,
    )

    multi_k = len(n_clusters) > 1
    if multi_k:
        fig, ax_grid = plt.subplots(len(n_clusters), 1, figsize=(5, 3.5 * len(n_clusters)), squeeze=False)
        fig.subplots_adjust(top=0.95, hspace=0.35)
    else:
        fig, ax_grid = plt.subplots(1, 1, figsize=(4, 4))
        fig.subplots_adjust(top=0.92)

    last_labels = None

    for i, k in enumerate(n_clusters):
        km = KMeans(
            n_clusters=k,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        )
        labels = km.fit_predict(M)
        ad.obs[f"kmeans_labels_{k}"] = pd.Categorical(labels.astype(str))
        last_labels = labels

        ax = ax_grid[i][0] if multi_k else ax_grid
        sns.scatterplot(
            ax=ax,
            x=coords[:, 0],
            y=coords[:, 1],
            hue=labels.astype(str),
            s=point_size,
            palette="tab20",
            legend=not multi_k,
            edgecolor="none",
        )
        ax.set_title(f"k={k} on {coords_name}", fontsize=10)
        ax.set_axis_off()

    if save_plot:
        save_fig(fig, ad.uns["plot_dir"], "KMeans_grid" if multi_k else "KMeans", dpi=300)

    if last_labels is not None:
        ad.obs["kmeans_labels"] = pd.Categorical(last_labels.astype(str))

    return ad


def compute_phenograph(
    ad,
    k,
    dimred_feats,
    save_plot=False,
    representation=None,
    clustering_metric="euclidean",
    prune=False,
    jaccard=True,
    min_cluster_size=10,
    visualize_on=None,
    fallback_to_pca=True,
    random_state=0,
    point_size=6,
    algorithm="leiden",
):
    """Cluster objects with PhenoGraph (community detection on a kNN graph), optionally for several k.

    Parameters:
    - ad (anndata.AnnData): Input object. Not modified; a copy is returned.
    - k (int or list of int): Neighbourhood size(s); must be smaller than the object count.
    - dimred_feats (list of str): Features to cluster on. Ignored when `representation` is obsm.
    - save_plot (bool): Save the figure to ad.uns["plot_dir"].
    - representation (str or None): Key in ad.layers, or in ad.obsm (e.g. "X_pca").
    - clustering_metric (str): Distance metric for the kNN graph.
    - prune, jaccard, min_cluster_size, random_state: Passed through to phenograph.cluster.
    - algorithm (str): "leiden" gives the same clusters and numbering on every run with the same
      random_state. "louvain" cannot be seeded in phenograph, so its clusters and their numbering
      change between runs; names given to cluster numbers then no longer fit.
    - visualize_on, fallback_to_pca, point_size: As in compute_kmeans.

    Returns:
    - ad (anndata.AnnData): Copy with "phenograph_labels_{k}" per k in .obs, plus
      "phenograph_labels" holding the last k computed.
    """
    ad = remove_uns(ad, keys_to_remove=["ome_zarr_dict", "ome_zarr_df"])
    _validate_dimred_feats(ad, dimred_feats, allow_none=False)

    ad = ad.copy()

    if isinstance(k, int):
        k = [k]

    _, M, _, _ = _get_feature_matrix(
        ad,
        dimred_feats=dimred_feats,
        representation=representation,
        allow_obsm=True,
        copy=True,
    )

    M = _as_dense_array(M)
    _check_finite_matrix(M, "PhenoGraph input contains non-finite values.")

    n_cells = M.shape[0]
    for ki in k:
        if ki >= n_cells:
            raise ValueError(f"k ({ki}) must be less than the number of cells ({n_cells}).")

    coords, coords_name = _get_2d_coords_for_plotting(
        ad,
        visualize_on=visualize_on,
        fallback_matrix=M,
        fallback_to_pca=fallback_to_pca,
        random_state=random_state,
    )

    multi_k = len(k) > 1
    if multi_k:
        fig, ax_grid = plt.subplots(len(k), 1, figsize=(5, 3.5 * len(k)), squeeze=False)
        fig.subplots_adjust(top=0.95, hspace=0.35)
    else:
        fig, ax_grid = plt.subplots(1, 1, figsize=(4, 4))
        fig.subplots_adjust(top=0.92)

    last_labels = None

    for i, ki in enumerate(k):
        communities, graph, Q = phenograph.cluster(
            M,
            k=ki,
            directed=False,
            prune=prune,
            jaccard=jaccard,
            primary_metric=clustering_metric,
            min_cluster_size=min_cluster_size,
            clustering_algo=algorithm,
            n_jobs=-1,
            seed=random_state,
        )

        labels = np.asarray(communities, dtype=int)
        ad.obs[f"phenograph_labels_{ki}"] = pd.Categorical(labels.astype(str))
        last_labels = labels

        ax = ax_grid[i][0] if multi_k else ax_grid
        sns.scatterplot(
            ax=ax,
            x=coords[:, 0],
            y=coords[:, 1],
            hue=labels.astype(str),
            hue_order=[str(c) for c in np.unique(labels)],
            s=point_size,
            palette="tab20",
            legend=not multi_k,
            edgecolor="none",
        )
        ax.set_title(f"PhenoGraph k={ki} on {coords_name}", fontsize=10)
        ax.set_axis_off()

    if save_plot:
        save_fig(fig, ad.uns["plot_dir"], "PhenoGraph_grid" if multi_k else "PhenoGraph", dpi=300)

    if last_labels is not None:
        ad.obs["phenograph_labels"] = pd.Categorical(last_labels.astype(str))

    return ad


def _cliffs_delta_vs_rest(X, labels):
    """Cliff's delta of each column between each label and all other rows (NaN rows skipped per column)."""
    ranks = X.rank().to_numpy()
    valid = ~np.isnan(ranks)
    deltas = {}
    for c in pd.unique(labels):
        m = (labels == c)[:, None] & valid
        n1 = m.sum(axis=0)
        n0 = valid.sum(axis=0) - n1
        u = np.where(m, ranks, 0).sum(axis=0) - n1 * (n1 + 1) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            deltas[c] = 2 * u / (n1 * n0) - 1
    return pd.DataFrame(deltas, index=X.columns)


def describe_clusters(
    ad,
    cluster_key="phenograph_labels",
    features=None,
    representation=None,
    condition_cols=("Medium", "Cell_line", "ABs", "Other"),
    plate_col="Barcode",
    well_col="Well",
    n_top=5,
    save_plot=False,
):
    """Describe each cluster, as a basis for naming the phenotype it represents.

    1. Feature profile: Cliff's delta of each feature between the organoids of a cluster and all
       other organoids (-1: all lower, 0: no shift, 1: all higher). The heatmap shows the n_top
       features with the largest |delta| per cluster.
    2. Condition makeup: per condition column, the share of the cluster from each level divided by
       that level's share of all organoids (1: as expected, 4: four times enriched).
    3. Well spread: the fewest wells that together hold half of the cluster. A cluster from a few
       wells points to a well artefact rather than a phenotype.

    Ranks are compared across all organoids, so with several plates pass a plate-normalized
    representation (e.g. "robust_scaled").

    Parameters:
    - ad (anndata.AnnData): Object with cluster labels in ad.obs[cluster_key]. Not modified.
    - cluster_key (str): Column in ad.obs with the cluster labels.
    - features (list of str or None): Var names to profile. None: the features kept by
      select_dimred_features (ad.uns["feature_selection"]), i.e. the ones the clusters are based on.
    - representation (str or None): Key in ad.layers to take the values from. None: ad.X.
    - condition_cols (list of str): Columns in ad.obs whose makeup per cluster is shown.
    - plate_col, well_col (str): Columns in ad.obs with the plate ID and the well name.
    - n_top (int): Features per cluster shown in the heatmap.
    - save_plot (bool): Save the figures to ad.uns["plot_dir"].

    Returns:
    - summary (pd.DataFrame): Per cluster: size, top up and down features, enriched condition
      levels and the well spread.
    - deltas (pd.DataFrame): Cliff's delta, features x clusters.
    """
    if cluster_key not in ad.obs.columns:
        raise ValueError(f"'{cluster_key}' not found in ad.obs.")
    if features is None:
        if "feature_selection" in ad.uns:
            selection = ad.uns["feature_selection"]
            features = list(selection.index[selection["reason"] == "kept"])
        else:
            features = list(ad.var_names)
    _validate_dimred_feats(ad, features)
    if representation is not None and representation not in ad.layers:
        raise ValueError(f"Representation '{representation}' not found in ad.layers.")

    labels = ad.obs[cluster_key].astype(str).to_numpy()
    clusters = pd.unique(labels)
    # PhenoGraph labels organoids outside any cluster as -1
    clusters = sorted(clusters, key=int) if all(c.lstrip("-").isdigit() for c in clusters) else sorted(clusters)
    X = ad[:, features].to_df(layer=representation).astype(np.float64)
    deltas = _cliffs_delta_vs_rest(X, labels)[clusters]
    sizes = pd.Series(labels).value_counts().reindex(clusters)

    well = ad.obs[plate_col].astype(str) + "_" + ad.obs[well_col].astype(str)
    per_well = pd.crosstab(labels, well.to_numpy()).reindex(clusters)
    wells_for_half = per_well.apply(lambda r: int((r.sort_values(ascending=False).cumsum() < r.sum() / 2).sum() + 1), axis=1)
    wells_any = (per_well > 0).sum(axis=1)

    conditions = [c for c in condition_cols if c in ad.obs.columns and ad.obs[c].nunique() > 1]
    enrichment = {}
    for col in conditions:
        observed = pd.crosstab(labels, ad.obs[col].astype(str).to_numpy(), normalize="index").reindex(clusters)
        enrichment[col] = observed / ad.obs[col].astype(str).value_counts(normalize=True)

    rows = []
    for c in clusters:
        d = deltas[c].dropna().sort_values()
        enriched = [f"{lvl} x{v:.1f}" for col in conditions for lvl, v in enrichment[col].loc[c].items() if v >= 2]
        rows.append({"cluster": c, "n": int(sizes[c]), "share": round(sizes[c] / len(labels), 3),
                     "up": ", ".join(f"{f} {v:+.2f}" for f, v in d[::-1].head(3).items() if v > 0),
                     "down": ", ".join(f"{f} {v:+.2f}" for f, v in d.head(3).items() if v < 0),
                     "enriched (>=2x)": ", ".join(enriched),
                     "wells for half": f"{wells_for_half[c]} of {wells_any[c]}"})
    summary = pd.DataFrame(rows).set_index("cluster")

    shown = list(dict.fromkeys(f for c in clusters for f in deltas[c].abs().dropna().nlargest(n_top).index))
    col_labels = [f"{c}\nn={sizes[c]}" for c in clusters]
    fig, ax = plt.subplots(figsize=(1.2 + 0.55 * len(clusters), 1 + 0.16 * len(shown)), layout="constrained")
    sns.heatmap(deltas.loc[shown], ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=True, fmt=".1f",
                annot_kws={"size": 5}, xticklabels=col_labels, cbar_kws={"label": "Cliff's delta vs. other clusters",
                                                                          "shrink": 0.5})
    ax.set_xlabel(cluster_key)
    ax.set_title(f"Cluster profiles: top {n_top} features per cluster")
    if save_plot:
        save_fig(fig, ad.uns["plot_dir"], f"Cluster_profiles_{cluster_key}", dpi=300)
    plt.show()

    if conditions:
        heights = [len(enrichment[col].columns) for col in conditions]
        fig, axes = plt.subplots(len(conditions), 1, figsize=(1.2 + 0.55 * len(clusters), 0.6 + 0.18 * sum(heights) + 0.3 * len(conditions)),
                                 gridspec_kw={"height_ratios": heights}, squeeze=False, layout="constrained")
        for ax, col in zip(axes[:, 0], conditions):
            ratio = enrichment[col].T
            sns.heatmap(np.log2(ratio.clip(lower=1 / 8)), ax=ax, cmap="PuOr_r", vmin=-3, vmax=3, center=0,
                        annot=ratio.round(1), fmt="g", annot_kws={"size": 5},
                        xticklabels=col_labels if col == conditions[-1] else False,
                        cbar_kws={"label": "log2 enrichment", "shrink": 0.8})
            ax.set_ylabel(col)
            ax.set_xlabel(cluster_key if col == conditions[-1] else "")
        axes[0, 0].set_title("Condition makeup: share in cluster / share of all organoids")
        if save_plot:
            save_fig(fig, ad.uns["plot_dir"], f"Cluster_conditions_{cluster_key}", dpi=300)
        plt.show()

    return summary, deltas


def phenotype_shares(ad, control, phenotype_key="phenotype", condition_cols=("Medium", "Cell_line", "ABs", "Other"),
                     plate_col="Barcode", well_col="Well", min_organoids=10, plot=True, save_table=False, save_plot=False):
    """Test whether a condition changes the share of each phenotype, with wells as replicates.

    The share of a phenotype is its part of the organoids of a well that are in ad. Shares are compared
    after the arcsine square root transformation, which makes their spread similar for rare and common
    phenotypes, with the same test as feature_effects in Fcts_QC: against the matched control wells on
    the same plate, with the spread between wells pooled over all conditions (made for few replicates,
    assumes a similar spread in all of them). The FDR covers all phenotypes and conditions.

    The shares of a well add up to 100%, so if one phenotype becomes more frequent, others become less
    frequent even if their number of organoids stays the same.

    Parameters:
    - ad (anndata.AnnData): Object with the phenotypes in ad.obs[phenotype_key].
    - control (dict): Negative control, e.g. {"Medium": "Ctrl"}, as in 3_QualityControl. Conditions are only
      compared with control wells that have the same value in all other condition_cols.
    - phenotype_key (str): Column in ad.obs with the phenotypes or cluster labels.
    - condition_cols (list of str): Columns in ad.obs that together define a condition.
    - plate_col, well_col (str): Columns in ad.obs with the plate ID and the well name.
    - min_organoids (int): Wells with fewer organoids are left out, since their shares are too uncertain.
    - plot (bool): Plot the shares of all wells.
    - save_table (bool): Save the table as "4_PhenotypeShares.csv" in ad.uns["table_dir"].
    - save_plot (bool): Save the figure to ad.uns["plot_dir"].

    Returns:
    - table (pd.DataFrame): Also in ad.uns["phenotype_shares"]. One row per condition and phenotype: mean share in
      the control and condition wells, difference (all in %), p, fdr, changed (FDR < 5%) and the number of
      wells and plates. The shares per well are in ad.uns["phenotype_shares_by_well"].
    """
    from Functions.Fcts_Base import save_df
    from Functions.Fcts_QC import _effect_tests, _matched_means, _print_untested, _well_conditions

    if phenotype_key not in ad.obs.columns:
        raise ValueError(f"'{phenotype_key}' not found in ad.obs.")
    by_well = [ad.obs[plate_col].astype(str).to_numpy(), ad.obs[well_col].astype(str).to_numpy()]
    info = _well_conditions(ad, control, condition_cols, by_well)
    counts = pd.crosstab(by_well, ad.obs[phenotype_key].astype(str).to_numpy()).reindex(info.index)
    n = counts.sum(axis=1)
    too_few = n < min_organoids
    if too_few.any():
        print(f"{too_few.sum()} wells with fewer than {min_organoids} organoids left out: "
              + ", ".join(f"{p} {w}" for p, w in counts.index[too_few]) + ".")
    counts, info, n = counts[~too_few], info[~too_few], n[~too_few]
    shares = counts.div(n, axis=0)

    table = _effect_tests(np.arcsin(np.sqrt(shares)), info, counting=1 / (4 * n))
    if table.empty:
        print("Phenotype shares: nothing to test. Needs 2 wells per condition and 2 matched control wells on its plates.")
        return table
    table = table.rename(columns={"outcome": "phenotype"}).sort_values(["condition", "phenotype"], ignore_index=True)
    table[["share_control", "share_condition"]] = 100 * _matched_means(shares, info, table["condition"], table["phenotype"])
    table["difference"] = table["share_condition"] - table["share_control"]
    table = table[["condition", "phenotype", "share_control", "share_condition", "difference", "p", "fdr", "changed",
                   "n_wells", "n_control_wells", "n_plates", "plate_based"]]
    long = shares.rename_axis(columns="phenotype").stack().rename("share").reset_index()
    long.columns = ["plate", "well", "phenotype", "share"]
    long["share"] *= 100
    long = long.merge(info[["condition", "control", "match"]].reset_index(), on=["plate", "well"])
    ad.uns["phenotype_shares"], ad.uns["phenotype_shares_by_well"] = table, long

    changed = table[table["changed"]]
    print(f"Phenotype shares (FDR < 5%): {len(changed)} of {len(table)} comparisons changed"
          + (": " + "; ".join(f"{r.condition}: {r.phenotype} {r.share_control:.0f}% -> {r.share_condition:.0f}%"
                              for r in changed.itertuples()) if len(changed) else "")
          + ". See ad.uns['phenotype_shares'].")
    _print_untested(info, table)
    if save_table:
        save_df(ad.uns["table_dir"], "4_PhenotypeShares", table)
    if plot:
        _plot_phenotype_shares(table, long, ad.uns["plot_dir"] if save_plot else None)
    return table


def _plot_phenotype_shares(table, long, plot_dir):
    """One panel per phenotype: share per well (dots) and mean (line) per condition, controls first in their group."""
    from Functions.Fcts_QC import _BLUE, _GRAY, _GRID, _INK_SECONDARY

    order = long[["match", "control", "condition"]].drop_duplicates().sort_values(
        ["match", "control", "condition"], ascending=[True, False, True])
    conditions = list(order["condition"])
    phenotypes = sorted(long["phenotype"].unique())
    changed = set(map(tuple, table.loc[table["changed"], ["condition", "phenotype"]].to_numpy()))
    ncols = min(4, len(phenotypes))
    nrows = -(-len(phenotypes) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.5 + ncols * 2, 0.9 + nrows * (0.6 + 0.16 * len(conditions))),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, phenotype in zip(axes.flat, phenotypes):
        of_phenotype = long[long["phenotype"] == phenotype]
        for y, (cond, is_control) in enumerate(zip(conditions, order["control"])):
            values = of_phenotype.loc[of_phenotype["condition"] == cond, "share"].to_numpy()
            color = _INK_SECONDARY if is_control else _BLUE if (cond, phenotype) in changed else _GRAY
            ax.scatter(values, np.full(len(values), y), s=12, color=color, alpha=0.7, linewidths=0, zorder=3)
            ax.vlines(values.mean(), y - 0.35, y + 0.35, color=color, linewidth=1.5, zorder=2)
        ax.set_title(phenotype)
        ax.set_xlim(left=0)
        ax.grid(axis="x", color=_GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    for ax in axes.flat[len(phenotypes):]:
        ax.set_axis_off()
    axes[0, 0].set_yticks(range(len(conditions)), conditions)
    axes[0, 0].set_ylim(len(conditions) - 0.5, -0.5)
    fig.supxlabel("Share of the organoids of a well (%)", fontsize="medium")
    handles = [plt.Line2D([], [], linestyle="", marker="o", markersize=4, color=c, label=l) for c, l in
               [(_INK_SECONDARY, "control"), (_BLUE, "changed (FDR < 5%)"), (_GRAY, "not changed")]]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    if plot_dir is not None:
        save_fig(fig, plot_dir, "Phenotype_shares", dpi=300)
    plt.show()


def subsample_anndata_geosketch(ad, fraction=0.1, use_rep="X_pca", random_state=0):
    """Geometric-sketch subsampling. Requires the optional `geosketch` package."""
    try:
        import geosketch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "subsample_anndata_geosketch needs the optional 'geosketch' package, which is not "
            "part of this project's dependencies. Install it into the project environment with "
            "`uv add geosketch` (or `pip install geosketch`), or use random_subset_anndata_frac "
            "instead."
        ) from exc

    X = ad.obsm[use_rep]
    n_sketch = int(ad.n_obs * fraction)
    sketch_index = geosketch.gs(X, n_sketch, replace=False, seed=random_state)
    ad_subsampled = ad[sketch_index].copy()

    return ad_subsampled


def random_subset_anndata(adata, n, random_state):
    """Take a random subset of a fixed number of objects, keeping their original order.

    Parameters:
    - adata (anndata.AnnData): Input object.
    - n (int): Number of objects to keep; must be between 0 and adata.n_obs.
    - random_state (int): Random seed.

    Returns:
    - adata_sub (anndata.AnnData): Copy containing the sampled objects.
    """
    if n < 0 or n > adata.n_obs:
        raise ValueError(f"n must be between 0 and {adata.n_obs}, got {n}")

    rng = np.random.default_rng(random_state)
    idx = rng.choice(adata.n_obs, size=n, replace=False)
    idx.sort()

    adata_sub = adata[idx, :].copy()
    return adata_sub


def random_subset_anndata_frac(adata, fraction, random_state):
    """Take a random subset of a fraction of objects, keeping their original order.

    Parameters:
    - adata (anndata.AnnData): Input object.
    - fraction (float): Fraction to keep, in (0, 1]. At least one object is always kept.
    - random_state (int): Random seed.

    Returns:
    - adata_sub (anndata.AnnData): Copy containing the sampled objects.
    """
    if fraction <= 0 or fraction > 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    if adata.n_obs == 0:
        raise ValueError("Cannot sample from an AnnData with zero observations")

    n = max(1, int(round(fraction * adata.n_obs)))
    rng = np.random.default_rng(random_state)
    idx = rng.choice(adata.n_obs, size=n, replace=False)
    idx.sort()

    adata_sub = adata[idx, :].copy()
    return adata_sub


def knn_label_transfer(
    adata_ref: anndata.AnnData,
    adata_target: anndata.AnnData,
    label_key: str,
    n_neighbors: int = 15,
    layer: Optional[str] = None,
    obsm_key: Optional[str] = None,
    features: Optional[Union[list[str], np.ndarray, pd.Index]] = None,
    target_obs_key: Optional[str] = None,
    copy: bool = False,
) -> Optional[anndata.AnnData]:
    """Transfer a label from a reference AnnData onto a target AnnData with a kNN classifier.

    Parameters:
    - adata_ref (anndata.AnnData): Labelled reference objects.
    - adata_target (anndata.AnnData): Objects to predict labels for.
    - label_key (str): obs column in the reference holding the labels.
    - n_neighbors (int): Number of neighbours used for the vote.
    - layer (str or None): Layer to use as the feature matrix; mutually exclusive with obsm_key.
    - obsm_key (str or None): obsm key to use instead (e.g. "X_pca").
    - features (list of str or None): Restrict to these var names. Use it whenever the two objects
      may not share the same variable order, since otherwise columns are matched by position.
    - target_obs_key (str or None): obs column to write into; defaults to `label_key`.
    - copy (bool): Return a labelled copy instead of writing into adata_target in place.

    Returns:
    - anndata.AnnData if copy=True, otherwise None (adata_target is modified in place).
    """
    if (layer is not None) and (obsm_key is not None):
        raise ValueError("Provide at most one of 'layer' or 'obsm_key', not both.")

    if label_key not in adata_ref.obs.columns:
        raise ValueError(f"Label column '{label_key}' not found in adata_ref.obs.")

    target_obs_key = target_obs_key or label_key
    y_train = adata_ref.obs[label_key].to_numpy()

    def _get_matrix(a: anndata.AnnData) -> np.ndarray:
        if obsm_key is not None:
            if obsm_key not in a.obsm:
                raise ValueError(f"obsm_key '{obsm_key}' not found in a.obsm.")
            M = a.obsm[obsm_key]
            M = M.A if hasattr(M, "A") else (M.toarray() if hasattr(M, "toarray") else np.asarray(M))
            return M

        if layer is not None:
            if layer not in a.layers:
                raise ValueError(f"layer '{layer}' not found in a.layers.")
            M = a.layers[layer]
        else:
            M = a.X

        if features is not None:
            feats = pd.Index(features)
            missing = feats.difference(a.var_names)
            if len(missing) > 0:
                raise ValueError(f"Some requested features are missing: {list(missing)}")
            idx = a.var_names.get_indexer(feats)
            M = M[:, idx]

        M = M.A if hasattr(M, "A") else (M.toarray() if hasattr(M, "toarray") else np.asarray(M))
        return M

    X_train = _get_matrix(adata_ref)
    X_full = _get_matrix(adata_target)

    if X_train.ndim != 2 or X_full.ndim != 2:
        raise ValueError("Feature matrices must be 2D.")
    if X_train.shape[1] != X_full.shape[1]:
        raise ValueError(f"Feature dimension mismatch: ref={X_train.shape[1]}, target={X_full.shape[1]}.")

    if not np.isfinite(X_train).all():
        raise ValueError("Training matrix contains non-finite values (NaN/Inf). Clean or filter before training.")
    if not np.isfinite(X_full).all():
        raise ValueError("Target matrix contains non-finite values (NaN/Inf). Clean or filter before prediction.")

    knn = KNeighborsClassifier(n_neighbors=n_neighbors).fit(X_train, y_train)
    y_pred = knn.predict(X_full)

    if copy:
        ad_out = adata_target.copy()
        ad_out.obs[target_obs_key] = pd.Categorical(y_pred) if isinstance(adata_ref.obs[label_key].dtype, pd.CategoricalDtype) else y_pred
        return ad_out
    else:
        adata_target.obs[target_obs_key] = pd.Categorical(y_pred) if isinstance(adata_ref.obs[label_key].dtype, pd.CategoricalDtype) else y_pred
        return None