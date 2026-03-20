"""
plotting.py — Visualization functions for vascular analysis.

All plot functions take:
    - normalized_df: the processed data
    - significance_df: precomputed significance (from data_processing.compute_significance_df)
    - param_config: ParameterConfig instance (for normalization labels, color scales, etc.)

Plot types:
    1. plot_heatmap()          — Raster of effect size for all regions
    2. plot_lineplot_regions() — Per-region line plots (small multiples)
    3. plot_lineplot_grouped() — Single line plot for a group of regions
"""

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, to_rgba
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import seaborn as sns

from pregnancy_brain_vasculature.atlas_utils import (
    DICT_ID_TO_NAME, DICT_ID_TO_ACRONYM, DICT_ID_TO_COLOR, DICT_ID_TO_ORDER,
    get_region_color, build_color_groups,
)
from pregnancy_brain_vasculature.config import TIMEPOINT_ORDER
from pregnancy_brain_vasculature.data_processing import compute_grouped_significance

# Ensure text in PDFs is editable (not rasterized) for further use
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42


# ===========================================================================
# Shared helpers
# ===========================================================================

def _get_timepoints_in_data(df, timepoint_order=None):
    """Return ordered list of timepoints present in the data."""
    if timepoint_order is None:
        timepoint_order = TIMEPOINT_ORDER
    return [tp for tp in timepoint_order if tp in df['timepoint'].unique()]


def _coverage_to_size(coverage_pct, size_min, size_max, coverage_min=0, coverage_max=50):
    """Map coverage percentage to dot size."""
    if np.isnan(coverage_pct):
        return size_min
    clamped = np.clip(coverage_pct, coverage_min, coverage_max)
    return size_min + (size_max - size_min) * (clamped - coverage_min) / (coverage_max - coverage_min)


def _add_significance_stars(ax, x, star_text, y_pos, color='black', fontsize=12):
    """Add significance star annotations to an axis."""
    if star_text:
        ax.text(x, y_pos, star_text, ha='center', va='bottom',
                fontsize=fontsize, fontweight='bold', color=color)


def _sig_level_to_stars(level):
    """Convert significance level (0,1,2) to star string."""
    if level == 2:
        return '**'
    elif level == 1:
        return '*'
    return None


def _setup_coverage_colormap(coverage_min=0, coverage_max=50):
    """Return (cmap, norm) for coverage-colored dots."""
    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=coverage_min, vmax=coverage_max)
    return cmap, norm


def _add_coverage_colorbar(fig, ax_or_gs, cmap, norm, label='Overlap (%)'):
    """Add a coverage colorbar to a figure."""
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    if isinstance(ax_or_gs, plt.Axes):
        cbar = fig.colorbar(sm, ax=ax_or_gs, pad=0.02)
    else:
        cbar_ax = fig.add_subplot(ax_or_gs)
        cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(label, fontsize=10)
    return cbar


# ===========================================================================
# 1. Heatmap
# ===========================================================================

def plot_heatmap(normalized_df, significance_df, param_config,
                 pval_corrected, pval_uncorrected=0.05,
                 figsize=(8, 40)):
    """
    Raster plot showing effect size for all regions and timepoints.

    - Colored cells: p < pval_uncorrected
    - '**' annotation: p < pval_corrected (survives correction)
    - White/masked cells: not significant

    Parameters
    ----------
    normalized_df : DataFrame
        Data with 'parameter_normalized' column.
    significance_df : DataFrame
        Precomputed significance from compute_significance_df().
    param_config : ParameterConfig
    pval_corrected, pval_uncorrected : float
    figsize : tuple

    Returns
    -------
    matplotlib.Figure
    """
    timepoints_plot = _get_timepoints_in_data(normalized_df)

    # Mean effect size per region × timepoint (pregnant only)
    df_pregnant = normalized_df[normalized_df['condition'] == 'pregnant']
    mean_df = (
        df_pregnant
        .groupby(['region_id', 'timepoint'])['parameter_normalized']
        .mean()
        .reset_index()
    )
    mean_pivot = mean_df.pivot(
        index='region_id', columns='timepoint', values='parameter_normalized'
    )

    # Keep only regions present in the significance analysis
    sig_regions = significance_df['region_id'].unique()
    common_regions = np.intersect1d(mean_pivot.index.values, sig_regions)
    mean_pivot = mean_pivot.loc[common_regions]

    # Reorder columns to match timepoint order
    available_cols = [tp for tp in timepoints_plot if tp in mean_pivot.columns]
    mean_pivot = mean_pivot[available_cols]

    # Sort by anatomical graph order
    region_order_values = [DICT_ID_TO_ORDER.get(rid, float('inf')) for rid in mean_pivot.index]
    sorted_indices = np.argsort(region_order_values)
    mean_pivot = mean_pivot.iloc[sorted_indices]

    # Build significance masks by merging with significance_df
    sig_mask_uncorrected = pd.DataFrame(False, index=mean_pivot.index, columns=mean_pivot.columns)
    sig_mask_corrected = pd.DataFrame(False, index=mean_pivot.index, columns=mean_pivot.columns)

    for _, row in significance_df.iterrows():
        rid, tp = row['region_id'], row['timepoint']
        if rid in sig_mask_uncorrected.index and tp in sig_mask_uncorrected.columns:
            if row['sig_level'] >= 1:
                sig_mask_uncorrected.loc[rid, tp] = True
            if row['sig_level'] >= 2:
                sig_mask_corrected.loc[rid, tp] = True

    nonsig_mask = ~sig_mask_uncorrected

    # Region labels and colors
    region_names = [DICT_ID_TO_NAME.get(rid, str(rid)) for rid in mean_pivot.index]
    region_colors = [get_region_color(rid) for rid in mean_pivot.index]

    # --- Plot ---
    fig, (ax_colors, ax) = plt.subplots(
        ncols=2, figsize=figsize,
        gridspec_kw={'width_ratios': [0.5, 15], 'wspace': 0.02}
    )

    norm = TwoSlopeNorm(
        vmin=param_config.heatmap_vmin,
        vcenter=param_config.heatmap_vcenter,
        vmax=param_config.heatmap_vmax,
    )

    sns.heatmap(
        mean_pivot,
        cmap='PiYG',
        norm=norm,
        yticklabels=region_names,
        ax=ax,
        mask=nonsig_mask,
        cbar_kws={'label': f'Effect size ({param_config.normalization_method})'},
    )

    # Add '**' for corrected-significant cells
    for i, region_id in enumerate(mean_pivot.index):
        for j, tp in enumerate(mean_pivot.columns):
            if sig_mask_corrected.loc[region_id, tp]:
                ax.text(j + 0.5, i + 0.5, '**',
                        ha='center', va='center',
                        fontsize=8, fontweight='bold', color='black')

    # Color y-axis tick labels
    for tick_label, color in zip(ax.get_yticklabels(), region_colors):
        tick_label.set_color(color)

    # Color strip on the left
    region_colors_rgba = np.array([to_rgba(get_region_color(rid)) for rid in mean_pivot.index])
    ax_colors.imshow(region_colors_rgba.reshape(-1, 1, 4), aspect='auto', interpolation='nearest')
    ax_colors.set_xticks([])
    ax_colors.set_yticks([])

    ax.set_xlabel('Timepoint', fontsize=12)
    ax.set_ylabel('Brain Region', fontsize=12)
    ax.set_title(
        f'Effect Size\n'
        f'Colored: p < {pval_uncorrected} (uncorrected), '
        f'**: p < {pval_corrected:.4f} (corrected)',
        fontsize=14,
    )

    plt.tight_layout()
    return fig


# ===========================================================================
# 2. Grouped heatmap (color groups, cortical layer split)
# ===========================================================================

def plot_heatmap_grouped(normalized_df, perm_data, param_config, hypo_config,
                         filtered_region_ids, pval_corrected,
                         pval_uncorrected=0.05, show_all=True, figsize=None):
    """
    Heatmap of effect size with regions grouped by atlas color.

    Cortical groups are split into superficial (L1, L2/3) and deep (L4, L5, L6a).
    Stars indicate significance: * (p < uncorrected), ** (p < corrected).

    Parameters
    ----------
    normalized_df : DataFrame
        Data with 'parameter_normalized' column.
    perm_data : dict
        Loaded permutation DataFrames (from load_permutation_data).
    param_config : ParameterConfig
    hypo_config : HypothalamusConfig
    filtered_region_ids : list of int
        Region IDs that passed filtering.
    pval_corrected, pval_uncorrected : float
    show_all : bool, default True
        If True, show all cells with stars for significance.
        If False, mask non-significant cells (white) and only show
        cells with p < pval_uncorrected (like the original heatmap).
    figsize : tuple, optional
        Auto-computed if None.

    Returns
    -------
    matplotlib.Figure
    """
    # Build color-based region groups
    groups, ordered_names, group_colors_dict = build_color_groups(filtered_region_ids)
    n_groups = len(ordered_names)

    timepoints_plot = _get_timepoints_in_data(normalized_df)
    df_pregnant = normalized_df[normalized_df['condition'] == 'pregnant']

    # Compute effect size and significance for each group
    heatmap_data = pd.DataFrame(np.nan, index=ordered_names, columns=timepoints_plot)
    sig_data = pd.DataFrame(0, index=ordered_names, columns=timepoints_plot, dtype=int)

    for gname in ordered_names:
        region_group = groups[gname]

        # Effect size: pool all pregnant samples across regions in the group
        group_samples = df_pregnant[df_pregnant['region_id'].isin(region_group)]
        group_means = group_samples.groupby('timepoint')['parameter_normalized'].mean()
        for tp in timepoints_plot:
            if tp in group_means.index:
                heatmap_data.loc[gname, tp] = group_means[tp]

        # Grouped significance via permutation test
        grouped_sig = compute_grouped_significance(
            perm_data, region_group, hypo_config,
            pval_corrected=pval_corrected,
            pval_uncorrected=pval_uncorrected,
            timepoints=list(timepoints_plot),
        )
        for _, row in grouped_sig.iterrows():
            tp = row['timepoint']
            if tp in sig_data.columns:
                sig_data.loc[gname, tp] = int(row['sig_level'])

    # Auto figure size based on number of groups
    if figsize is None:
        figsize = (8, max(6, n_groups * 0.45))

    # --- Plot ---
    fig, (ax_colors, ax) = plt.subplots(
        ncols=2, figsize=figsize,
        gridspec_kw={'width_ratios': [0.5, 15], 'wspace': 0.02}
    )

    norm = TwoSlopeNorm(
        vmin=param_config.heatmap_vmin,
        vcenter=param_config.heatmap_vcenter,
        vmax=param_config.heatmap_vmax,
    )

    # Mask non-significant cells when show_all=False
    mask = None if show_all else (sig_data < 1)

    sns.heatmap(
        heatmap_data.astype(float),
        cmap='PiYG',
        norm=norm,
        mask=mask,
        yticklabels=ordered_names,
        ax=ax,
        cbar_kws={'label': f'Effect size ({param_config.normalization_method})'},
        linewidths=0.5,
        linecolor='white',
    )

    # Significance stars
    for i, gname in enumerate(ordered_names):
        for j, tp in enumerate(timepoints_plot):
            level = sig_data.loc[gname, tp]
            star = _sig_level_to_stars(level)
            if star:
                ax.text(j + 0.5, i + 0.5, star,
                        ha='center', va='center',
                        fontsize=10, fontweight='bold', color='black')

    # Color strip (atlas color per group)
    strip_colors = [group_colors_dict.get(gname, '#808080') for gname in ordered_names]
    strip_rgba = np.array([to_rgba(c) for c in strip_colors])
    ax_colors.imshow(
        strip_rgba.reshape(-1, 1, 4),
        aspect='auto', interpolation='nearest',
    )
    ax_colors.set_xticks([])
    ax_colors.set_yticks([])

    # Color y-tick labels to match group atlas color
    for tick_label, color in zip(ax.get_yticklabels(), strip_colors):
        tick_label.set_color(color)

    ax.set_xlabel('Timepoint', fontsize=12)
    ax.set_ylabel('Region Group', fontsize=12)

    if show_all:
        subtitle = (f'*: p < {pval_uncorrected}, '
                    f'**: p < {pval_corrected:.4f} (corrected)')
    else:
        subtitle = (f'Colored: p < {pval_uncorrected} (uncorrected), '
                    f'**: p < {pval_corrected:.4f} (corrected)')

    ax.set_title(
        f'Grouped Effect Size ({param_config.name})\n{subtitle}',
        fontsize=14,
    )

    plt.tight_layout()
    return fig


# ===========================================================================
# 3. Per-region line plots (small multiples)
# ===========================================================================

def plot_lineplot_regions(normalized_df, significance_df, param_config,
                          region_list, ncols=3, share_y=False, custom_range=None):
    """
    Line plot of effect size for a list of regions (one subplot per region).

    Dots are colored and sized by overlap coverage.
    Stars are colored by direction: green for increase, deeppink for decrease.

    Parameters
    ----------
    normalized_df : DataFrame
    significance_df : DataFrame
    param_config : ParameterConfig
    region_list : list of int
    ncols : int
    share_y : bool
    custom_range : tuple of (ymin, ymax), optional

    Returns
    -------
    matplotlib.Figure
    """
    timepoints_plot = _get_timepoints_in_data(normalized_df)

    # Stats for pregnant animals in selected regions
    df_pregnant = normalized_df[
        (normalized_df['condition'] == 'pregnant')
        & (normalized_df['region_id'].isin(region_list))
    ]
    stats_df = (
        df_pregnant
        .groupby(['region_id', 'timepoint'])['parameter_normalized']
        .agg(['mean', 'std'])
        .reset_index()
    )

    # Index significance_df for fast lookup
    sig_indexed = significance_df.set_index(['region_id', 'timepoint'])

    # Global y-limits if sharing
    if share_y:
        global_y_min = (stats_df['mean'] - stats_df['std'].fillna(0)).min()
        global_y_max = (stats_df['mean'] + stats_df['std'].fillna(0)).max()
        y_range = global_y_max - global_y_min
        global_y_min -= y_range * 0.125
        global_y_max += y_range * 0.25

    # Subplot grid
    n_regions = len(region_list)
    nrows = int(np.ceil(n_regions / ncols))
    fig = plt.figure(figsize=(ncols * 3, nrows * 2.5))
    gs = GridSpec(nrows, ncols + 1, figure=fig,
                  width_ratios=[1] * ncols + [0.05], wspace=0.3)
    axes = [fig.add_subplot(gs[r, c]) for r in range(nrows) for c in range(ncols)]

    cmap, cmap_norm = _setup_coverage_colormap()
    size_min, size_max = 20, 150

    for idx, region_id in enumerate(region_list):
        ax = axes[idx]
        region_data = stats_df[stats_df['region_id'] == region_id]
        hex_color = get_region_color(region_id)

        x_positions, y_means, y_stds = [], [], []
        colors, sizes = [], []
        sig_inc_levels, sig_dec_levels = [], []

        for tp in timepoints_plot:
            tp_data = region_data[region_data['timepoint'] == tp]
            if len(tp_data) == 0:
                continue

            x_positions.append(timepoints_plot.index(tp))
            y_means.append(tp_data['mean'].values[0])
            y_stds.append(tp_data['std'].values[0] if not np.isnan(tp_data['std'].values[0]) else 0)

            # Lookup significance
            sig_key = (region_id, tp)
            if sig_key in sig_indexed.index:
                sig_row = sig_indexed.loc[sig_key]
                coverage_pct = sig_row['max_coverage_pct']
                sig_inc_levels.append(int(sig_row['sig_level_inc']))
                sig_dec_levels.append(int(sig_row['sig_level_dec']))
            else:
                coverage_pct = np.nan
                sig_inc_levels.append(0)
                sig_dec_levels.append(0)

            colors.append(cmap(cmap_norm(coverage_pct)) if not np.isnan(coverage_pct) else 'gray')
            sizes.append(_coverage_to_size(coverage_pct, size_min, size_max))

        if len(x_positions) == 0:
            ax.set_visible(False)
            continue

        x_pos = np.array(x_positions)
        y_m = np.array(y_means)
        y_s = np.array(y_stds)

        # Line + shaded std
        ax.plot(x_pos, y_m, color=hex_color, alpha=0.7, linewidth=1.5)
        ax.axhline(y=param_config.reference_value, color='grey', linestyle='--')
        # ax.fill_between(x_pos, y_m - y_s, y_m + y_s, color=hex_color, alpha=0.2) # for std shape
        ax.errorbar(x_pos, y_m, yerr=y_s, color=hex_color, alpha=0.5,
                    fmt='none', capsize=3, capthick=1, elinewidth=1) # for std bars

        # Coverage-colored dots
        for x, y, c, s in zip(x_pos, y_m, colors, sizes):
            ax.scatter(x, y, c=[c], s=s, zorder=10, edgecolors='black', linewidths=0.5)

        # Y-limits
        if share_y:
            ax.set_ylim(global_y_min, global_y_max)
        elif custom_range:
            ax.set_ylim(custom_range)

        # Significance stars (green=increase, deeppink=decrease)
        y_lim_range = ax.get_ylim()[1] - ax.get_ylim()[0]
        star_y = ax.get_ylim()[1] - 0.08 * y_lim_range

        for x, lvl_inc, lvl_dec in zip(x_pos, sig_inc_levels, sig_dec_levels):
            star_inc = _sig_level_to_stars(lvl_inc)
            star_dec = _sig_level_to_stars(lvl_dec)

            if star_inc and star_dec:
                _add_significance_stars(ax, x - 0.15, star_inc, star_y, color='green')
                _add_significance_stars(ax, x + 0.15, star_dec, star_y, color='deeppink')
            elif star_inc:
                _add_significance_stars(ax, x, star_inc, star_y, color='green')
            elif star_dec:
                _add_significance_stars(ax, x, star_dec, star_y, color='deeppink')

        # Subplot labels
        ax.set_title(DICT_ID_TO_ACRONYM.get(region_id, str(region_id)),
                      fontsize=10, fontweight='bold', color=hex_color)
        ax.set_xticks(range(len(timepoints_plot)))
        ax.set_xticklabels(timepoints_plot, rotation=45, ha='right', fontsize=8)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)

    # Hide unused subplots
    for idx in range(n_regions, len(axes)):
        axes[idx].set_visible(False)

    # Common labels
    fig.text(0.02, 0.5, f'Effect Size ({param_config.normalization_method})',
             va='center', rotation='vertical', fontsize=12, fontweight='bold')
    fig.suptitle(f'Effect size of {param_config.name}',
                 fontsize=12, fontweight='bold', y=0.995)

    _add_coverage_colorbar(fig, gs[:, -1], cmap, cmap_norm,
                           label='Overlap (percentage of significant voxels)')

    fig.subplots_adjust(left=0.08, right=0.88, top=0.92, bottom=0.08,
                        hspace=0.8, wspace=1)
    return fig


# ===========================================================================
# 4. Grouped line plot
# ===========================================================================

def plot_lineplot_grouped(normalized_df, grouped_sig_df, param_config,
                          region_group, group_name=None, custom_range=None,
                          timepoint_order=None):
    """
    Line plot of effect size for a GROUP of regions (single plot).

    Parameters
    ----------
    normalized_df : DataFrame
    grouped_sig_df : DataFrame
        From compute_grouped_significance(). Has columns:
        timepoint, min_pval, sig_level, max_coverage_pct, etc.
    param_config : ParameterConfig
    region_group : list of int
    group_name : str, optional
    custom_range : tuple, optional
    timepoint_order : list of str, optional

    Returns
    -------
    matplotlib.Figure
    """
    if timepoint_order is None:
        timepoint_order = param_config.grouped_timepoint_order
    timepoints_plot = [tp for tp in timepoint_order
                       if tp in normalized_df['timepoint'].unique()]

    # Mean and std across all regions in the group per timepoint (pregnant only)
    df_pregnant = normalized_df[
        (normalized_df['condition'] == 'pregnant')
        & (normalized_df['region_id'].isin(region_group))
    ]
    stats_df = (
        df_pregnant
        .groupby('timepoint')['parameter_normalized']
        .agg(['mean', 'std'])
        .reset_index()
    )

    # Index grouped significance
    gsig = grouped_sig_df.set_index('timepoint')

    fig, ax = plt.subplots(figsize=(5, 4))
    cmap, cmap_norm = _setup_coverage_colormap()
    size_min, size_max = 50, 300

    x_positions, y_means, y_stds = [], [], []
    colors, sizes, sig_levels = [], [], []

    for tp in timepoints_plot:
        tp_data = stats_df[stats_df['timepoint'] == tp]
        if len(tp_data) == 0:
            continue

        x_positions.append(timepoints_plot.index(tp))
        y_means.append(tp_data['mean'].values[0])
        y_stds.append(tp_data['std'].values[0] if not np.isnan(tp_data['std'].values[0]) else 0)

        if tp in gsig.index:
            coverage_pct = gsig.loc[tp, 'max_coverage_pct']
            sig_levels.append(int(gsig.loc[tp, 'sig_level']))
        else:
            coverage_pct = np.nan
            sig_levels.append(0)

        colors.append(cmap(cmap_norm(coverage_pct)) if not np.isnan(coverage_pct) else 'gray')
        sizes.append(_coverage_to_size(coverage_pct, size_min, size_max))

    x_pos = np.array(x_positions)
    y_m = np.array(y_means)
    y_s = np.array(y_stds)

    # Line + shaded std
    ax.plot(x_pos, y_m, color='steelblue', alpha=0.7, linewidth=2)
    ax.axhline(y=param_config.reference_value, color='grey', linestyle='--', alpha=0.7)
    # ax.fill_between(x_pos, y_m - y_s, y_m + y_s, color='steelblue', alpha=0.2) # for std shape
    ax.errorbar(x_pos, y_m, yerr=y_s, color='black', alpha=0.5,
                fmt='none', capsize=3, capthick=1, elinewidth=1)  # for std bars

    # Coverage-colored dots
    for x, y, c, s in zip(x_pos, y_m, colors, sizes):
        ax.scatter(x, y, c=[c], s=s, zorder=10, edgecolors='black', linewidths=0.5)

    # Y-limits
    if custom_range:
        ax.set_ylim(custom_range)
    else:
        y_min = (y_m - y_s).min()
        y_max = (y_m + y_s).max()
        y_rng = y_max - y_min
        ax.set_ylim(y_min - y_rng * 0.15, y_max + y_rng * 0.25)

    # Significance stars
    y_lim_range = ax.get_ylim()[1] - ax.get_ylim()[0]
    star_y = ax.get_ylim()[1] - 0.08 * y_lim_range
    for x, level in zip(x_pos, sig_levels):
        _add_significance_stars(ax, x, _sig_level_to_stars(level), star_y)

    # Axes
    ax.set_xticks(range(len(timepoints_plot)))
    ax.set_xticklabels(timepoints_plot, rotation=45, ha='right', fontsize=10)
    ax.set_ylabel('Effect Size', fontsize=11)
    if group_name is None:
        group_name = ' + '.join([str(r) for r in region_group])
    ax.set_title(group_name, fontsize=12, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    _add_coverage_colorbar(fig, ax, cmap, cmap_norm)

    plt.tight_layout()
    return fig
