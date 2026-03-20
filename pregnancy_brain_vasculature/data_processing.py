"""
data_processing.py — Data pipeline from raw CSV to analysis-ready DataFrames.

Pipeline stages:
    1. load_data()              — Read the vascular CSV
    2. filter_and_clean()       — Region filter, sample filter, hypothalamus handling, outliers
    3. normalize()              — Normalize by virgin controls
    4. load_permutation_data()  — Load all permutation CSVs
    5. compute_significance_df()— Precompute per-region, per-timepoint significance
    6. compute_pval_threshold() — Multiple comparison correction

The main entry point is run_pipeline(), which chains all steps.
"""

import numpy as np
import pandas as pd

from pregnancy_brain_vasculature.atlas_utils import filter_regions, get_hypothalamus_ids
from pregnancy_brain_vasculature.config import (
    CONTROL_MAPPING, PSEUDOCOUNT, ZSCORE_EPSILON,
    MEAN_NUMBER_OF_NEIGHBORS, TIMEPOINT_ORDER,
    get_permutation_path,
)


# ===========================================================================
# 1. Data loading
# ===========================================================================

def load_data(csv_path):
    """Load the main vascular statistics CSV."""
    return pd.read_csv(csv_path)


# ===========================================================================
# 2. Filtering and cleaning
# ===========================================================================

def _detect_outliers_mad(df, parameter, threshold, groupby_cols=('region_id', 'group')):
    """
    Detect outliers using Modified Z-score based on MAD (Median Absolute Deviation).

    Modified Z-score = 0.6745 * (x - median) / MAD

    The constant 0.6745 makes MAD comparable to std for normal distributions.
    Threshold of 3.5 is commonly recommended (Iglewicz & Hoaglin).
    We use a higher threshold (6.0) because our per-group sample sizes are
    small (n=6-8) and the data is inherently noisy.
    """
    df = df.copy()
    df['is_outlier'] = False
    df['modified_zscore'] = np.nan

    for _, group_df in df.groupby(list(groupby_cols)):
        values = group_df[parameter].values
        median = np.median(values)
        mad = np.median(np.abs(values - median))

        if mad != 0:
            modified_zscore = 0.6745 * (values - median) / mad
            outlier_mask = np.abs(modified_zscore) > threshold
        elif np.all(values == median):
            modified_zscore = np.zeros_like(values)
            outlier_mask = np.array([False] * len(values))
        else:
            # MAD is 0 but values differ — flag anything not equal to median
            modified_zscore = np.where(values != median, np.inf, 0)
            outlier_mask = values != median

        df.loc[group_df.index, 'is_outlier'] = outlier_mask
        df.loc[group_df.index, 'modified_zscore'] = modified_zscore

    n_outliers = df['is_outlier'].sum()
    print(f"MAD outliers detected: {n_outliers} ({100 * n_outliers / len(df):.2f}%)")
    return df


def _handle_outliers(df, parameter, mad_threshold):
    """Detect and remove outlier rows."""
    df = _detect_outliers_mad(df, parameter, threshold=mad_threshold)
    n_outliers = df['is_outlier'].sum()
    df_clean = df[~df['is_outlier']].drop(columns=['is_outlier', 'modified_zscore'])
    print(f"Removed {n_outliers} outlier rows")
    return df_clean


def filter_and_clean(df, param_config, hypo_config):
    """
    Apply all filters to the raw vascular DataFrame.

    Steps:
        1. Sample filter (kept_for_analysis column)
        2. Region filter (leaf regions, remove damaged/excluded)
        3. Hypothalamus PP28 stricter sample filter
        4. Remove hypothalamus GD10 data
        5. Region completeness filter (adjusted for hypo)
        6. Outlier removal (MAD-based)

    Parameters
    ----------
    df : DataFrame
        Raw vascular_df.
    param_config : ParameterConfig
        Active parameter configuration.
    hypo_config : HypothalamusConfig
        Hypothalamus-specific configuration.

    Returns
    -------
    df_clean : DataFrame
        Filtered, outlier-removed DataFrame.
    filtered_region_ids : list
        List of region IDs that passed region filtering.
    """
    df = df.copy()
    hypo_ids = get_hypothalamus_ids()

    # 1. Sample filter
    df = df[df[param_config.sample_filter_column] == 'yes']

    # 2. Region filter
    filtered_region_ids = filter_regions(np.unique(df['region_id']))
    df = df[df['region_id'].isin(filtered_region_ids)]

    # 3. Hypothalamus PP28: apply stricter sample filter
    # Apply stricter sample filter for hypothalamic regions at timepoints
    # where data quality issues required re-running permutation analysis
    for timepoint in hypo_config.alt_permutation_suffix.keys():
        mask_hypo_tp = (
            df['region_id'].isin(hypo_ids) & (df['timepoint'] == timepoint)
        )
        mask_remove = mask_hypo_tp & (df[hypo_config.sample_filter_column] != 'yes')
        n_removed = mask_remove.sum()
        if n_removed > 0:
            print(f"Hypothalamus {timepoint}: removed {n_removed} samples "
                  f"(stricter '{hypo_config.sample_filter_column}' filter)")
        df = df[~mask_remove]

    # 4. Record all timepoints BEFORE removing hypo GD10
    #    (needed for completeness check)
    all_timepoints = set(df['timepoint'].unique())

    # 5. Remove hypothalamus data at skipped timepoints (e.g. GD10)
    for skip_tp in hypo_config.skipped_timepoints:
        mask_skip = df['region_id'].isin(hypo_ids) & (df['timepoint'] == skip_tp)
        n_skipped = mask_skip.sum()
        if n_skipped > 0:
            print(f"Hypothalamus {skip_tp}: removed {n_skipped} rows (data not exploitable)")
        df = df[~mask_skip]

    # 6. Region completeness filter
    #    Non-hypothalamic regions must be present in all timepoints, otherwise we remove them.
    #    Hypothalamic regions must have all timepoints EXCEPT the skipped ones.
    hypo_expected = all_timepoints - set(hypo_config.skipped_timepoints)
    valid_regions = []
    for rid, grp in df.groupby('region_id'):
        present = set(grp['timepoint'].unique())
        expected = hypo_expected if rid in hypo_ids else all_timepoints
        if expected.issubset(present):
            valid_regions.append(rid)
    df = df[df['region_id'].isin(valid_regions)]
    print(f"Regions after completeness filter: {len(valid_regions)}")

    # 7. Outlier removal
    df = _handle_outliers(df, param_config.name, param_config.outlier_mad_threshold)

    return df, filtered_region_ids


# ===========================================================================
# 3. Normalization
# ===========================================================================

def normalize(df, parameter, method):
    """
    Normalize parameter values by the mean of virgin (control) samples
    for each region within each batch/timepoint.

    Parameters
    ----------
    df : DataFrame
        Must contain columns: region_id, timepoint, condition, and the parameter.
    parameter : str
        Column name of the parameter to normalize.
    method : str
        One of: 'fold change', 'difference', 'log2(fold change)',
        'z-score', 'z-score(global)', 'none'.

    Returns
    -------
    DataFrame with added 'parameter_normalized' column.
    """

    df = df.copy()

    # Compute virgin (control) statistics per region and timepoint
    virgin_stats = (
        df[df['condition'] == 'virgin']
        .groupby(['region_id', 'timepoint'])[parameter]
        .agg(['mean', 'std'])
        .reset_index()
    )
    virgin_stats.columns = ['region_id', 'control_timepoint', 'virgin_mean', 'virgin_std']

    df['control_timepoint'] = df['timepoint'].map(CONTROL_MAPPING)
    df = df.merge(virgin_stats, on=['region_id', 'control_timepoint'], how='left')

    # Apply normalization
    if method == 'fold change':
        df['parameter_normalized'] = (
            (df[parameter] + PSEUDOCOUNT) / (df['virgin_mean'] + PSEUDOCOUNT)
        )

    elif method == 'difference':
        df['parameter_normalized'] = df[parameter] - df['virgin_mean']

    elif method == 'log2(fold change)':
        df['parameter_normalized'] = (
            np.log2(df[parameter] + PSEUDOCOUNT)
            - np.log2(df['virgin_mean'] + PSEUDOCOUNT)
        )

    elif method == 'z-score':
        df['parameter_normalized'] = (
            (df[parameter] - df['virgin_mean'])
            / np.maximum(df['virgin_std'], ZSCORE_EPSILON)
        )

    elif method == 'z-score(global)':
        global_virgin_std = (
            df[df['condition'] == 'virgin']
            .groupby('region_id')[parameter]
            .std()
            .reset_index()
        )
        global_virgin_std.columns = ['region_id', 'virgin_std_global']
        df = df.merge(global_virgin_std, on='region_id', how='left')
        df['parameter_normalized'] = (
            (df[parameter] - df['virgin_mean'])
            / np.maximum(df['virgin_std_global'], ZSCORE_EPSILON)
        )
        df = df.drop(columns=['virgin_std_global'])

    elif method == 'none':
        df['parameter_normalized'] = df[parameter]

    else:
        raise ValueError(
            f"Invalid normalization method '{method}'. "
            "Choose from: 'fold change', 'difference', 'log2(fold change)', "
            "'z-score', 'z-score(global)', 'none'."
        )

    df = df.drop(columns=['control_timepoint', 'virgin_mean', 'virgin_std'])
    return df


# ===========================================================================
# 4. Permutation data loading
# ===========================================================================

def load_permutation_data(param_config, hypo_config):
    """
    Load all permutation CSVs into a structured dict.

    Returns
    -------
    perm_data : dict
        Keys: (timepoint, direction) → DataFrame (index=region_id)
        Also includes hypo-specific entries: (timepoint, direction, 'hypo')
    """
    perm_data = {}
    timepoints = list(TIMEPOINT_ORDER)
    directions = ('increase', 'decrease')

    for tp in timepoints:
        for direction in directions:
            # Standard file
            path = get_permutation_path(tp, param_config.metric, direction)
            try:
                perm_data[(tp, direction)] = pd.read_csv(path, index_col='region_id')
                print(f"Loaded: {tp} {direction} ({len(perm_data[(tp, direction)])} regions)")
            except FileNotFoundError:
                print(f"Warning: not found — {path}")

            # Hypothalamus-specific file (only for alt_permutation_suffix timepoints)
            if tp in hypo_config.alt_permutation_suffix:
                suffix = hypo_config.alt_permutation_suffix[tp]
                hypo_path = get_permutation_path(
                    tp, param_config.metric, direction, suffix=suffix
                )
                try:
                    perm_data[(tp, direction, 'hypo')] = pd.read_csv(
                        hypo_path, index_col='region_id'
                    )
                    print(f"Loaded: {tp} {direction} (hypo, "
                          f"{len(perm_data[(tp, direction, 'hypo')])} regions)")
                except FileNotFoundError:
                    print(f"Warning: hypo file not found — {hypo_path}")

    return perm_data


# ===========================================================================
# 5. Precomputed significance DataFrame
# ===========================================================================

def _compute_pvalue_from_df(perm_df, region_id):
    """
    Compute p-value and coverage for a single region from a permutation DataFrame.

    Returns (coverage, pvalue) or (NaN, NaN) if region not found.
    """
    if region_id not in perm_df.index:
        return np.nan, np.nan

    row = perm_df.loc[region_id]
    true_val = row['true_test']
    perm_vals = row.drop('true_test').values
    pvalue = np.sum(perm_vals >= true_val) / len(perm_vals)
    return true_val, pvalue


def compute_significance_df(perm_data, hypo_config,
                            pval_corrected, pval_uncorrected=0.05):
    """
    Build a DataFrame with per-region, per-timepoint significance info.

    For hypothalamic regions:
    - Skipped timepoints (e.g. GD10) are excluded entirely.
    - Alternative permutation timepoints (e.g. PP28) use the hypo-specific files.

    Returns
    -------
    DataFrame with columns:
        region_id, timepoint,
        pval_inc, pval_dec, coverage_inc, coverage_dec,
        min_pval, max_coverage,
        sig_level_inc, sig_level_dec, sig_level
            (0 = not significant, 1 = uncorrected, 2 = corrected)
    """
    hypo_ids = get_hypothalamus_ids()

    # Collect all standard (non-hypo-variant) entries
    standard_keys = [(k[0], k[1]) for k in perm_data if len(k) == 2] # hypo-variant keys have a first element 'hypo'
    timepoints = sorted(set(k[0] for k in standard_keys))
    directions = sorted(set(k[1] for k in standard_keys))

    # Get union of all region_ids across all files
    all_region_ids = set()
    for key, df in perm_data.items():
        if len(key) == 2:  # standard entries only
            all_region_ids.update(df.index.tolist())

    rows = []
    for region_id in sorted(all_region_ids):
        is_hypo = region_id in hypo_ids

        for tp in timepoints:
            # Skip hypo regions at excluded timepoints
            if is_hypo and tp in hypo_config.skipped_timepoints:
                continue

            row = {'region_id': region_id, 'timepoint': tp}

            for direction in directions:
                # Choose the right permutation source
                if is_hypo and tp in hypo_config.alt_permutation_suffix:
                    hypo_key = (tp, direction, 'hypo')
                    source_df = perm_data.get(hypo_key, perm_data.get((tp, direction)))
                else:
                    source_df = perm_data.get((tp, direction))

                if source_df is None:
                    row[f'coverage_{direction[:3]}'] = np.nan
                    row[f'pval_{direction[:3]}'] = np.nan
                    continue

                coverage, pval = _compute_pvalue_from_df(source_df, region_id)
                row[f'coverage_{direction[:3]}'] = coverage # true value 
                row[f'pval_{direction[:3]}'] = pval

            rows.append(row)

    sig_df = pd.DataFrame(rows)

    # Derived columns
    sig_df['min_pval'] = sig_df[['pval_inc', 'pval_dec']].min(axis=1)

    # Coverage in percentage, take max across directions
    for col in ['coverage_inc', 'coverage_dec']:
        sig_df[f'{col}_pct'] = sig_df[col] * 100
    sig_df['max_coverage_pct'] = sig_df[['coverage_inc_pct', 'coverage_dec_pct']].max(axis=1)

    # Significance levels
    sig_df['sig_level_inc'] = _classify_significance(sig_df['pval_inc'], pval_corrected, pval_uncorrected)
    sig_df['sig_level_dec'] = _classify_significance(sig_df['pval_dec'], pval_corrected, pval_uncorrected)
    sig_df['sig_level'] = _classify_significance(sig_df['min_pval'], pval_corrected, pval_uncorrected)

    print(f"\nSignificance summary:")
    print(f"  Total (region, timepoint) pairs: {len(sig_df)}")
    print(f"  Uncorrected significant: {(sig_df['sig_level'] >= 1).sum()}")
    print(f"  Corrected significant:   {(sig_df['sig_level'] == 2).sum()}")

    return sig_df


def _classify_significance(pvals, pval_corrected, pval_uncorrected):
    """Classify p-values into significance levels: 0, 1, or 2."""
    levels = pd.Series(0, index=pvals.index, dtype=int)
    levels[pvals < pval_uncorrected] = 1
    levels[pvals < pval_corrected] = 2
    return levels


# ===========================================================================
# 6. Grouped significance (for grouped lineplots)
# ===========================================================================

def compute_grouped_significance(perm_data, region_group, hypo_config,
                                 pval_corrected, pval_uncorrected=0.05,
                                 timepoints=None):
    """
    Compute significance for a GROUP of regions by summing coverage.
    Used for figures grouping regions together. 

    Sums the true test statistic and each permutation across regions in the
    group, then computes a joint p-value.

    Parameters
    ----------
    perm_data : dict
        Loaded permutation DataFrames (from load_permutation_data).
    region_group : list of int
        Region IDs in the group.
    hypo_config : HypothalamusConfig
    pval_corrected, pval_uncorrected : float
    timepoints : list of str, optional
        Timepoints to compute for. Defaults to all available.

    Returns
    -------
    DataFrame with columns:
        timepoint, direction, grouped_coverage, pval, sig_level
    """
    hypo_ids = get_hypothalamus_ids()
    region_set = set(region_group)

    # Determine if this group contains hypothalamic regions
    has_hypo = bool(region_set & hypo_ids)

    if timepoints is None:
        standard_keys = [k for k in perm_data if len(k) == 2]
        timepoints = sorted(set(k[0] for k in standard_keys))

    rows = []
    for tp in timepoints:
        for direction in ('increase', 'decrease'):
            # Choose source: for groups that are fully hypothalamic and
            # the timepoint has an alt file, use the hypo file
            if has_hypo and tp in hypo_config.alt_permutation_suffix:
                hypo_key = (tp, direction, 'hypo')
                source_df = perm_data.get(hypo_key, perm_data.get((tp, direction)))
            else:
                source_df = perm_data.get((tp, direction))

            if source_df is None:
                rows.append({
                    'timepoint': tp, 'direction': direction,
                    'grouped_coverage': np.nan, 'pval': np.nan,
                })
                continue

            # Skip if this is a hypo-skipped timepoint and group is all hypo
            if has_hypo and tp in hypo_config.skipped_timepoints:
                # Check if ALL regions in group are hypo
                if region_set.issubset(hypo_ids):
                    rows.append({
                        'timepoint': tp, 'direction': direction,
                        'grouped_coverage': np.nan, 'pval': np.nan,
                    })
                    continue

            # Filter to regions in group that exist in the file
            available = [r for r in region_group if r in source_df.index]
            if len(available) == 0:
                rows.append({
                    'timepoint': tp, 'direction': direction,
                    'grouped_coverage': np.nan, 'pval': np.nan,
                })
                continue

            df_group = source_df.loc[available]
            true_sum = df_group['true_test'].sum()
            perm_sums = df_group.drop(columns=['true_test']).sum(axis=0).values
            pval = np.sum(perm_sums >= true_sum) / len(perm_sums)

            rows.append({
                'timepoint': tp,
                'direction': direction,
                'grouped_coverage': true_sum,
                'pval': pval,
            })

    grouped_df = pd.DataFrame(rows)

    # Pivot to get min pval across directions per timepoint
    pivot = grouped_df.pivot(index='timepoint', columns='direction', values='pval')
    pivot['min_pval'] = pivot.min(axis=1)
    pivot['sig_level'] = _classify_significance(
        pivot['min_pval'], pval_corrected, pval_uncorrected
    )

    # Also get coverage per direction
    cov_pivot = grouped_df.pivot(index='timepoint', columns='direction', values='grouped_coverage')

    result = pd.DataFrame({
        'timepoint': pivot.index,
        'pval_inc': pivot.get('increase', np.nan),
        'pval_dec': pivot.get('decrease', np.nan),
        'min_pval': pivot['min_pval'],
        'sig_level': pivot['sig_level'],
        'coverage_inc': cov_pivot.get('increase', np.nan) * 100,  # to percent
        'coverage_dec': cov_pivot.get('decrease', np.nan) * 100,
    }).reset_index(drop=True)
    result['max_coverage_pct'] = result[['coverage_inc', 'coverage_dec']].max(axis=1)

    return result


# ===========================================================================
# 7. P-value threshold
# ===========================================================================

def compute_pval_threshold(n_regions, alpha=0.05):
    """
    Compute corrected p-value threshold using Effective Number of Tests (Meff).

    Meff = n_regions / mean_number_of_neighbors

    Brain regions are spatially correlated, so the effective number of
    independent tests is smaller than the total number of regions.
    """
    meff = n_regions / MEAN_NUMBER_OF_NEIGHBORS
    threshold = alpha / meff
    print(f"P-value correction: {n_regions} regions, "
          f"Meff = {meff:.1f}, threshold = {threshold:.6f}")
    return threshold


# ===========================================================================
# 8. Main pipeline
# ===========================================================================

def run_pipeline(param_config, hypo_config, data_csv):
    """
    Run the full data processing pipeline.

    Returns
    -------
    normalized_df : DataFrame
        Normalized vascular data with 'parameter_normalized' column.
    significance_df : DataFrame
        Precomputed significance for every (region_id, timepoint).
    perm_data : dict
        Loaded permutation DataFrames (for grouped analysis).
    pval_threshold : float
        Corrected p-value threshold.
    filtered_region_ids : list
        Region IDs that passed filtering.
    """
    print("=" * 60)
    print(f"Running pipeline for: {param_config.name}")
    print(f"Normalization: {param_config.normalization_method}")
    print("=" * 60)

    # 1. Load data
    print("\n--- Loading data ---")
    raw_df = load_data(data_csv)
    print(f"Loaded {len(raw_df)} rows")

    # 2. Filter and clean
    print("\n--- Filtering and cleaning ---")
    clean_df, filtered_region_ids = filter_and_clean(raw_df, param_config, hypo_config)
    print(f"After filtering: {len(clean_df)} rows, "
          f"{clean_df['region_id'].nunique()} regions")

    # 3. Normalize
    print("\n--- Normalizing ---")
    normalized_df = normalize(
        clean_df, param_config.name, param_config.normalization_method
    )

    # 4. P-value threshold
    pval_threshold = compute_pval_threshold(len(filtered_region_ids))

    # 5. Load permutation data
    print("\n--- Loading permutation data ---")
    perm_data = load_permutation_data(param_config, hypo_config)

    # 6. Compute significance
    print("\n--- Computing significance ---")
    significance_df = compute_significance_df(
        perm_data, hypo_config,
        pval_corrected=pval_threshold,
        pval_uncorrected=0.05,
    )

    return normalized_df, significance_df, perm_data, pval_threshold, filtered_region_ids
