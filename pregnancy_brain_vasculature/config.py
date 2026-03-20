"""
config.py — Centralized configuration for vascular analysis.

All analysis parameters, thresholds, paths, and plot settings are defined here.
To switch parameters, change ACTIVE_PARAMETER at the bottom of this file.

Design decisions documented inline as comments.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from pregnancy_brain_vasculature.atlas_utils import query_region_ids


# ===========================================================================
# Dataclass definitions
# ===========================================================================

@dataclass
class HypothalamusConfig:
    """
    Configuration for hypothalamus-specific handling.

    Hypothalamic regions have data quality issues at certain timepoints:
    - GD10: data not exploitable → skip entirely
    - PP28: only a subset of samples are usable → stricter filter + separate
      permutation files re-run on this subset
    """
    parent_region_id: int = 1097

    # Timepoints to skip entirely for hypothalamic regions
    skipped_timepoints: Tuple[str, ...] = ('GD10',)

    # Timepoints that use alternative permutation files (with suffix)
    # Maps timepoint → filename suffix inserted before '.csv'
    alt_permutation_suffix: Dict[str, str] = field(default_factory=lambda: {
        'PP28': '_without_blurry_samples'
    })
    
    # Column in vascular_df that flags usable samples for hypothalamic regions
    sample_filter_column: str = 'kept_for_analysis_hypo'


@dataclass
class ParameterConfig:
    """
    Full configuration for one vascular parameter (e.g. n_degree_3).
    """
    # --- Identity ---
    name: str                     # Column name in vascular_df (e.g. 'n_degree_3')
    metric: str                   # Suffix for permutation filenames (e.g. '3')

    # --- Sample filtering ---
    # Which column in vascular_df to use for sample inclusion
    # (constructed as f'kept_for_analysis_{name}')

    # --- Outlier detection (MAD-based) ---
    # Threshold for modified z-score. 6 is permissive; recommended range 3.5–6.
    # We use 6 for both parameters because the data is noisy with small n per group.
    outlier_mad_threshold: float = 6.0

    # --- Normalization ---
    # 'fold change' for ratio data (degree_3: branching point counts)
    # 'difference' for count data (degree_1: endpoint counts, can be zero-heavy)
    normalization_method: str = 'fold change'

    # Reference value for horizontal line in plots (1.0 for fold change, 0.0 for difference)
    reference_value: float = 1.0

    # --- Heatmap color scale (TwoSlopeNorm) ---
    heatmap_vmin: float = 0.0
    heatmap_vcenter: float = 1.0
    heatmap_vmax: float = 1.5

    # --- Per-region lineplot ---
    lineplot_region_list: List[int] = field(default_factory=list)
    lineplot_custom_range: Optional[Tuple[float, float]] = None
    lineplot_ncols: int = 3
    lineplot_share_y: bool = False

    # --- Grouped lineplot ---
    grouped_region_groups: Dict[str, List[int]] = field(default_factory=dict)
    grouped_custom_range: Optional[Tuple[float, float]] = None
    # Timepoints to include in grouped plot (may differ from heatmap)
    grouped_timepoint_order: Tuple[str, ...] = (
        'GD6', 'GD10', 'GD15', 'PP3', 'PP28'
    )

    @property
    def sample_filter_column(self):
        return f'kept_for_analysis_{self.name}'


# ===========================================================================
# Constants
# ===========================================================================

# Mapping each timepoint to its control (virgin) timepoint for normalization.
# PP3 pregnant animals are normalized against GD6 virgin controls (same batch).
CONTROL_MAPPING = {
    'GD6': 'GD6',
    'GD10': 'GD10',
    'GD15': 'GD15',
    'PP3': 'GD6',
    'PP28': 'PP28',
    'multiparous': 'multiparous',
}

# Canonical timepoint ordering for plots
TIMEPOINT_ORDER = ('GD6', 'GD10', 'GD15', 'PP3', 'PP28', 'multiparous')

# Multiple comparison correction (Effective Number of Tests).
# Brain regions are spatially correlated: on average each region overlaps with
# ~27 neighbors, so the effective number of independent tests is reduced.
MEAN_NUMBER_OF_NEIGHBORS = 27  # estimated from atlas spatial adjacency

# Pseudocount added to avoid division by zero in fold change / log2FC
PSEUDOCOUNT = 0.5

# Normalization epsilon for z-score (minimum std to avoid division by tiny values)
ZSCORE_EPSILON = 0.5


# ===========================================================================
# Paths
# ===========================================================================

DATA_CSV = (
    '...'
)

PERMUTATION_DIR = (
    '...'
)

OUTPUT_DIR = '...'


def get_permutation_path(timepoint, metric, direction, suffix=''):
    """
    Build the path to a permutation results CSV.

    Parameters
    ----------
    timepoint : str
        e.g. 'GD6', 'PP28'
    metric : str
        e.g. '3' for degree_3
    direction : str
        'increase' or 'decrease'
    suffix : str
        Additional suffix before '.csv', e.g. '_without_blurry_sample'

    Returns
    -------
    str
        Full path to the CSV file.
    """
    filename = (
        f'{timepoint}_permutation_results_degree{metric}'
        f'_{direction}_10000_permutations{suffix}.csv'
    )
    return f'{PERMUTATION_DIR}/{filename}'


def get_output_path(parameter_name, plot_type, normalization_method, extra=''):
    """Build output path for a figure."""
    deg_folder = 'deg3' if '3' in parameter_name else 'deg1'
    extra_str = f'_{extra}' if extra else ''
    filename = f'{parameter_name}_{plot_type}_{normalization_method}{extra_str}.pdf'
    return f'{OUTPUT_DIR}/{deg_folder}/heatmaps/{filename}'


# ===========================================================================
# Parameter-specific configurations
# ===========================================================================

def _build_degree3_region_groups():
    """Build region groups for degree_3 analysis (cortical layer 5/6a)."""
    return {
        'Primary motor areas, layer 5 and 6a': [648, 844],
        'Secondary motor areas, layer 5 and 6a': [767, 1021],
        'Primary somatosensory area, nose, layer 5 and 6a': [702, 889],
        'Primary somatosensory area, lower limb, layer 5 and 6a': [1128, 478],
        'Primary somatosensory area, upper limb, layer 5 and 6a': [625, 945],
        'Primary somatosensory area, mouth, layer 5 and 6a': [974, 1102],
        'Primary somatosensory area, trunk, layer 5 and 6a': [1111, 9],
        'Primary somatosensory area, layers 5 and 6a':
            query_region_ids('Primary somatosensory area', ['5', '6a']),
        'Supplemental somatosensory area, layers 5 and 6a':
            query_region_ids('Supplemental somatosensory area', ['5', '6a']),
        'Visual areas, layers 5 and 6a':
            query_region_ids('visual area', ['5', '6a']),
        'Preoptic region': [515, 523, 272, 133],
    }

def _build_degree1_region_groups():
    """Build region groups for degree_3 analysis (cortical layer 5/6a)."""
    return {
        'Preoptic region': [515, 523, 272, 133],
        'Arcuate and Pvp': [126, 223],
        'Visual areas, layers 2 and 3':
            query_region_ids('visual area', ['5', '6a']),
    }

DEGREE_3_CONFIG = ParameterConfig(
    name='n_degree_3',
    metric='3',
    outlier_mad_threshold=6.0,
    normalization_method='fold change',
    reference_value=1.0,
    heatmap_vmin=0.0,
    heatmap_vcenter=1.0,
    heatmap_vmax=1.5,
    lineplot_region_list=[515, 133, 126, 523, 272, 648, 844, 767, 1021, 702, 889, 974, 1102, 625, 1128, 478, 945],
    lineplot_custom_range=(0.7, 1.6),
    lineplot_ncols=3,
    lineplot_share_y=False,
    grouped_region_groups=_build_degree3_region_groups(),
    grouped_custom_range=(0.7, 1.6),
    grouped_timepoint_order=('GD6', 'GD10', 'GD15', 'PP3', 'PP28'),
)

DEGREE_1_CONFIG = ParameterConfig(
    name='n_true_degree_1',
    metric='1',
    outlier_mad_threshold=4.0,
    normalization_method='difference',
    reference_value=0.0,
    heatmap_vmin=-25.0,
    heatmap_vcenter=0.0,
    heatmap_vmax=25.0,
    lineplot_region_list=[515, 133, 126, 523, 272, 1066, 41, 973, 821],
    lineplot_custom_range=(-10, 70),
    lineplot_ncols=3,
    lineplot_share_y=False,
    grouped_region_groups=_build_degree1_region_groups(),
    grouped_custom_range=(-10, 20),
    grouped_timepoint_order=('GD6', 'GD10', 'GD15', 'PP3', 'PP28'),
)

# Lookup for easy switching
PARAMETER_CONFIGS = {
    'n_degree_3': DEGREE_3_CONFIG,
    'n_true_degree_1': DEGREE_1_CONFIG,
}

HYPO_CONFIG = HypothalamusConfig()
