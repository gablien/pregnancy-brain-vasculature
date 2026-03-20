"""
main.py — User interface for analysis.

This script:
    - Runs the data processing pipeline
    - Generates the heatmap
    - Generates per-region and grouped line plots
    - Saves all figures as PDFs
"""

from pregnancy_brain_vasculature.config import (
    PARAMETER_CONFIGS, HYPO_CONFIG,
    DATA_CSV,
    get_output_path,
)
from pregnancy_brain_vasculature.data_processing import run_pipeline, compute_grouped_significance
from pregnancy_brain_vasculature.plotting import plot_heatmap, plot_heatmap_grouped, plot_lineplot_regions, plot_lineplot_grouped


# ===========================================================================
# Select parameter
# ===========================================================================
ACTIVE_PARAMETER = 'n_true_degree_1'
param_config = PARAMETER_CONFIGS[ACTIVE_PARAMETER]

# ===========================================================================
# Run data processing pipeline
# ===========================================================================
normalized_df, significance_df, perm_data, pval_threshold, filtered_region_ids = (
    run_pipeline(param_config, HYPO_CONFIG, DATA_CSV)
)

# ===========================================================================
# Plot 1: Heatmap (all regions)
# ===========================================================================
# print("\n" + "=" * 60)
# print("PLOT 1: Heatmap of effect size (all regions)")
# print("=" * 60)
#
# fig_heatmap = plot_heatmap(
#     normalized_df, significance_df, param_config,
#     pval_corrected=pval_threshold,
# )
# fig_heatmap.savefig(
#     get_output_path(param_config.name, 'heatmap', param_config.normalization_method),
#     transparent=True, dpi=600, format='pdf', bbox_inches='tight',
# )
# print(f"Saved: {get_output_path(param_config.name, 'heatmap', param_config.normalization_method)}")

# ===========================================================================
# Plot 2: Grouped heatmap (color groups, cortical layer split)
# ===========================================================================
print("\n" + "=" * 60)
print("PLOT 4: Grouped heatmap (color groups, cortical layer split)")
print("=" * 60)

fig_grouped_heatmap = plot_heatmap_grouped(
    normalized_df, perm_data, param_config, HYPO_CONFIG,
    filtered_region_ids, pval_corrected=pval_threshold,
    show_all=False,  # only show significant groups
)

fig_grouped_heatmap.savefig(
    get_output_path(param_config.name, 'heatmap_grouped', param_config.normalization_method),
    transparent=True, dpi=600, format='pdf', bbox_inches='tight',
)
print(f"Saved: {get_output_path(param_config.name, 'heatmap_grouped', param_config.normalization_method)}")

print("\n" + "=" * 60)
print("Done!")
print("=" * 60)

# ===========================================================================
# Plot 3: Per-region line plots
# ===========================================================================
print("\n" + "=" * 60)
print("PLOT 2: Per-region line plots")
print("=" * 60)

fig_lines = plot_lineplot_regions(
    normalized_df, significance_df, param_config,
    region_list=param_config.lineplot_region_list,
    ncols=param_config.lineplot_ncols,
    share_y=param_config.lineplot_share_y,
    custom_range=param_config.lineplot_custom_range,
)
fig_lines.savefig(
    get_output_path(param_config.name, 'lineplot', param_config.normalization_method),
    transparent=True, dpi=600, format='pdf', bbox_inches='tight',
)
print(f"Saved: {get_output_path(param_config.name, 'lineplot', param_config.normalization_method)}")

# ===========================================================================
# Plot 4: Grouped line plots
# ===========================================================================
# print("\n" + "=" * 60)
# print("PLOT 3: Grouped line plots")
# print("=" * 60)
#
# for group_name, region_group in param_config.grouped_region_groups.items():
#     print(f"\n--- {group_name} ---")
#
#     grouped_sig_df = compute_grouped_significance(
#         perm_data, region_group, HYPO_CONFIG,
#         pval_corrected=pval_threshold,
#         timepoints=list(param_config.grouped_timepoint_order),
#     )
#
#     fig_grouped = plot_lineplot_grouped(
#         normalized_df, grouped_sig_df, param_config,
#         region_group=region_group,
#         group_name=group_name,
#         custom_range=param_config.grouped_custom_range,
#     )
#     fig_grouped.savefig(
#         get_output_path(param_config.name, 'lineplot', param_config.normalization_method,
#                         extra=group_name),
#         transparent=True, dpi=600, format='pdf', bbox_inches='tight',
#     )
#     print(f"Saved: {get_output_path(param_config.name, 'lineplot', param_config.normalization_method, extra=group_name)}")
#
# print("\n" + "=" * 60)
# print("Done!")
# print("=" * 60)
