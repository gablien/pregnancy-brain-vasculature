"""
atlas_utils.py — brain atlas ontology data.

Loads the Allen Brain Atlas ontology once at import time and exposes:
    - ONTOLOGY_DF: full ontology DataFrame
    - DICT_ID_TO_NAME: region ID → full name
    - DICT_ID_TO_ACRONYM: region ID → acronym
    - DICT_ID_TO_COLOR: region ID → hex color string (without '#' prefix)
    - DICT_ID_TO_ORDER: region ID → graph_order (for anatomical sorting)

Also provides utility functions for working with the region hierarchy.
"""

import json
import os
import re

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Atlas paths
# ---------------------------------------------------------------------------
_ATLAS_DIR = f'/home/{os.getlogin()}/programs/ClearMap3/ClearMap/Resources/Atlas'
_ONTOLOGY_JSONL = os.path.join(_ATLAS_DIR, 'ABA_annotation_last.jsonl')
_ONTOLOGY_JSON = os.path.join(_ATLAS_DIR, 'ABA_annotation_last.json')


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _extract_id_to_graph_order(node, mapping=None):
    """Recursively extract id → graph_order mapping from hierarchical JSON."""
    if mapping is None:
        mapping = {}
    if 'id' in node and 'graph_order' in node:
        mapping[node['id']] = node['graph_order']
    if 'children' in node and isinstance(node['children'], list):
        for child in node['children']:
            _extract_id_to_graph_order(child, mapping)
    return mapping


# ---------------------------------------------------------------------------
# Load ontology 
# ---------------------------------------------------------------------------
ONTOLOGY_DF = pd.read_json(_ONTOLOGY_JSONL, lines=True)

DICT_ID_TO_NAME = dict(zip(ONTOLOGY_DF['id'], ONTOLOGY_DF['name']))
DICT_ID_TO_ACRONYM = dict(zip(ONTOLOGY_DF['id'], ONTOLOGY_DF['acronym']))
DICT_ID_TO_COLOR = dict(zip(ONTOLOGY_DF['id'], ONTOLOGY_DF['color_hex_triplet']))

# Graph order (for anatomical sorting in plots)
DICT_ID_TO_ORDER = {}
with open(_ONTOLOGY_JSON, 'r') as _f:
    _graph_data = json.load(_f)
if 'msg' in _graph_data and isinstance(_graph_data['msg'], list) and len(_graph_data['msg']) > 0:
    DICT_ID_TO_ORDER = _extract_id_to_graph_order(_graph_data['msg'][0])


# ---------------------------------------------------------------------------
# Regions to exclude from analysis
# ---------------------------------------------------------------------------
REGIONS_TO_REMOVE = {
    'fiber tracts': 1009,
    'ventricular systems': 73,
    'Medulla': 354,               # damaged during dissection
    'Main olfactory bulb': 507,   # damaged during dissection
    'Accessory olfactory bulb': 151,  # damaged during dissection
    'Infralimbic areas': 44,      # too anterior: damaged
    'Prelimbic areas': 972,       # too anterior: damaged
    'Orbital areas': 714,         # too anterior: damaged
}


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------
def extract_children_ids(region_id):
    """Return list of all descendant IDs (inclusive of region_id itself)."""
    children = ONTOLOGY_DF.set_index('id').at[region_id, 'all_children_structures_ids']
    if children is None or (isinstance(children, float) and pd.isna(children)):
        return [region_id]
    region_ids = list(children)
    region_ids.append(region_id)
    return region_ids


def get_hypothalamus_ids():
    """Return all region IDs belonging to the hypothalamus (ID 1097)."""
    return set(extract_children_ids(1097))


def get_isocortex_ids():
    """Return all region IDs belonging to the Isocortex (ID 315)."""
    return set(extract_children_ids(315))


def _classify_layer_depth(region_name):
    """
    Classify a cortical region as 'superficial' or 'deep' based on its layer.

    Superficial: layers 1, 2, 3, 2/3
    Deep: layers 4, 5, 6, 6a

    Returns
    -------
    str or None
        'superficial', 'deep', or None if no layer info found.
    """
    match = re.search(r'[Ll]ayer\s+(\d+(?:/\d+)?[a-z]?)', region_name)
    if not match:
        return None
    layer = match.group(1)
    if layer in ('1', '2', '3', '2/3'):
        return 'superficial'
    if layer in ('4', '5', '6', '6a'):
        return 'deep'
    return None


def filter_regions(initial_regions):
    """
    Filter region IDs to keep only leaf regions, removing:
    - Non-leaf regions (parent regions whose children are also in the set)
    - Damaged/excluded regions (fiber tracts, medulla, olfactory bulbs, etc.)
    - Layer 6b regions
    """
    initial_set = set(initial_regions.tolist()) if hasattr(initial_regions, 'tolist') else set(initial_regions)

    # Keep only leaf regions (no children present in the dataset)
    filtered_regions = []
    for region in initial_regions:
        row = ONTOLOGY_DF[ONTOLOGY_DF['id'] == region]
        if not row.empty:
            direct_children = row['all_children_structures_ids'].iloc[0]
            if not direct_children or all(child not in initial_set for child in direct_children):
                filtered_regions.append(region)

    # Build set of IDs to remove (including all children of excluded regions)
    ids_to_remove = set()
    for name, region_id in REGIONS_TO_REMOVE.items():
        ids_to_remove.update(extract_children_ids(region_id))

    # Remove excluded regions and layer 6b
    filtered_regions = [
        rid for rid in filtered_regions
        if rid not in ids_to_remove and '6b' not in DICT_ID_TO_NAME.get(rid, '')
    ]

    return filtered_regions


def get_region_color(region_id, default='808080'):
    """Return hex color string with '#' prefix for a region."""
    hex_color = DICT_ID_TO_COLOR.get(region_id, default)
    if not hex_color.startswith('#'):
        hex_color = '#' + hex_color
    return hex_color


def _find_color_group_name(color_hex):
    """
    Find the most ancestral region name for a given atlas color.

    Searches the full ontology for the region with the smallest graph_order
    (highest in the hierarchy) that has this color.
    """
    matching = ONTOLOGY_DF[ONTOLOGY_DF['color_hex_triplet'] == color_hex]
    if matching.empty:
        return f'Unknown ({color_hex})'
    orders = matching['id'].map(DICT_ID_TO_ORDER)
    valid = orders.dropna()
    if valid.empty:
        return matching.iloc[0]['name']
    return matching.loc[valid.idxmin(), 'name']


def query_region_ids(name_pattern, layer_pattern=None):
    """
    Query region IDs by name pattern, optionally filtering by layer.

    Parameters
    ----------
    name_pattern : str
        Substring to match in region name (case-insensitive).
    layer_pattern : str or list of str, optional
        Layer substring(s) to match (e.g. '5', '6a', ['5', '6a']).

    Returns
    -------
    list of int
        Matching region IDs.
    """
    mask = ONTOLOGY_DF['name'].str.contains(name_pattern, case=False, na=False)
    if layer_pattern is not None:
        if isinstance(layer_pattern, str):
            layer_pattern = [layer_pattern]
        layer_mask = pd.Series(False, index=ONTOLOGY_DF.index)
        for lp in layer_pattern:
            layer_mask |= ONTOLOGY_DF['name'].str.contains(lp, case=False, na=False)
        mask = mask & layer_mask
    return ONTOLOGY_DF['id'][mask].tolist()


def build_color_groups(region_ids):
    """
    Group region IDs by atlas color, splitting cortical groups by layer depth.

    Non-cortical regions are grouped by their atlas color alone.
    Cortical regions (descendants of Isocortex, ID 315) are further split:
      - "(superficial)": layers 1, 2/3
      - "(deep)": layers 4, 5, 6a
    Cortical regions without parseable layer info stay in an unsplit group.

    Parameters
    ----------
    region_ids : list of int
        Region IDs to group (typically the filtered leaf regions).

    Returns
    -------
    groups : dict
        {group_name: [region_ids]}
    ordered_names : list of str
        Group names sorted by mean anatomical graph_order.
    group_colors : dict
        {group_name: '#RRGGBB' color string}
    """
    isocortex_ids = get_isocortex_ids()

    # Step 1: bucket all regions by their atlas color
    color_to_regions = {}
    for rid in region_ids:
        color = DICT_ID_TO_COLOR.get(rid, '808080')
        color_to_regions.setdefault(color, []).append(rid)

    groups = {}
    group_colors = {}

    for color, rids in color_to_regions.items():
        base_name = _find_color_group_name(color)
        hex_color = f'#{color}' if not color.startswith('#') else color

        cortical = [r for r in rids if r in isocortex_ids]
        non_cortical = [r for r in rids if r not in isocortex_ids]

        # Cortical regions: split by layer depth
        if cortical:
            superficial, deep, unclassified = [], [], []
            for rid in cortical:
                depth = _classify_layer_depth(DICT_ID_TO_NAME.get(rid, ''))
                if depth == 'superficial':
                    superficial.append(rid)
                elif depth == 'deep':
                    deep.append(rid)
                else:
                    unclassified.append(rid)

            if superficial:
                gname = f'{base_name} (superficial)'
                groups[gname] = superficial
                group_colors[gname] = hex_color
            if deep:
                gname = f'{base_name} (deep)'
                groups[gname] = deep
                group_colors[gname] = hex_color
            if unclassified:
                groups.setdefault(base_name, []).extend(unclassified)
                group_colors.setdefault(base_name, hex_color)

        # Non-cortical regions: single group per color
        if non_cortical:
            groups.setdefault(base_name, []).extend(non_cortical)
            group_colors.setdefault(base_name, hex_color)

    # Step 2: sort groups by mean anatomical graph_order
    def _mean_order(gname):
        orders = [DICT_ID_TO_ORDER.get(r, float('inf')) for r in groups[gname]]
        return np.mean(orders) if orders else float('inf')

    ordered_names = sorted(groups.keys(), key=_mean_order)

    return groups, ordered_names, group_colors
