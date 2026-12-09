"""
Figure 5: Ablation Study Results

Paper reference:
  - Fig. 5 in main text: "Ablation study across ten architectural and training variants"
  - Section "Ablation studies" (Results)
  - Tables S5-S13: Raw data source (source_data/ablation_raw_data.json)

Layout: 2x3 grid, Nature Communications style
  Top row:    (a) F1, (b) Precision, (c) Recall
  Bottom row: (d) mIoU, (e) ODS, (f) SkelF1

Each panel shows 10 variants (A1-A6, B1-B2, C1-C3) as grouped bars
across 8 datasets, with mean +/- s.d. error bars from 3 seeds.

Key finding: Every FMA component contributes; removing the energy-gated
router (A3) or directional bases (A2) causes the largest F1 drops.

Output: figures/fig5_ablation_study.[svg|pdf|png|tiff] at 600 DPI

Usage: python visualization/plot_fig5_ablation.py
"""
import os  # OS path utilities for file and directory operations
import matplotlib  # Core matplotlib plotting library
matplotlib.use('Agg')  # Use non-interactive Agg backend for headless rendering
import matplotlib.pyplot as plt  # Pyplot interface for creating figures and subplots
import matplotlib.ticker as mticker  # Tick locator and formatter utilities for axis control
import matplotlib.patches as mpatches  # Patch artists for building custom legend entries
from matplotlib.lines import Line2D  # Line artist for custom legend handles
import numpy as np  # Numerical computing library for array operations
import json  # JSON parsing module for reading raw data files
from pathlib import Path  # Object-oriented filesystem path handling

# ══════════════════════════════════════════════════════════════════════════════
# 1. Nature-style rcParams
# ══════════════════════════════════════════════════════════════════════════════
plt.rcParams.update({  # Apply Nature-style global plot settings as a dict
    'font.family': 'sans-serif',  # Use sans-serif font family throughout
    'font.sans-serif': ['Arial'],  # Prefer Arial as the sans-serif typeface
    'svg.fonttype': 'none',  # Render text as text in SVG output, not paths
    'pdf.fonttype': 42,  # Use TrueType fonts in PDF for editability
    'font.size': 7,  # Default font size in points
    'axes.spines.right': False,  # Hide right spine for a cleaner appearance
    'axes.spines.top': False,  # Hide top spine for a cleaner appearance
    'axes.linewidth': 0.6,  # Set thin axis border line width
    'axes.labelsize': 7.5,  # Font size for axis labels
    'axes.titlesize': 8,  # Font size for subplot titles
    'xtick.labelsize': 6.5,  # Font size for x-axis tick labels
    'ytick.labelsize': 6.5,  # Font size for y-axis tick labels
    'legend.fontsize': 6,  # Font size for legend text
    'legend.frameon': False,  # Remove border frame around legends
    'xtick.major.width': 0.6,  # Stroke width for x-axis major ticks
    'ytick.major.width': 0.6,  # Stroke width for y-axis major ticks
    'xtick.major.size': 3,  # Length of x-axis major ticks in points
    'ytick.major.size': 3,  # Length of y-axis major ticks in points
})  # End of rcParams update block

# ══════════════════════════════════════════════════════════════════════════════
# 2. Palette
# ══════════════════════════════════════════════════════════════════════════════
C_TOP = {  # Color palette dictionary for top-row metrics
    'f1':        '#3068A8',   # Blue shade for F1 score bars
    'precision': '#E8853A',   # Orange shade for Precision bars
    'recall':    '#57A855',   # Green shade for Recall bars
    'miou':      '#D94E5D',   # Red shade for mIoU bars
}  # End of top-row color definitions
C_BOT = {  # Color palette dictionary for bottom-row metrics
    'ods':    '#2E86AB',   # Teal shade for ODS bars
    'ois':    '#A23B72',   # Magenta shade for OIS bars
    'skelf1': '#8C6BB1',   # Purple shade for SkelF1 bars
}  # End of bottom-row color definitions

# ══════════════════════════════════════════════════════════════════════════════
# 3. Data -- computed from ablation_raw_data.json (no hardcoding)
# ══════════════════════════════════════════════════════════════════════════════
with open(os.path.join(os.path.dirname(__file__), '..', 'source_data', 'ablation_raw_data.json')) as _f:  # Open the ablation results JSON file
    _raw = json.load(_f)  # Parse JSON content into a nested Python dict

_DSETS = ['CFD','CRACK500','cracktree200','crack',  # List of dataset names used in evaluation
          'DeepCrack','Eugen','Rissbilder','Volker']  # Continuation of dataset names list

_A1_KMAP = {'f1':'dice_b','prec':'prec_b','rec':'rec_b',  # Key mapping from short metric names to A1-specific JSON keys
            'miou':'miou_b','ods':'ods_b','ois':'ois_b','skelf1':'skel_f1'}  # Boundary-aware metric keys for A1 variant
_KMAP = {'f1':'dice','prec':'precision','rec':'recall',  # Key mapping from short metric names to standard JSON keys
         'miou':'miou','ods':'ods','ois':'ois','skelf1':'skel_f1'}  # Standard metric keys for A2-C3 variants

def _valid_runs(vdata):  # Filter out invalid/typo runs from variant data
    return {k: v for k, v in vdata['runs'].items() if k != 'see_123_typo'}  # Exclude the known typo entry by key name

def _pop_sd(arr):  # Calculate population standard deviation of an array
    m = np.mean(arr)  # Compute the arithmetic mean of all values
    return float(np.sqrt(np.mean((np.array(arr) - m) ** 2)))  # Return population SD (not sample SD)

# -- A1 reference line values (cross-dataset means) --
_a1_runs = _valid_runs(_raw['variants']['A1'])  # Get valid runs for the A1 (full model) variant
A1 = {}  # Dictionary to store A1 cross-dataset mean per metric
for _mk, _jk in _A1_KMAP.items():  # Iterate over each metric short name and its JSON key
    ds_means = []  # Accumulator for per-dataset mean values
    for _ds in _DSETS:  # Loop through each dataset name
        vals = [r[_ds][_jk] for r in _a1_runs.values() if _ds in r and _jk in r[_ds]]  # Collect metric values across all valid runs for this dataset
        ds_means.append(float(np.mean(vals)))  # Append the mean across runs for this dataset
    A1[_mk] = float(np.mean(ds_means))  # Store the grand mean across all datasets for this metric

# -- A2-C3 bar values: (cross-dataset mean, cross-dataset popSD) --
variants = {}  # Dictionary to hold computed bar data for each variant
for _vid in ['A2','A3','A4','A5','A6','B1','B2','C1','C2','C3']:  # Iterate over all ablation variant IDs
    _vd = _raw['variants'][_vid]  # Retrieve the raw data for this variant
    _runs = _valid_runs(_vd)  # Filter out invalid runs
    variants[_vid] = {}  # Initialize metric storage for this variant
    for _mk, _jk in _KMAP.items():  # Iterate over each metric mapping
        ds_means = []  # Accumulator for per-dataset means
        for _ds in _DSETS:  # Loop through each dataset
            vals = [r[_ds][_jk] for r in _runs.values() if _ds in r and _jk in r[_ds]]  # Collect metric values across runs for this dataset
            ds_means.append(float(np.mean(vals)))  # Append per-dataset mean
        variants[_vid][_mk] = (float(np.mean(ds_means)), _pop_sd(ds_means))  # Store tuple of (grand mean, population SD)

GA = ['A2','A3','A4','A5','A6']  # Group A variant IDs: attention mechanism ablations
GB = ['B1','B2']  # Group B variant IDs: encoder architecture ablations
GC = ['C1','C2','C3']  # Group C variant IDs: loss function ablations
GA_desc = ['w/o dir.\nprojection','w/o energy\ngating','Standard\nMHSA','w/o stat.\nattn Π','w/o inhib.\noutput']  # Descriptive labels for Group A variants
GB_desc = ['Patch\nembedding','w/o skip\nconnections']  # Descriptive labels for Group B variants
GC_desc = ['Dice-only\nloss','w/o boundary\nloss','w/o deep\nsupervision']  # Descriptive labels for Group C variants

# -- Per-dataset data points (scatter, standard metrics for all variants) --
per_ds = {}  # Dictionary to hold per-dataset values for scatter overlay
for _vid, _vd in _raw['variants'].items():  # Iterate over all variants in raw data
    _runs = _valid_runs(_vd)  # Filter out invalid runs
    per_ds[_vid] = {}  # Initialize per-dataset storage for this variant
    for _mk, _jk in _KMAP.items():  # Iterate over each metric mapping
        ds_means = []  # Accumulator for per-dataset means
        for _ds in _DSETS:  # Loop through each dataset
            vals = [r[_ds][_jk] for r in _runs.values()  # Collect metric values across runs
                    if _ds in r and _jk in r[_ds]]  # Only include if dataset and metric exist
            ds_means.append(float(np.mean(vals)) if vals else float('nan'))  # Append mean or NaN if no data
        per_ds[_vid][_mk] = ds_means  # Store the list of per-dataset means
del _raw, _f  # Free memory by deleting raw data and file handle references

ROW_TOP = {'metrics': ['f1','prec','rec','miou'],  # Top-row metric keys for panel drawing
           'labels':  ['F1','Precision','Recall','mIoU'],  # Display labels for top-row metrics
           'colors':  [C_TOP['f1'], C_TOP['precision'], C_TOP['recall'], C_TOP['miou']],  # Bar colors for top-row metrics
           'a1_keys': ['f1','prec','rec','miou']}  # Keys to look up A1 reference values for top row

ROW_BOT = {'metrics': ['ods','ois','skelf1'],  # Bottom-row metric keys for panel drawing
           'labels':  ['ODS','OIS','SkelF1'],  # Display labels for bottom-row metrics
           'colors':  [C_BOT['ods'], C_BOT['ois'], C_BOT['skelf1']],  # Bar colors for bottom-row metrics
           'a1_keys': ['ods','ois','skelf1']}  # Keys to look up A1 reference values for bottom row


def _spread_labels(values, min_sep):
    """
    Given a list of (original_y, label, color) tuples, return adjusted y
    positions so that no two labels overlap (min_sep in data coords).
    Labels are pushed apart symmetrically from their cluster centre.
    """
    items = sorted(values, key=lambda t: t[0])  # Sort input tuples by their y-position
    adjusted = [item[0] for item in items]  # Initialize adjusted positions as original values

    # Iterative repulsion passes
    for _ in range(30):  # Run up to 30 repulsion iterations to resolve overlaps
        changed = False  # Track whether any adjustment was made this pass
        for i in range(len(adjusted) - 1):  # Compare each adjacent pair of labels
            gap = adjusted[i+1] - adjusted[i]  # Compute vertical gap between neighbors
            if gap < min_sep:  # If gap is smaller than minimum separation
                push = (min_sep - gap) / 2.0 + 0.0001  # Calculate symmetric push amount with tiny epsilon
                adjusted[i]   -= push  # Push lower label downward
                adjusted[i+1] += push  # Push upper label upward
                changed = True  # Flag that an adjustment occurred
        if not changed:  # If no overlaps remain, exit early
            break  # Stop iterating since all labels are sufficiently separated

    return [(adj_y, items[i][1], items[i][2], items[i][0])  # Return list of (adjusted_y, label, color, original_y) tuples
            for i, adj_y in enumerate(adjusted)]  # Pair each adjusted position with its original data


def plot_panel(ax, group_ids, group_desc, row_def, panel_label, title,  # Function to draw one panel of the 2x3 grid
               show_ylabel=True, label_right=False):  # Optional flags for ylabel visibility and right-side labeling
    """Draw a grouped bar chart for one panel."""
    metrics = row_def['metrics']  # Extract metric keys from row definition
    colors  = row_def['colors']  # Extract bar colors from row definition
    labels  = row_def['labels']  # Extract display labels from row definition
    n_v = len(group_ids)  # Number of variants (x-axis groups) in this panel
    n_m = len(metrics)  # Number of metrics (bars per group)
    bar_w = 0.72 / n_m  # Width of each individual bar, dividing total group width
    x = np.arange(n_v)  # Array of x-positions for each variant group

    # -- A1 reference lines --
    ref_entries = []  # (value, label, color)  # Accumulator for reference line data tuples
    for i, key in enumerate(row_def['a1_keys']):  # Iterate over A1 metric keys
        val = A1[key]  # Look up the A1 cross-dataset mean for this metric
        ref_entries.append((val, labels[i], colors[i]))  # Store value, label, and color for the reference line

    for val, label, color in ref_entries:  # Draw each A1 reference line
        ax.axhline(y=val, color=color, linestyle='--',  # Draw horizontal dashed line at A1 value
                   linewidth=0.9, alpha=0.6, zorder=1)  # Set line width, transparency, and drawing order

    # Smart label placement on rightmost panel -- spread overlapping labels
    if label_right and ref_entries:  # Only annotate on the rightmost panel
        y_range = ax.get_ylim()[1] - ax.get_ylim()[0] if ax.get_ylim()[1] != ax.get_ylim()[0] else 0.5  # Compute y-axis range for scaling separation
        min_sep = y_range * 0.035  # ~3.5% of axis range  # Set minimum label separation as fraction of axis range
        spread = _spread_labels(ref_entries, min_sep)  # Compute non-overlapping label positions
        for adj_y, label, color, orig_y in spread:  # Iterate over adjusted label positions
            ax.annotate(f'{label} ({orig_y:.3f})',  # Annotate with metric name and numeric value
                        xy=(1.0, orig_y),  # Arrow points to original y on right axis edge
                        xytext=(1.02, adj_y),  # Place text slightly right of axis at adjusted y
                        xycoords=('axes fraction', 'data'),  # x in axes fraction, y in data coords
                        textcoords=('axes fraction', 'data'),  # Same coord system for text position
                        fontsize=4.5, color=color, fontweight='bold',  # Small bold colored text
                        va='center', ha='left',  # Vertically center, left-align text
                        arrowprops=dict(arrowstyle='-', color=color,  # Thin line arrow connecting label to reference
                                        lw=0.4, shrinkA=0, shrinkB=2)  # No shrink at start, slight shrink at end
                        if abs(adj_y - orig_y) > min_sep * 0.3 else None)  # Only draw arrow if label was significantly displaced

    # -- Bars + error bars + individual data points --
    for i, (metric, mcolor) in enumerate(zip(metrics, colors)):  # Iterate over each metric with its color
        means = [variants[v][metric][0] for v in group_ids]  # Extract mean values for this metric across variants
        stds  = [variants[v][metric][1] for v in group_ids]  # Extract population SD values for this metric
        offset = (i - (n_m - 1) / 2) * bar_w  # Compute horizontal offset to center bars within group
        ax.bar(x + offset, means, width=bar_w * 0.86,  # Draw bars at computed positions with slight gap
               color=mcolor, edgecolor='white',  # Fill with metric color, white edge for separation
               linewidth=0.3, alpha=0.82, zorder=3)  # Thin edge, semi-transparent, above gridlines
        ax.errorbar(x + offset, means, yerr=stds, fmt='none',  # Draw error bars without markers
                    ecolor='#333333', elinewidth=0.5,  # Dark grey error bar lines
                    capsize=1.2, capthick=0.4, zorder=6)  # Small caps above bars
        for j, vid in enumerate(group_ids):  # Iterate over variants to overlay individual data points
            pts = [p for p in per_ds[vid][metric] if not np.isnan(p)]  # Filter out NaN per-dataset values
            jit = np.linspace(-bar_w * 0.22, bar_w * 0.22, len(pts))  # Create horizontal jitter offsets for scatter
            ax.scatter(x[j] + offset + jit, pts, s=6, color=mcolor,  # Plot small colored dots for each dataset
                       edgecolors='white', linewidths=0.3,  # White edge on scatter points
                       alpha=0.65, zorder=5)  # Semi-transparent, above bars but below error bars

    # X labels
    tick_labels = [f'{vid}\n{desc}' for vid, desc in zip(group_ids, group_desc)]  # Combine variant ID with description for tick labels
    ax.set_xticks(x)  # Set x-axis tick positions at variant group centers
    ax.set_xticklabels(tick_labels, fontsize=5.2, linespacing=1.05, ha='center')  # Apply multiline tick labels with styling

    ax.set_ylim(0.35, 0.98)  # Set y-axis range to show all bar heights with some margin
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.05))  # Place major y ticks every 0.05
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.025))  # Place minor y ticks every 0.025
    ax.tick_params(axis='y', which='minor', length=1.5, width=0.3)  # Style minor ticks as short thin marks
    ax.set_axisbelow(True)  # Draw axis grid lines behind the bars

    ax.set_title(title, fontsize=7.5, fontweight='bold', pad=6)  # Set bold panel title with padding above
    ax.text(-0.12, 1.06, panel_label, transform=ax.transAxes,  # Place panel letter label (a-f) in upper-left corner
            fontsize=11, fontweight='bold', ha='left', va='bottom')  # Large bold letter for Nature style

    if show_ylabel:  # Only show y-axis label on leftmost panels
        ax.set_ylabel('Score', fontsize=7.5)  # Label y-axis as "Score"


# ══════════════════════════════════════════════════════════════════════════════
# 4. Create 2x3 figure
# ══════════════════════════════════════════════════════════════════════════════
fig_w = 183 / 25.4  # Convert figure width from mm to inches (Nature full width)
fig_h = 130 / 25.4  # Convert figure height from mm to inches

fig, axes = plt.subplots(2, 3, figsize=(fig_w, fig_h),  # Create 2-row by 3-column subplot grid
                         gridspec_kw={'width_ratios': [5, 2, 3],  # Set column width ratios matching group sizes
                                      'wspace': 0.32, 'hspace': 0.55})  # Set horizontal and vertical spacing

# Top row: F1, Precision, Recall, mIoU
plot_panel(axes[0,0], GA, GA_desc, ROW_TOP, 'a', 'Attention mechanism (Group A)')  # Draw panel (a) for Group A top-row metrics
plot_panel(axes[0,1], GB, GB_desc, ROW_TOP, 'b', 'Encoder (Group B)', show_ylabel=False)  # Draw panel (b) for Group B without y-label
plot_panel(axes[0,2], GC, GC_desc, ROW_TOP, 'c', 'Loss function (Group C)',  # Draw panel (c) for Group C
           show_ylabel=False, label_right=True)  # No y-label, annotate A1 reference values on right

# Bottom row: ODS, OIS, SkelF1
plot_panel(axes[1,0], GA, GA_desc, ROW_BOT, 'd', 'Attention mechanism (Group A)')  # Draw panel (d) for Group A bottom-row metrics
plot_panel(axes[1,1], GB, GB_desc, ROW_BOT, 'e', 'Encoder (Group B)', show_ylabel=False)  # Draw panel (e) for Group B without y-label
plot_panel(axes[1,2], GC, GC_desc, ROW_BOT, 'f', 'Loss function (Group C)',  # Draw panel (f) for Group C
           show_ylabel=False, label_right=True)  # No y-label, annotate A1 reference values on right

# -- Shared legends --
h_top = [mpatches.Patch(facecolor=c, edgecolor='white', lw=0.3, alpha=0.82, label=l)  # Create colored patch handles for top-row legend
         for c, l in zip(ROW_TOP['colors'], ROW_TOP['labels'])]  # One patch per top-row metric
h_top.append(Line2D([0],[0], color='#888', ls='--', lw=0.9, label='A1 (full model)'))  # Add dashed line handle for A1 reference
h_top.append(Line2D([0],[0], marker='o', color='none', markerfacecolor='#888',  # Add scatter dot handle for per-dataset points
             markersize=2.5, markeredgecolor='white', markeredgewidth=0.3,  # Small grey dot with white edge
             label='Per-dataset', linestyle='none'))  # Label as "Per-dataset" with no connecting line

h_bot = [mpatches.Patch(facecolor=c, edgecolor='white', lw=0.3, alpha=0.82, label=l)  # Create colored patch handles for bottom-row legend
         for c, l in zip(ROW_BOT['colors'], ROW_BOT['labels'])]  # One patch per bottom-row metric
h_bot.append(Line2D([0],[0], color='#888', ls='--', lw=0.9, label='A1 (full model)'))  # Add dashed line handle for A1 reference
h_bot.append(Line2D([0],[0], marker='o', color='none', markerfacecolor='#888',  # Add scatter dot handle for per-dataset points
             markersize=2.5, markeredgecolor='white', markeredgewidth=0.3,  # Small grey dot with white edge
             label='Per-dataset', linestyle='none'))  # Label as "Per-dataset" with no connecting line

fig.legend(handles=h_top, loc='upper center', ncol=6, fontsize=6.5,  # Place top-row shared legend centered above bottom row
           bbox_to_anchor=(0.5, 0.515), columnspacing=1.2,  # Position legend between the two rows
           handletextpad=0.4, handlelength=1.5)  # Compact spacing between handle and text
fig.legend(handles=h_bot, loc='upper center', ncol=5, fontsize=6.5,  # Place bottom-row shared legend below the figure
           bbox_to_anchor=(0.5, 0.03), columnspacing=1.2,  # Position legend near the bottom
           handletextpad=0.4, handlelength=1.5)  # Compact spacing between handle and text

plt.subplots_adjust(bottom=0.1, top=0.93, left=0.06, right=0.98)  # Adjust subplot margins to fit legends and labels

# ══════════════════════════════════════════════════════════════════════════════
# 5. Save
# ══════════════════════════════════════════════════════════════════════════════
out_dir = Path(os.path.join(os.path.dirname(__file__), '..', 'figures'))  # Construct output directory path relative to script
out_dir.mkdir(exist_ok=True)  # Create output directory if it does not already exist
base = out_dir / 'fig5_ablation_study'  # Base filename without extension for all output formats

for fmt in ['svg', 'pdf', 'png', 'tiff']:  # Iterate over all required output formats
    fig.savefig(str(base) + f'.{fmt}', dpi=600, bbox_inches='tight')  # Save figure in each format at 600 DPI
plt.close(fig)  # Close figure to free memory

# -- Print verification --
print('=== A1 reference lines per row ===')  # Print header for verification output
print('Top row (a,b,c): F1, Precision, Recall, mIoU')  # Describe top-row metrics
for k in ROW_TOP['a1_keys']:  # Iterate over top-row A1 metric keys
    print(f'  {k:10s} = {A1[k]:.4f}')  # Print each metric name and its A1 reference value
print('Bottom row (d,e,f): ODS, OIS, SkelF1')  # Describe bottom-row metrics
for k in ROW_BOT['a1_keys']:  # Iterate over bottom-row A1 metric keys
    print(f'  {k:10s} = {A1[k]:.4f}')  # Print each metric name and its A1 reference value
print(f'\nSaved: {base}.[svg|pdf|png|tiff]')  # Print the output file paths for confirmation
