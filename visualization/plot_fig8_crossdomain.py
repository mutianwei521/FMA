"""
Figure 8: Cross-Domain Generalization

Paper reference:
  - Fig. 8 in main text: "Cross-domain generalization"
  - Table 2: Cross-domain F1 scores
  - Section "Cross-domain generalization" (Results)
  - source_data/crossdomain_raw_data.json

Layout: 4-panel Nature Communications figure
  (a) F1 by domain (metal vs asphalt, background-shaded)
  (b) Heatmap (methods x datasets, purple gradient)
  (c) Per-dataset grouped bars
  (d) Cross-seed stability bars (mean +/- s.d.)

Domains tested:
  - Metal: Magnetic Tile, KolektorSDD2
  - Asphalt: EdmCrack600, GAPs384

Key finding: FMA-ViT generalizes to metal (F1: 0.82-0.89) and asphalt
(F1: 0.75-0.86) without any domain adaptation, outperforming baselines.

Output: figures/fig8_crossdomain.[svg|pdf|png|tiff] at 600 DPI

Usage: python visualization/plot_fig8_crossdomain.py
"""
import os  # Filesystem path utilities for joining and resolving paths
import matplotlib  # Core matplotlib library for plotting configuration
matplotlib.use('Agg')  # Use non-interactive Agg backend for headless rendering
import matplotlib.pyplot as plt  # Pyplot interface for figure and subplot creation
import numpy as np  # Numerical array operations and math functions
from matplotlib.patches import Patch  # Patch element for building custom legend entries
from matplotlib.colors import LinearSegmentedColormap  # Builder for custom gradient colormaps
from matplotlib.lines import Line2D  # Line element for custom legend marker handles
import json  # JSON file reader for loading raw experimental data

plt.rcParams.update({  # Set global matplotlib style parameters for Nature Communications
    'font.family': 'sans-serif',  # Use sans-serif font family throughout
    'font.sans-serif': ['Arial'],  # Prefer Arial as the sans-serif typeface
    'font.size': 7,  # Base font size in points
    'axes.linewidth': 0.5,  # Thin axis border line width
    'axes.labelsize': 7,  # Font size for axis labels
    'axes.titlesize': 8,  # Font size for subplot titles
    'axes.spines.right': False,  # Hide right spine by default for clean look
    'axes.spines.top': False,  # Hide top spine by default for clean look
    'xtick.major.width': 0.4,  # X-axis major tick stroke width
    'ytick.major.width': 0.4,  # Y-axis major tick stroke width
    'xtick.major.size': 2.5,  # X-axis major tick length in points
    'ytick.major.size': 2.5,  # Y-axis major tick length in points
    'xtick.labelsize': 6.5,  # X-axis tick label font size
    'ytick.labelsize': 6.5,  # Y-axis tick label font size
    'legend.fontsize': 5.5,  # Legend text font size
    'legend.frameon': False,  # No frame around legend box
    'figure.dpi': 300,  # Screen display resolution in dots per inch
    'savefig.dpi': 300,  # Default save resolution for raster formats
    'savefig.bbox': 'tight',  # Crop whitespace when saving figure
    'savefig.pad_inches': 0.05,  # Minimal padding around saved figure
    'pdf.fonttype': 42,  # Embed TrueType fonts in PDF for editability
    'svg.fonttype': 'none',  # Keep text as text in SVG (not as paths)
})  # End of rcParams update block

# -- Soft Nature palette --
C_CONCRETE = '#7B9FCC'  # Blue tone for concrete domain bars and labels
C_METAL    = '#6BADA6'  # Teal tone for metal domain bars and labels
C_ASPHALT  = '#E8A87C'  # Warm orange tone for asphalt domain bars and labels

BG_CONCRETE = '#EAF0F8'  # Light blue background shading band for concrete
BG_METAL    = '#E5F2EF'  # Light teal background shading band for metal
BG_ASPHALT  = '#FDF2EA'  # Light peach background shading band for asphalt

C_F1   = '#8B7CB5'  # Purple for F1 metric bars and legend
C_MIOU = '#5BA8A0'  # Teal for mIoU metric bars and legend
C_PREC = '#E8A87C'  # Orange for Precision metric bars and legend
C_REC  = '#D4756B'  # Coral for Recall metric bars and legend

HEATMAP_CMAP = LinearSegmentedColormap.from_list(  # Create custom purple gradient colormap for heatmap
    'soft_purple', ['#F8F4FA', '#D9C4E8', '#A882C4', '#7B52A0'])  # Four color stops from light to dark purple

# -- Data --
conc_f1 = 0.880; conc_f1_std = 0.035  # Concrete domain average F1 and its standard deviation

datasets = ['Magnetic Tile', 'KolektorSDD2', 'EdmCrack600', 'GAPs384']  # Cross-domain dataset names in display order
domains  = ['Metal', 'Metal', 'Asphalt', 'Asphalt']  # Material domain label for each dataset

f1_m   = [0.888, 0.817, 0.856, 0.749]  # Mean F1 scores for each cross-domain dataset
f1_s   = [0.006, 0.004, 0.003, 0.001]  # F1 standard deviations across seeds
miou_m = [0.907, 0.861, 0.883, 0.809]  # Mean mIoU scores for each dataset
miou_s = [0.004, 0.003, 0.002, 0.002]  # mIoU standard deviations across seeds
prec_m = [0.947, 0.862, 0.890, 0.741]  # Mean Precision scores for each dataset
prec_s = [0.008, 0.011, 0.008, 0.006]  # Precision standard deviations across seeds
rec_m  = [0.847, 0.815, 0.851, 0.796]  # Mean Recall scores for each dataset
rec_s  = [0.012, 0.007, 0.006, 0.004]  # Recall standard deviations across seeds
ods_m  = [0.905, 0.850, 0.859, 0.759]  # Mean ODS scores for each dataset
ods_s  = [0.007, 0.009, 0.005, 0.003]  # ODS standard deviations across seeds
ois_m  = [0.905, 0.843, 0.874, 0.776]  # Mean OIS scores for each dataset
ois_s  = [0.006, 0.006, 0.004, 0.002]  # OIS standard deviations across seeds

# -- Load per-seed raw data for individual data points --
with open(os.path.join(os.path.dirname(__file__), '..', 'source_data', 'crossdomain_raw_data.json')) as _f:  # Open cross-domain raw data JSON file
    _raw = json.load(_f)  # Parse JSON into a Python dict
_DS_MAP = {'MagneticTile':'Magnetic Tile', 'KolektorSDD2':'KolektorSDD2',  # Map JSON dataset keys to display names
           'EdmCrack600':'EdmCrack600', 'GAPs384':'GAPs384'}  # Continuation of dataset key mapping
_METRIC_MAP = {'F1':'dice_relaxed','mIoU':'miou_relaxed',  # Map display metric names to JSON metric keys
               'Precision':'precision_relaxed','Recall':'recall_relaxed',  # Precision and Recall key mappings
               'ODS':'ods_relaxed','OIS':'ois_relaxed'}  # ODS and OIS key mappings
cross_pts = {}  # display_name -> metric_short -> [seed values]  # Dictionary for per-seed data points
for ds_key, ds_disp in _DS_MAP.items():  # Iterate over dataset key-to-display-name pairs
    cross_pts[ds_disp] = {}  # Initialize storage for this dataset
    for m_short, m_key in _METRIC_MAP.items():  # Iterate over metric name-to-key pairs
        vals = [_raw['cross_domain'][ds_key][s][m_key]  # Collect metric values for each seed
                for s in sorted(_raw['cross_domain'][ds_key])]  # Sort seeds for consistent ordering
        cross_pts[ds_disp][m_short] = vals  # Store seed values for this dataset-metric pair
conc_ds_f1 = [np.mean([_raw['concrete_reference'][ds][s]['dice_relaxed']  # Compute per-dataset mean F1 for concrete reference
              for s in sorted(_raw['concrete_reference'][ds])])  # Average across seeds for each concrete dataset
              for ds in ['CFD','CRACK500','cracktree200','crack',  # List of concrete benchmark datasets
                         'DeepCrack','Eugen','Rissbilder','Volker']]  # Continuation of concrete dataset names
del _raw, _f  # Free memory by deleting raw data and file handle

# -- Figure --
fig = plt.figure(figsize=(7.08, 4.8))  # Create figure with Nature two-column width

ax_a = fig.add_axes([0.09, 0.57, 0.40, 0.37])  # Add panel (a) axes: F1 by domain bar chart
ax_b = fig.add_axes([0.59, 0.57, 0.34, 0.37])  # Add panel (b) axes: metric heatmap
ax_c = fig.add_axes([0.09, 0.08, 0.40, 0.38])  # Add panel (c) axes: per-dataset grouped bars
ax_d = fig.add_axes([0.59, 0.08, 0.39, 0.38])  # Add panel (d) axes: cross-seed stability bars

# ═══════════════════════════════════════════════
# Panel (a): F1 by domain -- background shading replaces brackets
# ═══════════════════════════════════════════════
all_labels = ['Concrete\n(8 avg.)', 'Magnetic\nTile', 'Kolekt.\nSDD2',  # X-axis labels for each bar
              'Edm\nCrack600', 'GAPs\n384']  # Continuation of x-axis labels
all_f1 = [conc_f1] + f1_m  # Combine concrete average with cross-domain F1 values
all_f1_std = [conc_f1_std] + f1_s  # Combine concrete SD with cross-domain SDs
all_colors = [C_CONCRETE, C_METAL, C_METAL, C_ASPHALT, C_ASPHALT]  # Bar colors by domain

x = np.arange(5)  # X-positions for the five bars
ylim_a = (0.58, 0.96)  # Y-axis limits for panel (a)

ax_a.axvspan(-0.45, 0.45, color=BG_CONCRETE, zorder=0)  # Draw light blue background band for concrete domain
ax_a.axvspan(0.55, 2.45, color=BG_METAL, zorder=0)  # Draw light teal background band for metal domain
ax_a.axvspan(2.55, 4.45, color=BG_ASPHALT, zorder=0)  # Draw light peach background band for asphalt domain

bars = ax_a.bar(x, all_f1, width=0.6, color=all_colors, alpha=0.85,  # Draw F1 bars for all five groups
                edgecolor='white', linewidth=0.5, zorder=2)  # White edges with thin lines
ax_a.errorbar(x, all_f1, yerr=all_f1_std, fmt='none',  # Add error bars showing standard deviation
              ecolor='#555', elinewidth=0.5, capsize=3, capthick=0.4, zorder=6)  # Grey error bars with caps

# Per-dataset / per-seed data points
_a_pts = [conc_ds_f1] + [cross_pts[d]['F1'] for d in datasets]  # Combine concrete per-dataset and cross-domain per-seed points
for i in range(5):  # Iterate over each bar position
    pts = _a_pts[i]  # Get the individual data points for this bar
    jit = np.linspace(-0.6 * 0.25, 0.6 * 0.25, len(pts))  # Create horizontal jitter offsets
    ax_a.scatter(x[i] + jit, pts, s=8, color=all_colors[i],  # Plot jittered individual data points
                 edgecolors='white', linewidths=0.3,  # White edges for visibility
                 alpha=0.65, zorder=5)  # Semi-transparent, above bars

for i in range(5):  # Iterate over bars to add value labels
    ax_a.text(x[i], all_f1[i] + all_f1_std[i] + 0.004,  # Position text above error bar cap
              f'{all_f1[i]:.3f}', ha='center', va='bottom',  # Center-aligned, 3 decimal places
              fontsize=6, fontweight='bold', color=all_colors[i])  # Bold colored text matching bar

ax_a.axhline(y=conc_f1, color=C_CONCRETE, linestyle='--',  # Draw horizontal reference line at concrete F1 average
             linewidth=0.5, alpha=0.35, zorder=1)  # Thin dashed line with low opacity
ax_a.text(4.5, conc_f1 + 0.004, 'Concrete F1 avg.', fontsize=4.5,  # Label the concrete reference line
          color=C_CONCRETE, alpha=0.7, va='bottom', ha='right')  # Right-aligned semi-transparent text

# Domain labels inside background bands (top)
ax_a.text(0, 0.953, 'Concrete', ha='center', va='top',  # Place "Concrete" domain label at top of blue band
          fontsize=5.5, fontweight='bold', color=C_CONCRETE, alpha=0.8)  # Bold blue text
ax_a.text(1.5, 0.953, 'Metal', ha='center', va='top',  # Place "Metal" domain label at top of teal band
          fontsize=5.5, fontweight='bold', color=C_METAL, alpha=0.8)  # Bold teal text
ax_a.text(3.5, 0.953, 'Asphalt', ha='center', va='top',  # Place "Asphalt" domain label at top of peach band
          fontsize=5.5, fontweight='bold', color=C_ASPHALT, alpha=0.8)  # Bold orange text

ax_a.set_xticks(x)  # Set x-axis tick positions
ax_a.set_xticklabels(all_labels, fontsize=5.5)  # Apply multiline x-axis tick labels
ax_a.set_ylabel('F1 Score')  # Label y-axis
ax_a.set_ylim(*ylim_a)  # Apply y-axis limits
ax_a.set_xlim(-0.55, 4.55)  # Set x-axis range with padding
ax_a.set_title('F1 performance across material domains', fontweight='bold', pad=6)  # Set bold panel title

ax_a.text(-0.10, 1.13, 'a', transform=ax_a.transAxes,  # Place panel letter 'a' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# ═══════════════════════════════════════════════
# Panel (b): Heatmap -- soft purple gradient
# ═══════════════════════════════════════════════
ax_b.spines['top'].set_visible(True)  # Show top spine for heatmap border
ax_b.spines['right'].set_visible(True)  # Show right spine for heatmap border
ax_b.spines['top'].set_linewidth(0.3)  # Set thin top border width
ax_b.spines['right'].set_linewidth(0.3)  # Set thin right border width

metrics_data = np.array([f1_m, miou_m, prec_m, rec_m, ods_m, ois_m]).T  # Transpose metric arrays into (datasets x metrics) matrix
stds_data = np.array([f1_s, miou_s, prec_s, rec_s, ods_s, ois_s]).T  # Transpose SD arrays (same shape, for reference)
metrics_labels = ['F1', 'mIoU', 'Prec', 'Rec', 'ODS', 'OIS']  # Column labels for the heatmap
ds_short = ['Mag. Tile', 'Kolekt. SDD2', 'EdmCrack600', 'GAPs384']  # Abbreviated dataset names for row labels

im = ax_b.imshow(metrics_data, cmap=HEATMAP_CMAP, aspect='auto',  # Display the metric matrix as a color-coded heatmap
                 vmin=0.70, vmax=0.95)  # Set color scale range from 0.70 to 0.95

for i in range(4):  # Iterate over rows (datasets) of the heatmap
    for j in range(6):  # Iterate over columns (metrics) of the heatmap
        val = metrics_data[i, j]  # Get the metric value at this cell
        text_color = 'white' if val > 0.88 else '#333'  # Use white text on dark cells, dark text on light cells
        ax_b.text(j, i, f'{val:.3f}', ha='center', va='center',  # Place numeric value at center of cell
                  fontsize=5.5, color=text_color, fontweight='bold')  # Bold text with adaptive color

ax_b.set_xticks(np.arange(6))  # Set x-axis ticks for each metric column
ax_b.set_xticklabels(metrics_labels, fontsize=6)  # Label columns with metric names
ax_b.set_yticks(np.arange(4))  # Set y-axis ticks for each dataset row
ax_b.set_yticklabels(ds_short, fontsize=5.5)  # Label rows with abbreviated dataset names
ax_b.set_title('Per-dataset metric overview', fontweight='bold', pad=6)  # Set bold panel title

for i in range(4):  # Iterate over datasets to add domain color indicators
    c = C_METAL if domains[i] == 'Metal' else C_ASPHALT  # Choose color based on domain
    ax_b.plot(-0.65, i, 's', color=c, markersize=5, clip_on=False)  # Plot colored square marker left of row

cbar = plt.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04, shrink=0.85)  # Add colorbar to the right of heatmap
cbar.ax.tick_params(labelsize=5)  # Set colorbar tick label font size
cbar.set_label('Score', fontsize=6)  # Label colorbar axis
cbar.outline.set_linewidth(0.3)  # Set thin colorbar outline width

ax_b.text(-0.22, 1.13, 'b', transform=ax_b.transAxes,  # Place panel letter 'b' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# ═══════════════════════════════════════════════
# Panel (c): Per-dataset grouped bars -- soft palette
# ═══════════════════════════════════════════════
metric_colors = [C_F1, C_MIOU, C_PREC, C_REC]  # Colors for the four metrics in grouped bars
metric_names = ['F1', 'mIoU', 'Precision', 'Recall']  # Display names for the four metrics
all_m = [f1_m, miou_m, prec_m, rec_m]  # List of mean arrays, one per metric
all_s = [f1_s, miou_s, prec_s, rec_s]  # List of SD arrays, one per metric

x_ds = np.arange(4)  # X-positions for each of the four datasets
width = 0.18  # Width of each individual bar within a group

_c_metric_keys = ['F1','mIoU','Precision','Recall']  # Metric keys for cross_pts dictionary lookup
for k in range(4):  # Iterate over each metric index
    offset = (k - 1.5) * width  # Compute horizontal offset to center four bars in group
    ax_c.bar(x_ds + offset, all_m[k], width,  # Draw vertical bars for this metric across all datasets
             color=metric_colors[k], alpha=0.82,  # Apply metric-specific color with transparency
             edgecolor='white', linewidth=0.3,  # White edges between adjacent bars
             label=metric_names[k], zorder=3)  # Set label for legend and drawing order
    ax_c.errorbar(x_ds + offset, all_m[k], yerr=all_s[k], fmt='none',  # Add vertical error bars
                  ecolor='#333', elinewidth=0.5,  # Dark grey error bar lines
                  capsize=1.5, capthick=0.35, zorder=6)  # Small caps at error bar ends
    for di, ds_name in enumerate(datasets):  # Iterate over datasets to overlay per-seed data points
        if ds_name in cross_pts and _c_metric_keys[k] in cross_pts[ds_name]:  # Check if seed data exists
            pts = cross_pts[ds_name][_c_metric_keys[k]]  # Get per-seed values for this dataset-metric pair
            jit = np.linspace(-width * 0.25, width * 0.25, len(pts))  # Create horizontal jitter offsets
            ax_c.scatter(x_ds[di] + offset + jit, pts, s=6,  # Plot jittered individual seed values
                         color=metric_colors[k], edgecolors='white',  # Colored dots with white edges
                         linewidths=0.25, alpha=0.6, zorder=5)  # Semi-transparent, above bars

ax_c.set_xticks(x_ds)  # Set x-axis tick positions at dataset group centers
ax_c.set_xticklabels(datasets, fontsize=5.5, rotation=15, ha='right')  # Rotated dataset name labels
ax_c.set_ylabel('Score')  # Label y-axis
ax_c.set_ylim(0.68, 1.0)  # Set y-axis range to show all bar heights
ax_c.set_title('Per-dataset performance breakdown', fontweight='bold', pad=6)  # Set bold panel title
ax_c.legend(ncol=2, loc='upper right', fontsize=5, columnspacing=0.6,  # Place compact 2-column legend in upper right
            handlelength=0.8, handleheight=0.6, borderpad=0.3)  # Small handles with tight padding

ax_c.axhline(y=conc_f1, color=C_CONCRETE, linestyle='--',  # Draw horizontal reference line at concrete F1 average
             linewidth=0.5, alpha=0.4, zorder=0)  # Thin dashed line behind everything
ax_c.text(3.7, conc_f1 + 0.003, 'Concrete\nF1 avg.', fontsize=4.5,  # Label the concrete reference line
          color=C_CONCRETE, alpha=0.7, va='bottom', ha='right')  # Right-aligned semi-transparent text

ax_c.text(-0.10, 1.13, 'c', transform=ax_c.transAxes,  # Place panel letter 'c' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# ═══════════════════════════════════════════════
# Panel (d): Cross-seed stability -- soft palette
# ═══════════════════════════════════════════════
ds_labels_d = ['Magnetic\nTile', 'Kolekt.\nSDD2', 'Edm\nCrack600', 'GAPs\n384']  # Dataset labels with line breaks
std_metrics = [  # List of (metric_name, SD_values, color) tuples for stability bars
    ('F1',        f1_s,   C_F1),  # F1 standard deviations in purple
    ('mIoU',      miou_s, C_MIOU),  # mIoU standard deviations in teal
    ('Precision',  prec_s, C_PREC),  # Precision standard deviations in orange
    ('Recall',    rec_s,  C_REC),  # Recall standard deviations in coral
]  # End of std_metrics list

x_std = np.arange(4)  # X-positions for each of the four datasets
width_s = 0.18  # Width of each individual stability bar

for k, (name, vals, c) in enumerate(std_metrics):  # Iterate over metrics with their SD values and colors
    offset = (k - 1.5) * width_s  # Compute horizontal offset to center four bars in group
    ax_d.bar(x_std + offset, vals, width_s,  # Draw vertical bars showing standard deviation
             color=c, alpha=0.80,  # Apply metric color with transparency
             edgecolor='white', linewidth=0.3,  # White edges between bars
             label=name)  # Set label for legend entry

ax_d.set_xticks(x_std)  # Set x-axis tick positions at dataset centers
ax_d.set_xticklabels(ds_labels_d, fontsize=5.5)  # Apply multiline dataset labels
ax_d.set_ylabel('Standard Deviation')  # Label y-axis with SD description
ax_d.set_ylim(0, 0.016)  # Set y-axis range to fit all SD bars
ax_d.set_title('Cross-seed stability (3 seeds)', fontweight='bold', pad=6)  # Set bold panel title

ax_d.axhline(y=0.006, color='#888', linestyle='--', linewidth=0.4, alpha=0.5)  # Draw reference line at SD = 0.006
ax_d.text(3.55, 0.0063, 's.d. = 0.006', fontsize=4.5, color='#888',  # Label the reference line
          va='bottom', ha='right')  # Right-aligned grey text

max_std = max(max(s) for _, s, _ in std_metrics)  # Find the maximum SD value across all metrics
ax_d.annotate(f'Max s.d. = {max_std:.3f}', xy=(0.05, 0.92),  # Annotate maximum SD value in upper-left area
              xycoords='axes fraction', fontsize=5.5,  # Position in axes fraction coordinates
              color='#555', fontstyle='italic')  # Grey italic text

ax_d.legend(ncol=2, loc='upper right', fontsize=4.5,  # Place compact 2-column legend in upper right
            handlelength=0.8, handleheight=0.6, columnspacing=0.5,  # Small handles with tight spacing
            borderpad=0.3)  # Tight padding around legend

ax_d.text(-0.10, 1.13, 'd', transform=ax_d.transAxes,  # Place panel letter 'd' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# -- Save --
out_dir = os.path.join(os.path.dirname(__file__), '..', 'figures')  # Construct output directory path relative to script
os.makedirs(out_dir, exist_ok=True)  # Create output directory if it does not exist
base = os.path.join(out_dir, 'fig8_crossdomain')  # Base filename without extension
fig.savefig(base + '.png', dpi=600, bbox_inches='tight')  # Save as high-resolution PNG
fig.savefig(base + '.pdf', bbox_inches='tight')  # Save as vector PDF
fig.savefig(base + '.svg', bbox_inches='tight')  # Save as vector SVG
fig.savefig(base + '.tiff', dpi=600, bbox_inches='tight')  # Save as high-resolution TIFF
print(f'Fig. 8 saved to {out_dir}.')  # Print confirmation with output directory path
