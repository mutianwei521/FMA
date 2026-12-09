"""
Figure 6: Comparison with Existing Methods

Paper reference:
  - Fig. 6 in main text: "Comparison with existing methods"
  - Table 1: Main quantitative results
  - Section "Comparison with existing methods" (Results)
  - source_data/comparison_raw_data.json

Layout: 4-panel Nature Communications figure
  (a) F1 scores by method (horizontal bar chart, grouped by paradigm)
  (b) Multi-metric grouped bars (F1, mIoU, ODS, OIS per method)
  (c) Parameter efficiency scatter (params vs F1, bubble = FPS)
  (d) Cross-dataset variability (per-dataset F1 for all methods)

Paradigm color coding:
  - CNN-based (U-Net, DeepLabV3+)
  - Transformer-based (SegFormer, Swin-UNet, EfficientViT)
  - Crack-specific (CrackFormer-II, SFIAN, DTrC-Net)
  - Foundation/SSM (SAM-Adapter, VM-UNet)
  - Ours (FMA-ViT)

Key finding: FMA-ViT achieves F1=0.880, outperforming the best baseline
by 17.0 pp while using only 6.47M parameters.

Output: figures/fig6_comparison.[svg|pdf|png|tiff] at 600 DPI

Usage: python visualization/plot_fig6_comparison.py
"""
import os  # OS path utilities for file and directory operations
import matplotlib  # Core matplotlib plotting library
matplotlib.use('Agg')  # Use non-interactive Agg backend for rendering without display
import matplotlib.pyplot as plt  # Pyplot interface for figure and subplot creation
import numpy as np  # Numerical array operations and math functions
from matplotlib.patches import Patch  # Colored patch element for custom legend entries
from matplotlib.colors import to_rgb  # Convert hex color string to RGB tuple
from matplotlib.lines import Line2D  # Line object for custom legend marker handles
import json  # JSON file parsing module for loading raw data

def darken(hex_color, factor=0.55):  # Helper function to produce a darker shade of a given color
    r, g, b = to_rgb(hex_color)  # Convert hex color string to (r, g, b) floats in [0,1]
    return (r * factor, g * factor, b * factor)  # Scale each RGB channel down by factor to darken

plt.rcParams.update({  # Apply Nature Communications figure style globally
    'font.family': 'sans-serif',  # Use sans-serif font family throughout
    'font.sans-serif': ['Arial'],  # Prefer Arial as the sans-serif typeface
    'font.size': 7,  # Default font size in points
    'axes.linewidth': 0.5,  # Thin axis border line width
    'axes.labelsize': 7,  # Font size for axis labels
    'axes.titlesize': 8,  # Font size for subplot titles
    'axes.spines.right': False,  # Hide right spine for cleaner look
    'axes.spines.top': False,  # Hide top spine for cleaner look
    'xtick.major.width': 0.4,  # X-axis major tick stroke width
    'ytick.major.width': 0.4,  # Y-axis major tick stroke width
    'xtick.major.size': 2.5,  # X-axis major tick length in points
    'ytick.major.size': 2.5,  # Y-axis major tick length in points
    'xtick.labelsize': 6.5,  # X-axis tick label font size
    'ytick.labelsize': 6.5,  # Y-axis tick label font size
    'legend.fontsize': 5.5,  # Legend text font size
    'legend.frameon': False,  # No border frame around legend
    'figure.dpi': 300,  # Display resolution in dots per inch
    'savefig.dpi': 300,  # Default save resolution
    'savefig.bbox': 'tight',  # Crop whitespace when saving figure
    'savefig.pad_inches': 0.05,  # Minimal padding around saved figure
    'pdf.fonttype': 42,  # Embed TrueType fonts in PDF for editability
    'svg.fonttype': 'none',  # Keep text as text in SVG (not paths)
})  # End of rcParams configuration block

# -- Soft palette aligned with Fig. 8 --
PAL = {  # Color palette dictionary for method categories
    'ours':     '#D4756B',  # Warm coral for FMA-ViT (our proposed model)
    'cnn':      '#7B9FCC',  # Soft blue for CNN-based methods
    'cnn_l':    '#9BB8D9',  # Lighter blue variant for second CNN method
    'trans':    '#8B7CB5',  # Soft purple for Transformer methods
    'trans_m':  '#A898C8',  # Medium purple variant for second Transformer
    'trans_l':  '#BFB3D6',  # Light purple variant for third Transformer
    'domain':   '#6BADA6',  # Soft teal for domain-specific methods
    'domain_m': '#8CC4BD',  # Medium teal variant for second domain-specific method
    'domain_l': '#4D9590',  # Darker teal variant for third domain-specific method
    'found':    '#E8A87C',  # Warm orange for foundation models
    'ssm':      '#95C8B8',  # Sage green for state-space models
}  # End of palette definition

# -- Data (unchanged) --
methods_raw = [  # List of method names in display order
    'FMA-ViT (Ours)', 'CrackFormer-II', 'DTrC-Net', 'SFIAN',  # Our model and domain-specific methods
    'DeepLabV3+', 'U-Net', 'Swin-UNet', 'VM-UNet', 'SAM',  # CNN, transformer, state-space, and foundation models
    'SegFormer', 'EfficientViT',  # Additional transformer-based methods
]  # End of methods list
params = [6.5, 18.1, 35.2, 23.8, 26.7, 24.4, 27.2, 3.0, 6.7, 13.7, 5.0]  # Number of parameters (millions) per method
f1_mean = [0.880, 0.710, 0.708, 0.709, 0.707, 0.705, 0.679, 0.677, 0.669, 0.667, 0.521]  # Cross-dataset mean F1 scores
f1_std  = [0.035, 0.043, 0.042, 0.040, 0.040, 0.039, 0.053, 0.056, 0.068, 0.080, 0.163]  # Cross-dataset F1 standard deviations
miou_mean = [0.892, 0.767, 0.765, 0.766, 0.765, 0.764, 0.748, 0.747, 0.742, 0.744, 0.644]  # Cross-dataset mean mIoU scores
miou_std  = [0.024, 0.028, 0.027, 0.026, 0.026, 0.025, 0.033, 0.034, 0.041, 0.043, 0.122]  # Cross-dataset mIoU standard deviations
ods_mean = [0.891, 0.722, 0.719, 0.720, 0.719, 0.718, 0.689, 0.701, 0.695, 0.686, 0.603]  # Cross-dataset mean ODS scores
ods_std  = [0.040, 0.054, 0.050, 0.049, 0.047, 0.047, 0.064, 0.054, 0.066, 0.075, 0.178]  # Cross-dataset ODS standard deviations
ois_mean = [0.899, 0.719, 0.715, 0.717, 0.718, 0.717, 0.687, 0.701, 0.692, 0.680, 0.601]  # Cross-dataset mean OIS scores
ois_std  = [0.035, 0.046, 0.045, 0.044, 0.042, 0.041, 0.056, 0.046, 0.056, 0.076, 0.172]  # Cross-dataset OIS standard deviations

paradigm_map = {  # Map each method to its paradigm category and assigned color
    'FMA-ViT (Ours)': ('FMA-ViT (Ours)', PAL['ours']),  # Our model uses coral color
    'CrackFormer-II': ('Domain-specific', PAL['domain']),  # CrackFormer-II is domain-specific (teal)
    'DTrC-Net':       ('Domain-specific', PAL['domain_m']),  # DTrC-Net is domain-specific (medium teal)
    'SFIAN':          ('Domain-specific', PAL['domain_l']),  # SFIAN is domain-specific (dark teal)
    'DeepLabV3+':     ('CNN-based',       PAL['cnn']),  # DeepLabV3+ is CNN-based (blue)
    'U-Net':          ('CNN-based',       PAL['cnn_l']),  # U-Net is CNN-based (light blue)
    'Swin-UNet':      ('Transformer',     PAL['trans']),  # Swin-UNet is Transformer (purple)
    'SegFormer':      ('Transformer',     PAL['trans_m']),  # SegFormer is Transformer (medium purple)
    'EfficientViT':   ('Transformer',     PAL['trans_l']),  # EfficientViT is Transformer (light purple)
    'SAM':            ('Foundation',      PAL['found']),  # SAM is a foundation model (orange)
    'VM-UNet':        ('State-space',     PAL['ssm']),  # VM-UNet is state-space model (sage green)
}  # End of paradigm mapping
colors = [paradigm_map[m][1] for m in methods_raw]  # Build ordered list of colors matching methods_raw order

# -- Load per-dataset data points (Nature requirement) --
with open(os.path.join(os.path.dirname(__file__), '..', 'source_data', 'comparison_raw_data.json')) as _f:  # Open comparison results JSON file
    _raw = json.load(_f)  # Parse JSON into a Python dict
_DATASETS = ['CFD','CRACK500','cracktree200','crack',  # List of benchmark dataset names
             'DeepCrack','Eugen','Rissbilder','Volker']  # Continuation of dataset names
_MK = ['dice','miou','ods','ois']  # Metric keys used in the JSON data
_MMAP = {m: m for m in methods_raw}  # Initialize method name mapping as identity
_MMAP['FMA-ViT (Ours)'] = 'FMA-ViT'  # Override display name to match JSON key for our model
per_ds = {}  # Dictionary to store per-dataset metric values for each method
for m_disp in methods_raw:  # Iterate over method display names
    m_json = _MMAP[m_disp]  # Get the corresponding JSON key for this method
    if m_json not in _raw:  # Skip if method not found in raw data
        continue  # Move to next method
    md = _raw[m_json]  # Retrieve raw data dict for this method
    per_ds[m_disp] = {}  # Initialize per-dataset storage for this method
    for mk in _MK:  # Iterate over each metric key
        ds_means = []  # Accumulator for per-dataset mean values
        for ds in _DATASETS:  # Loop through each dataset
            if ds in md:  # Check if dataset exists for this method
                sv = [md[ds][s][mk] for s in md[ds] if mk in md[ds][s]]  # Collect metric values across seeds/runs
                ds_means.append(float(np.mean(sv)) if sv else float('nan'))  # Append mean or NaN if empty
            else:  # Dataset not available for this method
                ds_means.append(float('nan'))  # Append NaN as placeholder
        per_ds[m_disp][mk] = ds_means  # Store per-dataset values for this metric
del _raw, _f  # Free memory by deleting raw data and file handle

fig = plt.figure(figsize=(7.08, 5.4))  # Create figure with Nature two-column width and tall aspect ratio
ax_a = fig.add_axes([0.11, 0.57, 0.37, 0.38])  # Add panel (a) axes: horizontal bar chart of F1 scores
ax_b = fig.add_axes([0.59, 0.57, 0.39, 0.38])  # Add panel (b) axes: multi-metric grouped bar chart
ax_c = fig.add_axes([0.11, 0.05, 0.37, 0.36])  # Add panel (c) axes: parameter efficiency scatter plot
ax_d = fig.add_axes([0.59, 0.05, 0.39, 0.36])  # Add panel (d) axes: cross-dataset variability bar chart

n = len(methods_raw)  # Total number of methods being compared

# ═══════════════════════════════════════════════
# Panel (a): Horizontal bar -- Mean F1
# ═══════════════════════════════════════════════
y_pos = np.arange(n)[::-1]  # Create reversed y-positions so best method appears at top

for i in range(n):  # Iterate over each method to draw its horizontal bar
    alpha = 0.92 if i == 0 else 0.78  # Highlight our model (index 0) with higher opacity
    lw = 0.8 if i == 0 else 0.0  # Draw visible edge only for our model
    ec = '#555' if i == 0 else 'none'  # Dark grey edge for our model, no edge for others
    ax_a.barh(y_pos[i], f1_mean[i], height=0.58,  # Draw horizontal bar for this method's mean F1
              color=colors[i], alpha=alpha,  # Apply method-specific color and opacity
              edgecolor=ec, linewidth=lw, zorder=3)  # Set edge style and drawing order
    ax_a.errorbar(f1_mean[i], y_pos[i], xerr=f1_std[i],  # Add horizontal error bar showing F1 standard deviation
                  fmt='none', ecolor='#666', elinewidth=0.5,  # No marker, grey error lines
                  capsize=2, capthick=0.4, zorder=6)  # Small caps at error bar ends
    m_name = methods_raw[i]  # Get the current method name
    if m_name in per_ds and 'dice' in per_ds[m_name]:  # Check if per-dataset F1 data exists
        pts = [p for p in per_ds[m_name]['dice'] if not np.isnan(p)]  # Filter out NaN values
        jit = np.linspace(-0.58 * 0.25, 0.58 * 0.25, len(pts))  # Create vertical jitter offsets for scatter
        ax_a.scatter(pts, y_pos[i] + jit, s=6, color=colors[i],  # Plot individual dataset points as small dots
                     edgecolors='white', linewidths=0.3,  # White edges for visibility
                     alpha=0.65, zorder=5)  # Semi-transparent, above bars
    fw = 'bold' if i == 0 else 'normal'  # Bold font weight for our model
    right_edge = f1_mean[i] + f1_std[i]  # Initialize right edge as mean plus one SD
    if m_name in per_ds and 'dice' in per_ds[m_name]:  # Check for per-dataset data to extend right edge
        valid_pts = [p for p in per_ds[m_name]['dice'] if not np.isnan(p)]  # Get valid data points
        if valid_pts:  # If any valid points exist
            right_edge = max(right_edge, max(valid_pts))  # Extend right edge to rightmost point
    ax_a.text(right_edge + 0.012, y_pos[i],  # Place numeric label to the right of bar/points
              f'{f1_mean[i]:.3f}', va='center', ha='left',  # Show mean F1 with 3 decimal places
              fontsize=5.5, fontweight=fw, color=colors[i])  # Colored text matching the bar

ax_a.set_yticks(y_pos)  # Set y-axis tick positions for each method
ax_a.set_yticklabels(methods_raw, fontsize=6)  # Label y-axis with method names
ax_a.set_xlabel('F1 Score')  # Label x-axis
ax_a.set_xlim(0.10, 1.02)  # Set x-axis range to accommodate all bars and labels
ax_a.axvline(x=f1_mean[0], color=PAL['ours'], linestyle=':', linewidth=0.5,  # Draw vertical reference line at our model's F1
             alpha=0.35, zorder=0)  # Low opacity, behind all other elements
ax_a.set_title('Mean F1 across eight benchmarks', fontweight='bold', pad=6)  # Set bold panel title

ax_a.text(-0.16, 1.05, 'a', transform=ax_a.transAxes,  # Place panel letter 'a' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# ═══════════════════════════════════════════════
# Panel (b): Multi-metric grouped bars (top 6)
# ═══════════════════════════════════════════════
top_idx = [0, 1, 3, 4, 5, 6]  # Indices of top-6 methods to display in grouped bars
metrics_names = ['F1', 'mIoU', 'ODS', 'OIS']  # Names of the four metrics shown
all_means = [f1_mean, miou_mean, ods_mean, ois_mean]  # List of mean arrays, one per metric
all_stds = [f1_std, miou_std, ods_std, ois_std]  # List of SD arrays, one per metric

x_group = np.arange(4)  # X-positions for the four metric groups
n_m = len(top_idx)  # Number of methods in the top-6 selection
width = 0.11  # Width of each individual bar within a group

for k, idx in enumerate(top_idx):  # Iterate over top-6 methods with their position index
    offset = (k - n_m / 2 + 0.5) * width  # Compute horizontal offset to center bars in group
    vals = [all_means[m][idx] for m in range(4)]  # Gather this method's mean across all four metrics
    errs = [all_stds[m][idx] for m in range(4)]  # Gather this method's SD across all four metrics
    c = colors[idx]  # Get the color assigned to this method
    alpha = 0.92 if idx == 0 else 0.72  # Highlight our model with higher opacity
    ec = '#555' if idx == 0 else 'white'  # Dark edge for our model, white for others
    lw = 0.7 if idx == 0 else 0.3  # Thicker edge for our model
    ax_b.bar(x_group + offset, vals, width,  # Draw vertical bars for this method across all metrics
             color=c, alpha=alpha,  # Apply color and transparency
             edgecolor=ec, linewidth=lw, zorder=3)  # Set edge style and drawing order
    ax_b.errorbar(x_group + offset, vals, yerr=errs, fmt='none',  # Add vertical error bars
                  ecolor='#333', elinewidth=0.5,  # Dark grey error lines
                  capsize=1.2, capthick=0.35, zorder=6)  # Small caps at error bar ends
    m_name = methods_raw[idx]  # Get the method name for data point lookup
    if m_name in per_ds:  # Check if per-dataset data exists for this method
        for m_i in range(4):  # Iterate over each metric index
            mk = _MK[m_i]  # Get the metric key for JSON lookup
            if mk in per_ds[m_name]:  # Check if this metric has data
                pts = [p for p in per_ds[m_name][mk] if not np.isnan(p)]  # Filter valid data points
                jit = np.linspace(-width * 0.25, width * 0.25, len(pts))  # Create horizontal jitter
                ax_b.scatter(x_group[m_i] + offset + jit, pts, s=5,  # Overlay individual dataset points
                             color=c, edgecolors='white', linewidths=0.25,  # Colored dots with white edges
                             alpha=0.6, zorder=5)  # Semi-transparent, above bars

ax_b.set_xticks(x_group)  # Set x-axis tick positions at metric group centers
ax_b.set_xticklabels(metrics_names, fontsize=7)  # Label x-axis with metric names
ax_b.set_ylabel('Score')  # Label y-axis as "Score"
ax_b.set_ylim(0.52, 0.97)  # Set y-axis range to show all bars with margin
ax_b.set_title('Multi-metric comparison (top 6)', fontweight='bold', pad=6)  # Set bold panel title
b_handles = [  # Build legend handles for each of the top-6 methods
    Patch(facecolor=colors[idx], alpha=0.85, label=methods_raw[idx])  # Colored patch for each method
    for idx in top_idx  # One handle per top-6 method
]  # End of method handles list
b_handles.append(Line2D([], [], marker='o', color='grey', markersize=2.5,  # Add per-dataset scatter legend entry
                        linestyle='none', alpha=0.6, label='Per-dataset'))  # Grey dot marker with label
ax_b.legend(handles=b_handles, loc='upper center',  # Place legend centered below the panel
            bbox_to_anchor=(0.5, -0.11),  # Anchor below the axes
            ncol=4, fontsize=5.5, frameon=False,  # Four columns, no frame
            handlelength=1.0, handleheight=0.7,  # Compact handle dimensions
            columnspacing=0.8, labelspacing=0.3)  # Tight spacing between columns and rows
ax_b.text(-0.08, 1.05, 'b', transform=ax_b.transAxes,  # Place panel letter 'b' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# ═══════════════════════════════════════════════
# Panel (c): Parameter efficiency scatter
# ═══════════════════════════════════════════════
for i in range(n):  # Iterate over all methods for the scatter plot
    m_name = methods_raw[i]  # Get the current method name
    if m_name in per_ds and 'dice' in per_ds[m_name]:  # Check if per-dataset F1 data is available
        pts = [p for p in per_ds[m_name]['dice'] if not np.isnan(p)]  # Filter valid per-dataset F1 values
        jit = np.linspace(-0.6, 0.6, len(pts))  # Create horizontal jitter around parameter count
        ax_c.scatter([params[i] + j for j in jit], pts, s=4,  # Plot jittered individual data points
                     color=colors[i], alpha=0.4, zorder=3,  # Low opacity colored dots
                     edgecolors='none')  # No edge color for background dots
    marker = '*' if i == 0 else 'o'  # Star marker for our model, circle for others
    ms = 160 if i == 0 else 40  # Larger marker size for our model
    zorder = 10 if i == 0 else 5  # Our model drawn on top of all others
    ec = '#555' if i == 0 else 'white'  # Dark edge for our model, white for others
    ax_c.scatter(params[i], f1_mean[i], c=colors[i], s=ms, marker=marker,  # Plot main scatter point for this method
                 edgecolors=ec, linewidths=0.6, zorder=zorder, alpha=0.9)  # High opacity with edge
    ax_c.errorbar(params[i], f1_mean[i], yerr=f1_std[i],  # Add vertical error bar for F1 variability
                  fmt='none', ecolor=colors[i], elinewidth=0.4,  # Colored error bar matching method
                  capsize=1.5, capthick=0.35, alpha=0.5, zorder=4)  # Semi-transparent caps

label_cfg = [  # Configuration for method label positions: (index, (x,y) text position, alignment, use_arrow)
    (0,  (12.5, 0.905), 'left',  True),  # FMA-ViT label position with arrow
    (1,  (7,    0.77),  'left',  True),  # CrackFormer-II label with arrow
    (2,  (37,   0.665), 'left',  True),  # DTrC-Net label with arrow
    (3,  (21,   0.77),  'left',  True),  # SFIAN label with arrow
    (4,  (29,   0.76),  'left',  True),  # DeepLabV3+ label with arrow
    (5,  (19,   0.675), 'left',  True),  # U-Net label with arrow
    (6,  (29,   0.64),  'left',  True),  # Swin-UNet label with arrow
    (7,  (4.5,  0.695), 'left',  False),  # VM-UNet label without arrow (close enough)
    (8,  (8.5,  0.647), 'left',  False),  # SAM label without arrow
    (9,  (15,   0.647), 'left',  True),  # SegFormer label with arrow
    (10, (7.0,  0.50),  'left',  False),  # EfficientViT label without arrow
]  # End of label configuration list

for idx, text_xy, ha, use_arrow in label_cfg:  # Iterate over label configurations to annotate each method
    fw = 'bold' if idx == 0 else 'normal'  # Bold font for our model's label
    fs = 5.5 if idx == 0 else 4.8  # Slightly larger font for our model
    tc = darken(colors[idx], 0.6)  # Darken the method color for better text readability
    if use_arrow:  # If an arrow connecting label to point is needed
        ax_c.annotate(methods_raw[idx],  # Annotate with method name
                      xy=(params[idx], f1_mean[idx]),  # Arrow points to the scatter marker
                      xytext=text_xy,  # Place text at configured position
                      fontsize=fs, color=tc, fontweight=fw, ha=ha,  # Apply font styling
                      arrowprops=dict(arrowstyle='-', color='#999',  # Thin grey connecting line
                                      lw=0.35, shrinkA=1, shrinkB=3))  # Slight shrinkage at both ends
    else:  # No arrow needed for labels close to their markers
        ax_c.text(text_xy[0], text_xy[1], methods_raw[idx],  # Place text directly at position
                  fontsize=fs, color=tc, fontweight=fw, ha=ha)  # Apply font styling without arrow

ax_c.annotate('', xy=(7.5, 0.880), xytext=(20, 0.84),  # Draw annotation arrow pointing to our model
              arrowprops=dict(arrowstyle='->', color=darken(PAL['ours'], 0.7),  # Darkened coral arrow
                              lw=0.8, ls='--'))  # Dashed arrow line style
ax_c.text(20.5, 0.845, 'Best\ntrade-off', fontsize=4.5, color=darken(PAL['ours'], 0.7),  # Add "Best trade-off" label
          fontstyle='italic', ha='left', va='bottom', linespacing=0.85)  # Italic text with tight line spacing

ax_c.set_xlabel('Parameters (M)')  # Label x-axis with parameter count in millions
ax_c.set_ylabel('F1 Score')  # Label y-axis with F1 score
ax_c.set_title('Parameter efficiency', fontweight='bold', pad=6)  # Set bold panel title
ax_c.set_xlim(-2, 42)  # Set x-axis range to cover all parameter counts
ax_c.set_ylim(0.10, 0.96)  # Set y-axis range to show all F1 values
ax_c.text(-0.10, 1.07, 'c', transform=ax_c.transAxes,  # Place panel letter 'c' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# ═══════════════════════════════════════════════
# Panel (d): Cross-dataset variability
# ═══════════════════════════════════════════════
sorted_idx = sorted(range(n), key=lambda i: f1_std[i])  # Sort method indices by F1 standard deviation ascending
y_pos_d = np.arange(n)  # Create y-positions for each method bar

for k, i in enumerate(sorted_idx):  # Iterate over methods in sorted order
    alpha = 0.92 if i == 0 else 0.72  # Highlight our model with higher opacity
    ec = '#555' if i == 0 else 'white'  # Dark edge for our model
    lw = 0.7 if i == 0 else 0.3  # Thicker edge for our model
    ax_d.barh(y_pos_d[k], f1_std[i], height=0.6,  # Draw horizontal bar showing F1 standard deviation
              color=colors[i], alpha=alpha,  # Apply method color and transparency
              edgecolor=ec, linewidth=lw)  # Set edge style
    fw = 'bold' if i == 0 else 'normal'  # Bold font for our model's label
    ax_d.text(f1_std[i] + 0.002, y_pos_d[k],  # Place numeric label right of the bar
              f'{f1_std[i]:.3f}', va='center', fontsize=5.5,  # Show SD with 3 decimal places
              color=colors[i], fontweight=fw)  # Colored text matching bar

ax_d.set_yticks(y_pos_d)  # Set y-axis tick positions for each method
ax_d.set_yticklabels([methods_raw[i] for i in sorted_idx], fontsize=5.5)  # Label y-axis with sorted method names
ax_d.set_xlabel('F1 Standard Deviation')  # Label x-axis with SD description
ax_d.set_title('Cross-dataset variability', fontweight='bold', pad=6)  # Set bold panel title
ax_d.set_xlim(0, 0.20)  # Set x-axis range to accommodate all SD values

fma_idx_in_sorted = [k for k, i in enumerate(sorted_idx) if i == 0][0]  # Find our model's position in the sorted order
ax_d.annotate('Lowest\nvariability',  # Add annotation highlighting our model's low variability
              xy=(0.058, fma_idx_in_sorted),  # Arrow points near our model's bar end
              xytext=(0.10, fma_idx_in_sorted + 2.0),  # Place text above and to the right
              fontsize=5, color=PAL['ours'], fontstyle='italic',  # Italic coral-colored text
              ha='left', va='bottom', linespacing=0.85,  # Left-aligned with tight line spacing
              arrowprops=dict(arrowstyle='->', color=PAL['ours'], lw=0.6))  # Coral arrow pointing to bar

ax_d.text(-0.08, 1.07, 'd', transform=ax_d.transAxes,  # Place panel letter 'd' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# -- Save --
out_dir = os.path.join(os.path.dirname(__file__), '..', 'figures')  # Construct output directory path relative to script
os.makedirs(out_dir, exist_ok=True)  # Create output directory if it does not exist
base = os.path.join(out_dir, 'fig6_comparison')  # Base filename without extension
fig.savefig(base + '.png', dpi=600, bbox_inches='tight')  # Save as high-resolution PNG
fig.savefig(base + '.pdf', bbox_inches='tight')  # Save as vector PDF
fig.savefig(base + '.svg', bbox_inches='tight')  # Save as vector SVG
fig.savefig(base + '.tiff', dpi=600, bbox_inches='tight')  # Save as high-resolution TIFF
print(f'Fig. 6 saved to {out_dir}.')  # Print confirmation with output directory path
