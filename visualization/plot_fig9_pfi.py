"""
Figure 9: Physics Fidelity Validation

Paper reference:
  - Fig. 9 in main text: "Physics fidelity validation"
  - Table 3: PFI scores under standard and degraded conditions
  - Section "Physics fidelity validation" (Results)
  - Eq. 18-19: PFI = d_annotation / d_physics

Layout: 4-panel Nature Communications figure
  (a) Connected dot plot (PFI standard vs degraded per method)
  (b) PFI > 1 percentage bar chart
  (c) Degradation ratio bars (PFI_degraded / PFI_standard)
  (d) 2D scatter with trend line (delta d_phys vs PFI)

Key finding: FMA-ViT achieves the highest PFI (1.281) under degraded
conditions, indicating its predictions are closer to physics ground
truth than human annotations even under noise, blur, and contrast loss.

Output: figures/fig9_pfi.[svg|pdf|png|tiff] at 600 DPI
"""
import matplotlib  # Import the core matplotlib library for plotting configuration
matplotlib.use('Agg')  # Use non-interactive Agg backend for headless rendering
import matplotlib.pyplot as plt  # Import pyplot interface for figure and subplot creation
import numpy as np  # Import numpy for numerical array operations
from matplotlib.lines import Line2D  # Import Line2D for custom legend marker handles

plt.rcParams.update({  # Apply global matplotlib style settings for Nature Communications
    'font.family': 'sans-serif',  # Use sans-serif font family throughout
    'font.sans-serif': ['Arial'],  # Prefer Arial as the sans-serif typeface
    'font.size': 7,  # Set default font size to 7 points
    'axes.linewidth': 0.5,  # Thin axis border line width
    'axes.labelsize': 7,  # Font size for axis labels
    'axes.titlesize': 8,  # Font size for subplot titles
    'axes.spines.right': False,  # Hide right spine for clean appearance
    'axes.spines.top': False,  # Hide top spine for clean appearance
    'xtick.major.width': 0.4,  # X-axis major tick stroke width
    'ytick.major.width': 0.4,  # Y-axis major tick stroke width
    'xtick.major.size': 2.5,  # X-axis major tick length in points
    'ytick.major.size': 2.5,  # Y-axis major tick length in points
    'xtick.labelsize': 6.5,  # X-axis tick label font size
    'ytick.labelsize': 6.5,  # Y-axis tick label font size
    'legend.fontsize': 5.5,  # Legend text font size
    'legend.frameon': False,  # No border frame around legend
    'figure.dpi': 300,  # Screen display resolution in dots per inch
    'savefig.dpi': 300,  # Default save resolution for raster formats
    'savefig.bbox': 'tight',  # Crop whitespace when saving figure
    'savefig.pad_inches': 0.05,  # Minimal padding around saved figure
    'pdf.fonttype': 42,  # Embed TrueType fonts in PDF for editability
    'svg.fonttype': 'none',  # Keep text as text in SVG (not as paths)
})  # End of rcParams configuration block

# -- Soft palette aligned with Fig. 8 --
PAL_OURS   = '#D4756B'  # Warm coral color for FMA-ViT (our proposed model)
PAL_CNN    = '#7B9FCC'  # Soft blue color for CNN-based models
PAL_FOUND  = '#E8A87C'  # Warm orange color for foundation models
PAL_DOMAIN = '#6BADA6'  # Soft teal color for domain-specific models
PAL_DOM_M  = '#8CC4BD'  # Lighter teal variant for additional domain models
PAL_DOM_L  = '#4D9590'  # Darker teal variant for additional domain models
PAL_TRANS  = '#8B7CB5'  # Soft purple color for transformer-based models

# Model order matches Table 3
models = ['FMA-ViT\n(Ours)', 'DeepLabV3+', 'SAM', 'DTrC-Net',  # Model names with our model first
          'SFIAN', 'Swin-UNet', 'CrackFormer-II']  # Continuation of model names list
pfi_std = [1.236, 1.249, 1.225, 1.225, 1.244, 1.208, 1.229]  # Median PFI under standard conditions per model
pfi_deg = [1.281, 1.272, 1.272, 1.239, 1.237, 1.172, 1.025]  # Median PFI under degraded conditions per model
pfi_gt1 = [95.7, 94.8, 92.0, 90.9, 91.5, 86.5, 74.1]  # Percentage of PFI > 1 detections under degraded conditions
delta_d = [14.5, 23.4, 14.0, 24.1, 25.9, 26.4, 81.3]  # Physics-distance degradation ratio per model

model_colors = [PAL_OURS, PAL_CNN, PAL_FOUND, PAL_DOM_M,  # Color assigned to each model in display order
                PAL_DOMAIN, PAL_TRANS, PAL_DOM_L]  # Continuation of model color assignments

# Robustness region colour (softer green aligned with Fig. 8 teal family)
ROBUST_FILL = '#D6ECE8'  # Light teal fill color for the robustness region shading
ROBUST_LINE = '#6BADA6'  # Teal line color for robustness region borders and labels

fig = plt.figure(figsize=(7.08, 5.0))  # Create figure with Nature two-column width

n = len(models)  # Total number of models being compared

# ═══════════════════════════════════════════════
# Panel (a): Paired PFI -- connected dot plot
# ═══════════════════════════════════════════════
ax_a = fig.add_axes([0.10, 0.58, 0.42, 0.38])  # Add panel (a) axes for the connected dot plot
y_pos = np.arange(n)[::-1]  # Create reversed y-positions so first model appears at top

for i in range(n):  # Iterate over each model to draw paired PFI dots
    c = model_colors[i]  # Get the color assigned to this model
    lw = 1.2 if i == 0 else 0.7  # Thicker connecting line for our model
    alpha = 1.0 if i == 0 else 0.75  # Full opacity for our model, reduced for others
    ax_a.plot([pfi_std[i], pfi_deg[i]], [y_pos[i], y_pos[i]],  # Draw horizontal line connecting standard and degraded PFI
              color=c, linewidth=lw, alpha=alpha, zorder=3)  # Apply color, width, opacity, and layer
    ax_a.scatter(pfi_std[i], y_pos[i], c='white', s=40, marker='o',  # Draw hollow circle for standard PFI value
                 edgecolors=c, linewidths=1.0, zorder=5, alpha=alpha)  # White fill with colored edge
    ms = 60 if i == 0 else 40  # Larger marker for our model
    ec_dot = '#555' if i == 0 else 'white'  # Dark edge for our model's filled dot
    ax_a.scatter(pfi_deg[i], y_pos[i], c=c, s=ms, marker='o',  # Draw filled circle for degraded PFI value
                 edgecolors=ec_dot, linewidths=0.5, zorder=5, alpha=alpha)  # Colored fill with edge
    fw = 'bold' if i == 0 else 'normal'  # Bold font for our model's labels
    fs = 5.5 if i == 0 else 5  # Slightly larger font for our model
    ax_a.text(min(pfi_std[i], pfi_deg[i]) - 0.015, y_pos[i],  # Place standard PFI label to the left of the lower value
              f'{pfi_std[i]:.3f}', ha='right', va='center',  # Right-aligned, vertically centered
              fontsize=fs, color='#777')  # Grey text for standard condition value
    ax_a.text(max(pfi_std[i], pfi_deg[i]) + 0.015, y_pos[i],  # Place degraded PFI label to the right of the higher value
              f'{pfi_deg[i]:.3f}', ha='left', va='center',  # Left-aligned, vertically centered
              fontsize=fs, color=c, fontweight=fw)  # Colored text matching model, bold for ours

ax_a.axvline(x=1.0, color='#bbb', linestyle=':', linewidth=0.5, alpha=0.5)  # Draw vertical reference line at PFI = 1
ax_a.text(1.003, n - 2, 'PFI = 1', fontsize=5, color='#aaa', rotation=90, va='top')  # Label the PFI = 1 reference line vertically

ax_a.set_yticks(y_pos)  # Set y-axis tick positions for each model
ax_a.set_yticklabels([m.replace('\n', ' ') for m in models], fontsize=6)  # Replace newlines in model names for tick labels
ax_a.set_xlabel('Median PFI')  # Label x-axis with PFI description
ax_a.set_xlim(0.97, 1.35)  # Set x-axis range to show all PFI values
ax_a.set_title('PFI under standard and degraded conditions', fontweight='bold', pad=8)  # Set bold panel title with padding

leg = [  # Build legend handles for standard vs. degraded markers
    Line2D([0], [0], marker='o', color='#888', markerfacecolor='white',  # Hollow circle for standard condition
           markeredgecolor='#888', markersize=5, linewidth=0, label='Standard'),  # Grey edge, labeled "Standard"
    Line2D([0], [0], marker='o', color='#888', markerfacecolor='#888',  # Filled circle for degraded condition
           markersize=5, linewidth=0, label='Degraded'),  # Grey fill, labeled "Degraded"
]  # End of legend handles list
ax_a.legend(handles=leg, loc='lower right', fontsize=5.5,  # Place legend in lower-right corner
            handlelength=0.5, borderpad=0.3)  # Compact handle length and padding
ax_a.text(-0.13, 1.06, 'a', transform=ax_a.transAxes,  # Place panel letter 'a' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# ═══════════════════════════════════════════════
# Panel (b): PFI > 1 percentage
# ═══════════════════════════════════════════════
ax_b = fig.add_axes([0.60, 0.58, 0.38, 0.38])  # Add panel (b) axes for PFI > 1 bar chart
sorted_idx = sorted(range(n), key=lambda i: pfi_gt1[i])  # Sort model indices by ascending PFI > 1 percentage

for k, i in enumerate(sorted_idx):  # Iterate over models in sorted order
    c = model_colors[i]  # Get the color for this model
    alpha = 0.92 if i == 0 else 0.72  # Highlight our model with higher opacity
    ec = '#555' if i == 0 else 'white'  # Dark edge for our model
    lw = 0.8 if i == 0 else 0.3  # Thicker edge for our model
    ax_b.barh(y_pos[n - 1 - k], pfi_gt1[i], height=0.6,  # Draw horizontal bar for PFI > 1 percentage
              color=c, alpha=alpha,  # Apply model color and transparency
              edgecolor=ec, linewidth=lw)  # Set edge style
    fw = 'bold' if i == 0 else 'normal'  # Bold font for our model's label
    ax_b.text(pfi_gt1[i] + 0.5, y_pos[n - 1 - k],  # Place percentage label to the right of bar
              f'{pfi_gt1[i]:.1f}%', va='center', fontsize=5.5,  # Show value with one decimal place and percent sign
              color=c, fontweight=fw)  # Colored text matching bar

ax_b.set_yticks(y_pos)  # Set y-axis tick positions for each model
ax_b.set_yticklabels([models[i].replace('\n', ' ') for i in sorted_idx[::-1]], fontsize=5.5)  # Label with sorted model names
ax_b.set_xlabel('PFI > 1 (%)')  # Label x-axis with PFI > 1 percentage description
ax_b.set_xlim(65, 103)  # Set x-axis range to accommodate all bars and labels
ax_b.set_title('Physics-aligned detections\n(degraded condition)', fontweight='bold', pad=4)  # Set two-line bold title

ax_b.axvline(x=90, color='#bbb', linestyle='--', linewidth=0.5, alpha=0.5)  # Draw reference line at 90% threshold
ax_b.text(90.5, -0.1, '90%', fontsize=4.5, color='#aaa', va='top')  # Label the 90% reference line

ax_b.text(-0.13, 1.06, 'b', transform=ax_b.transAxes,  # Place panel letter 'b' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# ═══════════════════════════════════════════════
# Panel (c): Delta d_phys (degradation ratio)
# ═══════════════════════════════════════════════
ax_c = fig.add_axes([0.10, 0.07, 0.42, 0.38])  # Add panel (c) axes for degradation ratio bar chart
sorted_idx_d = sorted(range(n), key=lambda i: delta_d[i])  # Sort model indices by ascending degradation ratio

for k, i in enumerate(sorted_idx_d):  # Iterate over models in sorted order
    c = model_colors[i]  # Get the color for this model
    alpha = 0.92 if i == 0 else 0.72  # Highlight our model with higher opacity
    ec = '#555' if i == 0 else 'white'  # Dark edge for our model
    lw = 0.8 if i == 0 else 0.3  # Thicker edge for our model
    ax_c.barh(y_pos[n - 1 - k], delta_d[i], height=0.6,  # Draw horizontal bar for degradation ratio
              color=c, alpha=alpha,  # Apply model color and transparency
              edgecolor=ec, linewidth=lw)  # Set edge style
    fw = 'bold' if i == 0 else 'normal'  # Bold font for our model's label
    ax_c.text(delta_d[i] + 1, y_pos[n - 1 - k],  # Place ratio label to the right of bar
              f'{delta_d[i]:.1f}x', va='center', fontsize=5.5,  # Show value with one decimal and multiplication sign
              color=c, fontweight=fw)  # Colored text matching bar

ax_c.set_yticks(y_pos)  # Set y-axis tick positions for each model
ax_c.set_yticklabels([models[i].replace('\n', ' ') for i in sorted_idx_d[::-1]], fontsize=5.5)  # Label with sorted model names
ax_c.set_xlabel(r'$\Delta d_{\mathrm{phys}}$ (degraded / standard)')  # Label x-axis with LaTeX delta d_phys notation
ax_c.set_title('Physics-distance degradation ratio\n(lower = more robust)', fontweight='bold', pad=4)  # Set two-line bold title
ax_c.set_xlim(0, 95)  # Set x-axis range to accommodate all bars

ax_c.axvline(x=20, color=ROBUST_LINE, linestyle=':', linewidth=0.5, alpha=0.35)  # Draw vertical line at robustness threshold of 20
ax_c.fill_betweenx([-0.5, n - 0.5], 0, 20, color=ROBUST_FILL, alpha=0.3, zorder=0)  # Shade the robust region from 0 to 20
ax_c.text(10, -0.6, 'Robust', fontsize=5, color=ROBUST_LINE, ha='center',  # Label the robust region below the bars
          fontstyle='italic', alpha=0.7)  # Italic teal text with reduced opacity

ax_c.text(-0.10, 1.07, 'c', transform=ax_c.transAxes,  # Place panel letter 'c' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# ═══════════════════════════════════════════════
# Panel (d): 2D scatter -- PFI vs robustness
# ═══════════════════════════════════════════════
ax_d = fig.add_axes([0.60, 0.07, 0.38, 0.38])  # Add panel (d) axes for 2D scatter plot

for i in range(n):  # Iterate over each model for the scatter plot
    marker = '*' if i == 0 else 'o'  # Star marker for our model, circle for others
    ms = 180 if i == 0 else 55  # Larger marker size for our model
    zorder = 10 if i == 0 else 5  # Draw our model on top of all others
    ec = '#555' if i == 0 else 'white'  # Dark edge for our model, white for others
    ax_d.scatter(delta_d[i], pfi_deg[i], c=model_colors[i],  # Plot scatter point at (delta_d, degraded_PFI)
                 s=ms, marker=marker, edgecolors=ec,  # Apply marker style and edge color
                 linewidths=0.6, zorder=zorder, alpha=0.9)  # Set edge width, layer, and opacity

label_offsets = {  # Dictionary of (dx, dy) offsets for each model's text label
    0: (2.5, 0.015),  # FMA-ViT label offset
    1: (2.0, -0.022),  # DeepLabV3+ label offset
    2: (-6.5, -0.025),  # SAM label offset (placed to the left)
    3: (2.0, 0.012),  # DTrC-Net label offset
    4: (2.0, -0.022),  # SFIAN label offset
    5: (2.0, 0.012),  # Swin-UNet label offset
    6: (-22, 0.012),  # CrackFormer-II label offset (far left to avoid overlap)
}  # End of label offset configuration

for i in range(n):  # Iterate over models to annotate each scatter point
    dx, dy = label_offsets[i]  # Get the x and y text offsets for this model
    m_label = models[i].replace('\n', ' ')  # Replace newlines in model name for single-line display
    fw = 'bold' if i == 0 else 'normal'  # Bold font for our model's label
    fs = 5.5 if i == 0 else 5  # Slightly larger font for our model
    ax_d.annotate(m_label, (delta_d[i], pfi_deg[i]),  # Annotate scatter point with model name
                  xytext=(delta_d[i]+dx, pfi_deg[i]+dy),  # Place text at offset position
                  fontsize=fs, color=model_colors[i], fontweight=fw)  # Apply font styling with model color

ax_d.fill([8, 22, 22, 8], [1.25, 1.25, 1.33, 1.33],  # Draw filled rectangle marking the ideal region
          color=ROBUST_FILL, alpha=0.4, zorder=1)  # Light teal fill with transparency
ax_d.text(15, 1.31, 'Ideal region', ha='center', fontsize=5,  # Label the ideal region rectangle
          color=ROBUST_LINE, alpha=0.8, fontstyle='italic')  # Italic teal text

coef = np.polyfit(delta_d, pfi_deg, 1)  # Fit a linear regression (degree 1) through the data points
x_fit = np.linspace(10, 85, 100)  # Generate 100 evenly spaced x-values for the trend line
y_fit = np.polyval(coef, x_fit)  # Evaluate the fitted polynomial at each x-value
ax_d.plot(x_fit, y_fit, '--', color='#bbb', linewidth=0.6, alpha=0.5, zorder=1)  # Draw dashed grey trend line
r_val = np.corrcoef(delta_d, pfi_deg)[0, 1]  # Compute Pearson correlation coefficient between delta_d and PFI_deg
ax_d.text(0.97, 0.04, f'r = {r_val:.2f}', transform=ax_d.transAxes,  # Display correlation coefficient in lower-right
          fontsize=5.5, ha='right', color='#999', fontstyle='italic')  # Right-aligned italic grey text

ax_d.set_xlabel(r'$\Delta d_{\mathrm{phys}}$ (lower = more robust)', fontsize=7)  # Label x-axis with LaTeX notation
ax_d.set_ylabel('Degraded PFI (higher = better)', fontsize=7)  # Label y-axis describing degraded PFI
ax_d.set_title('Physics fidelity vs. robustness', fontweight='bold', pad=6)  # Set bold panel title
ax_d.set_xlim(5, 92)  # Set x-axis range to fit all delta_d values
ax_d.set_ylim(0.98, 1.34)  # Set y-axis range to fit all PFI values

ax_d.text(-0.10, 1.07, 'd', transform=ax_d.transAxes,  # Place panel letter 'd' in upper-left corner
          fontsize=12, fontweight='bold', va='top')  # Large bold letter for Nature style

# -- Save --
import os  # Import os module for output directory creation
out_dir = os.path.join(os.path.dirname(__file__), '..', 'figures')  # Construct output directory path relative to script
os.makedirs(out_dir, exist_ok=True)  # Create output directory if it does not exist
base = os.path.join(out_dir, 'fig9_pfi_validation')  # Base filename without extension
fig.savefig(base + '.png', dpi=600, bbox_inches='tight')  # Save as high-resolution PNG at 600 DPI
fig.savefig(base + '.pdf', bbox_inches='tight')  # Save as vector PDF
fig.savefig(base + '.svg', bbox_inches='tight')  # Save as vector SVG
fig.savefig(base + '.tiff', dpi=600, bbox_inches='tight')  # Save as high-resolution TIFF at 600 DPI
print(f'Fig. 9 (PFI) saved to {out_dir}.')  # Print confirmation with output directory path
