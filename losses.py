"""
Physics-Informed Composite Loss for Crack Segmentation

Paper reference:
  - Section "Training objective" (Methods)
  - Eq. 13-17: Loss function formulation
  - Table S5-S13: Ablation variants C1 (Dice-only), C2 (no boundary), C3 (no deep supervision)

L_total = alpha * L_focal + beta * L_dice + gamma * L_boundary  (Eq. 17)

Components:
  - L_focal (Eq. 13): Addresses class imbalance (crack pixels << background)
  - L_dice  (Eq. 14): Region-based overlap maximization
  - L_boundary (Eq. 15-16): Sobel-weighted boundary-aware loss
  - Deep supervision (Eq. 17): Auxiliary losses from intermediate decoder stages

Ablation loss variants:
  - C1: alpha=0, beta=1, gamma=0 (Dice-only, no focal or boundary)
  - C2: alpha=0.2, beta=0.8, gamma=0 (no boundary loss)
  - C3: Full loss but aux_weight=0 (no deep supervision)
"""

import torch  # Import core PyTorch tensor library
import torch.nn as nn  # Import neural network base classes (Module, etc.)
import torch.nn.functional as F  # Import functional API (conv2d, sigmoid, interpolate, etc.)


"""
Focal Loss (Eq. 13)
Addresses the severe class imbalance in crack segmentation where crack
pixels typically compose less than 5% of the image. The focal modulating
factor (1 - p_t)^gamma down-weights easy background pixels and focuses
learning on hard-to-classify crack boundary pixels.
"""
# ──────────────────────────────────────────────────────────────
# Focal Loss  (handles extreme class imbalance: crack <5% pixels)
# ──────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):  # Define focal loss as a trainable module
    """  # Docstring opening
    Focal Loss for dense binary segmentation.
    Down-weights easy negatives (background), focuses on hard crack pixels.
    """  # Docstring closing
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):  # Constructor with class-balance alpha and focusing gamma
        super().__init__()  # Initialize parent nn.Module
        self.alpha = alpha  # Store positive-class weight factor
        self.gamma = gamma  # Store focusing exponent (higher = harder example focus)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:  # Forward pass computing focal loss
        """  # Docstring opening
        pred:   (B, 1, H, W) - raw logits
        target: (B, 1, H, W) - binary mask {0, 1}
        """  # Docstring closing
        target = target.float()  # Cast target to float for BCE computation
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')  # Compute per-pixel BCE loss from logits
        p_t = torch.sigmoid(pred)  # Convert logits to probabilities via sigmoid
        p_t = torch.where(target > 0.5, p_t, 1.0 - p_t)  # Get predicted prob for the true class (p if positive, 1-p if negative)
        focal_weight = (1.0 - p_t) ** self.gamma  # Compute focal modulating factor: down-weight easy, up-weight hard examples
        # Alpha weighting: more weight on crack (positive) class
        alpha_t = torch.where(target > 0.5, self.alpha, 1.0 - self.alpha)  # Select alpha for positive pixels, (1-alpha) for negative
        loss = alpha_t * focal_weight * bce  # Combine alpha weighting, focal weighting, and BCE into final per-pixel loss
        return loss.mean()  # Return mean loss over all pixels in the batch


"""
Dice Loss (Eq. 14)
Region-based overlap loss that directly optimizes the Dice coefficient.
Unlike cross-entropy, Dice loss is invariant to the ratio of foreground
to background pixels, making it robust for thin crack structures.
Ablation variant C1 uses Dice as the sole loss component.
"""
# ──────────────────────────────────────────────────────────────
# Dice Loss (standard for segmentation)
# ──────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):  # Define Dice loss as a trainable module
    def __init__(self, smooth: float = 1.0):  # Constructor with Laplace smoothing constant
        super().__init__()  # Initialize parent nn.Module
        self.smooth = smooth  # Store smoothing factor to prevent division by zero

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:  # Forward pass computing Dice loss
        """  # Docstring opening
        pred:   (B, 1, H, W) - raw logits
        target: (B, 1, H, W) - binary mask {0, 1}
        """  # Docstring closing
        pred_sig = torch.sigmoid(pred)  # Convert logits to probabilities via sigmoid
        pred_flat = pred_sig.view(pred_sig.size(0), -1)  # Flatten each sample's spatial dims to (B, H*W)
        tgt_flat = target.view(target.size(0), -1).float()  # Flatten target the same way and cast to float
        intersection = (pred_flat * tgt_flat).sum(dim=1)  # Compute per-sample intersection (element-wise product summed)
        dice = (2.0 * intersection + self.smooth) / (  # Compute Dice coefficient: 2*intersection / (sum_pred + sum_target)
            pred_flat.sum(dim=1) + tgt_flat.sum(dim=1) + self.smooth)  # Add smoothing to both numerator and denominator
        return 1.0 - dice.mean()  # Return 1 - Dice as the loss (lower Dice = higher loss)


"""
Boundary-aware Loss (Eq. 15-16)
Applies heavier supervision on crack boundary pixels, identified via
Sobel gradient magnitude of the ground-truth mask (Eq. 15). Boundary
pixels receive a weight of (1 + lambda_b) while interior and background
pixels receive a weight of 1 (Eq. 16). This encourages the model to
produce crisp crack edges, which directly improves boundary-aware
metrics (Dice_b, F1_b) reported in Tables S14-S17.
Ablation variant C2 disables this component (gamma=0).
"""
# ──────────────────────────────────────────────────────────────
# Boundary Loss (edge-aware: improves mask border precision)
# ──────────────────────────────────────────────────────────────

class BoundaryLoss(nn.Module):  # Define boundary-aware loss as a trainable module
    """  # Docstring opening
    Applies heavier loss on mask boundary pixels.
    Boundary = Sobel gradient magnitude of GT mask (edges).
    This forces the model to learn precise crack edges, which
    directly improves skeleton accuracy after post-processing.
    """  # Docstring closing
    def __init__(self, kernel_size: int = 3, lambda_b: float = 4.0):  # Constructor with kernel size and boundary weight multiplier
        super().__init__()  # Initialize parent nn.Module
        self.lambda_b = lambda_b  # Store boundary weight multiplier (how much extra loss on edges)
        # Sobel kernels for boundary detection
        sobel_x = torch.tensor([[-1, 0, 1],  # Define horizontal Sobel kernel row 1
                                [-2, 0, 2],  # Horizontal Sobel kernel row 2 (center row, double weight)
                                [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)  # Horizontal Sobel kernel row 3, reshape to (1,1,3,3) for conv2d
        sobel_y = torch.tensor([[-1, -2, -1],  # Define vertical Sobel kernel row 1
                                [ 0,  0,  0],  # Vertical Sobel kernel row 2 (zero center row)
                                [ 1,  2,  1]], dtype=torch.float32).view(1, 1, 3, 3)  # Vertical Sobel kernel row 3, reshape to (1,1,3,3) for conv2d
        self.register_buffer('sobel_x', sobel_x)  # Register horizontal Sobel as non-trainable buffer (moves with device)
        self.register_buffer('sobel_y', sobel_y)  # Register vertical Sobel as non-trainable buffer (moves with device)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:  # Forward pass computing boundary-weighted loss
        """  # Docstring opening
        pred:   (B, 1, H, W) - raw logits
        target: (B, 1, H, W) - binary mask {0, 1}
        """  # Docstring closing
        target_f = target.float()  # Cast target mask to float for convolution
        # Extract boundary from GT mask
        gx = F.conv2d(target_f, self.sobel_x, padding=1)  # Compute horizontal gradient of GT mask via Sobel convolution
        gy = F.conv2d(target_f, self.sobel_y, padding=1)  # Compute vertical gradient of GT mask via Sobel convolution
        boundary = (gx.abs() + gy.abs()).clamp(0, 1)  # Combine gradients into boundary map, clamp to [0, 1]

        # Boundary-weighted BCE
        bce = F.binary_cross_entropy_with_logits(pred, target_f, reduction='none')  # Compute per-pixel BCE loss from logits

        # Weight: 1.0 for non-boundary, (1.0 + lambda_b) for boundary
        weight = 1.0 + self.lambda_b * boundary  # Create weight map: base 1.0 plus lambda_b on boundary pixels
        return (weight * bce).mean()  # Return mean of boundary-weighted BCE loss


"""
Combined loss with deep supervision (Eq. 17, Section "Training objective").

L_total = alpha * L_focal + beta * L_dice + gamma * L_boundary
        + aux_weight * mean(L_dice_aux1, L_dice_aux2)

Default weights (Table S2): alpha=0.2, beta=0.6, gamma=0.2, aux_weight=0.4

Ablation variants (Section "Ablation studies", Tables S5-S13):
  - C1: alpha=0, beta=1, gamma=0          (Dice-only baseline)
  - C2: alpha=0.2, beta=0.8, gamma=0      (no boundary loss)
  - C3: alpha=0.2, beta=0.6, gamma=0.2, aux_weight=0  (no deep supervision)
"""
# ──────────────────────────────────────────────────────────────
# Combined Crack Segmentation Loss (Phase 4)
# ──────────────────────────────────────────────────────────────

class CrackSegLoss(nn.Module):  # Define composite loss combining focal, dice, and boundary losses
    """  # Docstring opening
    Phase 5 loss: mask-only with deep supervision support.

    L_total = alpha * L_focal + beta * L_dice + gamma * L_boundary
            + aux_weight * (L_dice_aux1 + L_dice_aux2)
    """  # Docstring closing
    def __init__(self, alpha: float = 0.2, beta: float = 0.6,  # Constructor: alpha weights focal, beta weights dice
                 gamma: float = 0.2, aux_weight: float = 0.4, lambda_b: float = 4.0):  # gamma weights boundary, aux_weight for deep supervision, lambda_b for boundary strength
        super().__init__()  # Initialize parent nn.Module
        self.focal = FocalLoss(alpha=0.80, gamma=2.0)  # Create focal loss instance with 80% positive-class weight
        self.dice = DiceLoss()  # Create Dice loss instance with default smoothing
        self.boundary = BoundaryLoss(lambda_b=lambda_b)  # Create boundary loss instance with given edge weight
        self.alpha = alpha  # Store weight coefficient for focal loss term
        self.beta = beta  # Store weight coefficient for dice loss term
        self.gamma = gamma  # Store weight coefficient for boundary loss term
        self.aux_weight = aux_weight  # Store weight for deep supervision auxiliary losses
        self.aux_dice = DiceLoss()  # Create separate Dice loss instance for auxiliary heads

    def forward(self, pred_dict: dict,  # Forward pass: accepts prediction dict or tensor
                target_mask: torch.Tensor) -> tuple[torch.Tensor, dict]:  # Returns total loss scalar and per-component loss dict
        """  # Docstring opening
        pred_dict:   {'mask': (B,1,H,W), optionally 'aux1','aux2'}
        target_mask: (B, 1, H, W) binary {0, 1}
        Returns: (total_loss, loss_dict)
        """  # Docstring closing
        pred_mask = pred_dict if isinstance(pred_dict, torch.Tensor) else pred_dict['mask']  # Extract main mask prediction (handle both tensor and dict input)

        l_focal = self.focal(pred_mask, target_mask)  # Compute focal loss between prediction and ground truth
        l_dice = self.dice(pred_mask, target_mask)  # Compute Dice loss between prediction and ground truth
        l_boundary = self.boundary(pred_mask, target_mask)  # Compute boundary-weighted loss between prediction and ground truth

        total = (self.alpha * l_focal  # Weighted sum: alpha * focal loss
                 + self.beta * l_dice  # Plus beta * dice loss
                 + self.gamma * l_boundary)  # Plus gamma * boundary loss

        loss_dict = {  # Build dictionary of individual loss values for logging
            'focal': l_focal.item(),  # Store focal loss as Python float
            'dice': l_dice.item(),  # Store dice loss as Python float
            'boundary': l_boundary.item(),  # Store boundary loss as Python float
        }  # End of loss dictionary

        # Deep supervision auxiliary losses
        if isinstance(pred_dict, dict) and 'aux1' in pred_dict:  # Check if auxiliary predictions exist for deep supervision
            # Downsample target to match aux resolution
            aux1 = pred_dict['aux1']  # Get first auxiliary head prediction (lower resolution)
            aux2 = pred_dict['aux2']  # Get second auxiliary head prediction (even lower resolution)
            tgt1 = F.interpolate(target_mask, size=aux1.shape[2:],  # Downsample ground truth to match aux1 spatial size
                                 mode='nearest')  # Use nearest-neighbor interpolation to preserve binary labels
            tgt2 = F.interpolate(target_mask, size=aux2.shape[2:],  # Downsample ground truth to match aux2 spatial size
                                 mode='nearest')  # Use nearest-neighbor interpolation to preserve binary labels
            l_aux1 = self.aux_dice(aux1, tgt1)  # Compute Dice loss for first auxiliary head
            l_aux2 = self.aux_dice(aux2, tgt2)  # Compute Dice loss for second auxiliary head
            l_aux = (l_aux1 + l_aux2) * 0.5  # Average the two auxiliary losses
            total = total + self.aux_weight * l_aux  # Add weighted auxiliary loss to total loss
            loss_dict['aux'] = l_aux.item()  # Store auxiliary loss value for logging

        return total, loss_dict  # Return total scalar loss and component-wise loss dict
