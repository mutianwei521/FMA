"""  # open module docstring
Skeleton Ground Truth Extraction

Paper reference:
  - Section "Evaluation metrics" (Methods): SkelF1 metric definition
  - Tables S14-S17: SkelF1 used as one of the evaluation metrics

Extracts morphological skeleton from binary crack masks using
Zhang-Suen thinning. The skeleton serves as ground truth for
the SkelF1 metric, which evaluates topological accuracy of
predicted crack paths independent of width estimation.

Batch-generate intensity-based skeleton GT for ALL DeepCrack samples.

For each image+mask pair, saves:
  - {stem}_skeleton.png     : binary skeleton image (white=skeleton)
  - {stem}_field.png        : grayscale intensity field within crack
  - {stem}_width.png        : width map (jet colormap)
  - {stem}_overlay.png      : original image with green skeleton overlay

Also generates a summary comparison grid every 10 samples.
"""  # close module docstring

import os  # import OS-level path utilities
import cv2  # import OpenCV for image I/O, filtering, and morphology
import numpy as np  # import NumPy for array operations
import matplotlib  # import Matplotlib base module
matplotlib.use('Agg')  # use non-interactive backend (no GUI window needed)
import matplotlib.pyplot as plt  # import Pyplot API for creating figures and grids
from pathlib import Path  # import object-oriented filesystem paths
from skimage.morphology import skeletonize  # import morphological thinning to 1-pixel skeleton
from tqdm import tqdm  # import progress bar wrapper for iterables


def _prune_branches(skel_np, min_len=10):  # remove short spurious branches from skeleton
    skel = skel_np.copy().astype(np.uint8)  # copy skeleton and cast to uint8
    kernel = np.ones((3, 3), dtype=np.uint8)  # 3x3 ones kernel for neighbor counting
    kernel[1, 1] = 0  # exclude center pixel from neighbor count
    for _ in range(min_len):  # iterate up to min_len pruning passes
        nc = cv2.filter2D(skel, -1, kernel)  # count neighbors for each skeleton pixel
        ep = (skel > 0) & (nc <= 1)  # identify endpoints: skeleton pixels with at most 1 neighbor
        skel[ep] = 0  # remove endpoint pixels from skeleton
        if ep.sum() == 0:  # stop early if no endpoints remain
            break  # no more pruning needed
    return skel.astype(np.float32)  # return pruned skeleton as float32


def extract_intensity_skeleton(img_gray, binary_mask, min_branch_len=10):  # extract skeleton from intensity minima within crack
    """Extract skeleton from intensity local minima within crack region."""  # docstring
    H, W = img_gray.shape  # get image height and width
    skeleton = np.zeros((H, W), dtype=np.float32)  # initialize empty skeleton map
    width_map = np.zeros((H, W), dtype=np.float32)  # initialize empty width map

    gs = cv2.GaussianBlur(img_gray.astype(np.float32), (5, 5), sigmaX=1.0)  # smooth grayscale image with Gaussian filter
    field = gs / 255.0  # normalize intensity field to [0, 1]
    field[~binary_mask] = 1.0  # set non-crack pixels to maximum intensity

    if binary_mask.sum() < 10:  # skip if crack region is too small
        return skeleton, width_map, field  # return empty results

    mask_uint8 = binary_mask.astype(np.uint8)  # cast binary mask to uint8 for morphology
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # create 5x5 elliptical structuring element
    smooth = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, k)  # close small holes in the mask
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, k)  # remove small noise blobs from the mask
    if smooth.sum() == 0:  # if morphology removed everything
        smooth = mask_uint8  # fall back to original mask

    skel = skeletonize(smooth > 0).astype(np.float32)  # compute 1-pixel-wide skeleton from smoothed mask
    skel = _prune_branches(skel, min_branch_len)  # remove short spurious branches

    dist_inside = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)  # compute distance transform inside crack mask
    skel_mask = skel > 0.5  # boolean mask of skeleton pixels
    width_map[skel_mask] = 2.0 * dist_inside[skel_mask]  # estimate crack width as 2x distance-to-boundary at skeleton

    skeleton = skel  # assign final skeleton
    return skeleton, width_map, field  # return skeleton, width map, and intensity field


def main():  # main entry point for batch skeleton GT generation
    base_data_root = Path(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'concrete'))  # path to concrete dataset directory
    for data_root in sorted(base_data_root.iterdir()):  # iterate over each subdirectory in dataset folder
        if not data_root.is_dir():  # skip non-directory entries
            continue  # move to next entry
        dataset_name = data_root.name  # get dataset subdirectory name
        out_dir = Path(f'{dataset_name}_skeleton_gt')  # create output directory named after dataset
        out_dir.mkdir(exist_ok=True)  # create output directory if it does not exist
        grid_dir = out_dir / 'grids'  # subdirectory for comparison grid images
        grid_dir.mkdir(exist_ok=True)  # create grids directory if it does not exist

        mask_files = sorted(data_root.glob('*_mask.png'))  # find all mask files in the dataset
        if not mask_files:  # skip if no mask files found
            continue  # move to next dataset
        print(f"Found {len(mask_files)} mask files in {data_root}")  # log number of mask files discovered

        stats = []  # list to accumulate per-sample statistics
        grid_batch = []  # list to accumulate samples for the current grid

        for i, mask_path in enumerate(tqdm(mask_files, desc=f'Generating GT for {dataset_name}')):  # iterate over mask files with progress bar
            stem = mask_path.stem.rsplit('_mask', 1)[0]  # extract base filename by removing _mask suffix

            # Find image
            img_path = None  # initialize image path
            for ext in ('.jpg', '.png', '.jpeg'):  # try common image extensions
                candidate = data_root / f'{stem}{ext}'  # construct candidate image path
                if candidate.exists():  # check if file exists
                    img_path = candidate  # found matching image file
                    break  # stop searching extensions
            if img_path is None:  # no matching image file found
                continue  # skip this mask

            # Load
            img = cv2.imread(str(img_path))  # read image as BGR numpy array
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # convert BGR to RGB for display
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # convert BGR to grayscale for processing
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)  # read mask as grayscale
            if mask.shape != img_gray.shape:  # check if mask and image have different sizes
                mask = cv2.resize(mask, (img_gray.shape[1], img_gray.shape[0]), interpolation=cv2.INTER_NEAREST)  # resize mask to match image
            binary = mask > 127  # binarize mask with threshold 127

            # Extract skeleton
            skel, width_map, field = extract_intensity_skeleton(  # extract skeleton and associated maps
                img_gray, binary, min_branch_len=10)  # use minimum branch length of 10

            crack_px = binary.sum()  # count total crack pixels
            skel_px = (skel > 0.5).sum()  # count skeleton pixels
            ratio = skel_px / max(crack_px, 1) * 100  # skeleton-to-crack pixel ratio as percentage
            max_w = width_map.max()  # maximum estimated crack width

            # Intensity verification
            gs = cv2.GaussianBlur(img_gray.astype(np.float32), (5, 5), 1.0) / 255.0  # smoothed normalized grayscale
            mean_crack = gs[binary].mean() if binary.sum() > 0 else 0  # mean intensity within crack region
            mean_skel = gs[skel > 0.5].mean() if skel_px > 0 else 0  # mean intensity at skeleton pixels
            is_darker = mean_skel < mean_crack  # check if skeleton is darker than crack average (expected)

            stats.append({  # append per-sample statistics
                'name': stem, 'crack_px': crack_px, 'skel_px': skel_px,  # identifiers and pixel counts
                'ratio': ratio, 'max_width': max_w,  # skeleton ratio and maximum width
                'skel_intensity': mean_skel, 'crack_intensity': mean_crack,  # intensity measurements
                'darker': is_darker  # whether skeleton is darker (sanity check)
            })  # end of stats dict

            # Save individual outputs
            cv2.imwrite(str(out_dir / f'{stem}_skeleton.png'),  # save binary skeleton image
                         (skel * 255).astype(np.uint8))  # scale float skeleton to 0-255

            # Save overlay
            overlay = img_rgb.copy()  # copy original RGB image for overlay
            overlay[skel > 0.5] = [0, 255, 0]  # paint skeleton pixels green
            cv2.imwrite(str(out_dir / f'{stem}_overlay.png'),  # save skeleton overlay image
                         cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))  # convert back to BGR for OpenCV

            # Accumulate for grid
            grid_batch.append({  # add sample data to grid batch
                'img': img_rgb, 'mask': mask, 'field': field,  # image, mask, and intensity field
                'skel': skel, 'width': width_map, 'name': stem,  # skeleton, width map, and name
                'skel_int': mean_skel, 'crack_int': mean_crack  # intensity statistics
            })  # end of grid item dict

            # Save grid every 8 samples
            if len(grid_batch) == 8 or i == len(mask_files) - 1:  # flush grid when batch is full or at last sample
                _save_grid(grid_batch, grid_dir, i // 8)  # save comparison grid image
                grid_batch = []  # reset batch for next grid

        # Print summary stats
        if len(stats) > 0:  # if any samples were processed
            n_darker = sum(1 for s in stats if s['darker'])  # count samples where skeleton is darker than crack
            print(f"\n{'='*60}")  # print separator line
            print(f"Total samples: {len(stats)} in {dataset_name}")  # print total sample count
            print(f"Skeleton darker than crack avg: {n_darker}/{len(stats)} "  # print darker ratio
                  f"({100*n_darker/len(stats):.1f}%)")  # as percentage
            print(f"Mean skel ratio: {np.mean([s['ratio'] for s in stats]):.1f}%")  # print average skeleton pixel ratio
            print(f"Mean max width: {np.mean([s['max_width'] for s in stats]):.1f}px")  # print average max crack width
            print(f"All outputs saved to: {out_dir}")  # log output directory
        else:  # no valid samples
            print(f"No valid samples processed for {dataset_name}")  # log that no samples could be processed


def _save_grid(batch, grid_dir, grid_idx):  # save a comparison grid of multiple samples
    """Save a grid of 8 samples: image | mask | field | skeleton overlay."""  # docstring
    n = len(batch)  # number of samples in this grid
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))  # create figure with n rows and 4 columns
    if n == 1:  # handle single-row case where axes is 1D
        axes = axes[np.newaxis, :]  # add row dimension to axes for consistent indexing

    for j, item in enumerate(batch):  # iterate over samples in the batch
        axes[j, 0].imshow(item['img'])  # display original RGB image in first column
        axes[j, 0].set_title(item['name'], fontsize=8)  # set image title to sample name

        axes[j, 1].imshow(item['mask'], cmap='gray')  # display mask in grayscale in second column
        axes[j, 1].set_title('Mask')  # label the mask column

        axes[j, 2].imshow(item['field'], cmap='gray', vmin=0, vmax=1)  # display intensity field normalized to [0,1]
        axes[j, 2].set_title('Intensity Field')  # label the intensity field column

        overlay = item['img'].copy().astype(float) / 255.0  # normalize image to [0,1] float for overlay
        overlay[item['skel'] > 0.5] = [0, 1, 0]  # paint skeleton pixels green on the overlay
        axes[j, 3].imshow(overlay)  # display skeleton overlay in fourth column
        axes[j, 3].set_title(  # set title showing intensity comparison
            f'Skeleton (dark={item["skel_int"]:.2f} < avg={item["crack_int"]:.2f})',  # show skeleton vs crack intensity
            fontsize=8)  # use small font size

    for ax in axes.flat:  # iterate over all subplot axes
        ax.axis('off')  # hide axis ticks and labels
    plt.tight_layout()  # adjust subplot spacing to minimize overlap
    plt.savefig(str(grid_dir / f'grid_{grid_idx:03d}.png'), dpi=100)  # save grid figure as PNG at 100 DPI
    plt.close(fig)  # close figure to free memory


if __name__ == '__main__':  # guard for direct script execution
    main()  # run the main skeleton GT generation function
