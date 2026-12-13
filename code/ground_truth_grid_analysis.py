"""
Reference code: extract true root length/area and true total leaf area from
end-of-trial photos of roots and leaves laid flat on a blue background marked
with a 2 cm x 2 cm reference grid.

Expected folder structure:
    ROOT_DIR/
        left_system/  (or right_system)
            board1/  (or board2, board3, ...)
                a5/   (or b3, c1, ... -- the plant identifier)
                    root.jpg  (or .heic)
                    leaf.jpg  (or .heic)

Adjust GRID_DIR and the image filenames below to match your actual folder
and file names before running.

Requires: opencv-python, numpy, scikit-image, pandas
(pip install opencv-python numpy scikit-image pandas --break-system-packages)
"""
import os
import cv2
import numpy as np
import pandas as pd
import networkx as nx
from skimage.morphology import skeletonize

GRID_DIR = "/Users/adameisa/Desktop/experiment 1/lastday"
OUTPUT_CSV = "ground_truth_measurements.csv"


def detect_grid_scale_px_per_cm(gray_img):
    """
    Estimates pixels-per-cm from the 2x2 cm grid lines printed on the blue
    background, using the dominant spatial frequency of grid-line edges.

    This uses a 1D FFT on row-wise and column-wise gradient sums to find the
    grid line spacing. It assumes the grid is roughly axis-aligned in the
    photo (camera held reasonably level, not necessarily perfectly so).

    Returns px_per_cm. Prints a warning if the estimate looks unreliable
    (too few grid lines detected) -- in that case, consider manually
    specifying px_per_cm per image instead, e.g. by clicking two grid
    intersections a known distance apart.
    """
    edges = cv2.Canny(gray_img, 30, 90)
    col_profile = edges.sum(axis=0).astype(float)
    row_profile = edges.sum(axis=1).astype(float)

    def dominant_spacing(profile):
        profile = profile - profile.mean()
        fft = np.abs(np.fft.rfft(profile))
        freqs = np.fft.rfftfreq(len(profile))
        # ignore the DC component and very-low-frequency trends
        valid = freqs > 0.01
        if not valid.any():
            return None
        peak_freq = freqs[valid][np.argmax(fft[valid])]
        if peak_freq == 0:
            return None
        return 1.0 / peak_freq  # spacing in pixels

    col_spacing = dominant_spacing(col_profile)
    row_spacing = dominant_spacing(row_profile)
    spacings = [s for s in (col_spacing, row_spacing) if s and 5 < s < 500]
    if not spacings:
        print("WARNING: grid spacing detection failed or looks unreliable; "
              "verify manually for this image.")
        return None
    px_per_grid_square = float(np.mean(spacings))
    return px_per_grid_square / 2.0  # each grid square = 2 cm


def crop_to_blue_mat(img_bgr):
    """
    Finds the blue grid mat itself (the single largest blue region in the
    photo), blanks out everything outside its silhouette (not just outside
    its bounding box -- the mat's own plastic edge trim/bezel, and any
    background sliver caught inside the bounding rectangle, are non-blue
    and would otherwise be wrongly picked up as root/leaf material by
    segment_against_blue), then crops to the bounding box. This must run
    BEFORE foreground segmentation, to exclude background clutter outside
    the mat (pavement, grass, feet, mat bezel, etc.).

    Returns the cropped image, or the original image with a warning if no
    large-enough blue region is found (e.g. mat fills the whole frame already).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    is_blue = (H > 100) & (H < 150) & (S > 40) & (V > 30)
    mask = is_blue.astype(np.uint8) * 255

    kernel = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # bridge gaps where root/leaves cover the mat

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        print("WARNING: could not detect the blue mat boundary; using full frame.")
        return img_bgr

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    area_fraction = stats[largest, cv2.CC_STAT_AREA] / (img_bgr.shape[0] * img_bgr.shape[1])
    if area_fraction < 0.15:
        print(f"WARNING: largest blue region is only {area_fraction:.0%} of the frame; "
              f"mat boundary detection may have failed. Using full frame.")
        return img_bgr

    # Fill the mat's own silhouette (its external contour) solid, so root/
    # leaf/red-marker material sitting on top of the mat -- which breaks up
    # the "is_blue" mask into holes -- still counts as "inside the mat",
    # while anything outside the mat's true outline does not.
    mat_only = np.uint8(labels == largest) * 255
    contours, _ = cv2.findContours(mat_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mat_only)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

    mean_blue = cv2.mean(img_bgr, mask=mat_only)[:3]
    result = img_bgr.copy()
    result[filled == 0] = mean_blue

    x, y, w, h = (stats[largest, cv2.CC_STAT_LEFT], stats[largest, cv2.CC_STAT_TOP],
                  stats[largest, cv2.CC_STAT_WIDTH], stats[largest, cv2.CC_STAT_HEIGHT])
    # small margin so we don't clip material right at the mat's edge
    pad = 10
    y0, y1 = max(0, y - pad), min(img_bgr.shape[0], y + h + pad)
    x0, x1 = max(0, x - pad), min(img_bgr.shape[1], x + w + pad)
    return result[y0:y1, x0:x1]


def segment_against_blue(img_bgr):
    """
    Segments foreground (root or leaf material) from the blue grid
    background using HSV thresholding. Blue background is excluded; the
    remaining non-blue, non-shadow, non-red pixels are treated as
    foreground.

    Red squares are used to manually mark and exclude unrelated objects
    that ended up on the mat (anything not root or leaf material). Since
    red is not blue, it would otherwise be wrongly included as
    "foreground" -- so it is explicitly excluded here as well, the same
    way the red reference cap is excluded in the root-imaging pipeline.

    IMPORTANT: call crop_to_blue_mat() on the image BEFORE this function,
    so that background clutter outside the mat is already excluded.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    # Blue background: hue around 220-260 degrees in OpenCV's 0-180 scale
    # (~110-150), high-ish saturation. Adjust ranges if your background is a
    # different shade of blue/purple.
    is_blue_bg = (H > 100) & (H < 150) & (S > 40)
    is_dark_shadow = V < 40

    # Red hand-drawn "ignore this" markers. Red wraps around hue 0/180 in
    # OpenCV's scale, so two ranges are needed.
    is_red_marker = (((H < 10) | (H > 170)) & (S > 80) & (V > 50))

    fg_mask = (~is_blue_bg & ~is_dark_shadow & ~is_red_marker).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    clean = np.zeros_like(fg_mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 200:  # drop small noise specks
            clean[labels == i] = 255
    return clean


def measure_root(mask, px_per_cm):
    """
    Root length = longest path through the skeleton graph (its "diameter"),
    not the sum of every skeleton edge. Summing all edges wildly overcounts:
    dense/tangled root hairs merge into a blobby mask under thresholding, so
    the skeleton is riddled with small spur branches (routing around tiny
    interior noise holes) that don't correspond to real root length. Longest-
    path is far less sensitive to that noise, since it only picks one
    continuous route through the skeleton. Found via double-BFS/Dijkstra
    (exact for trees, a standard heuristic otherwise), taking the largest
    diameter across connected components in case the skeleton is fragmented.

    Root area via pixel count -- but ONLY of the mask blob containing the
    winning root path, not the whole mask. A stray leaf fragment or other
    debris left on the mat next to the root shows up as its own separate
    blob (unconnected to the root), and would otherwise get silently added
    into "root area" just for being non-blue pixels somewhere in the frame.
    """
    skeleton = skeletonize(mask > 0)
    ys, xs = np.where(skeleton)
    coords = set(zip(ys.tolist(), xs.tolist()))

    G = nx.Graph()
    G.add_nodes_from(coords)
    for y, x in coords:
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            neighbor = (y + dy, x + dx)
            if neighbor in coords:
                G.add_edge((y, x), neighbor, weight=float(np.hypot(dy, dx)))

    length_px = 0.0
    winning_point = None
    for component in nx.connected_components(G):
        if len(component) < 2:
            continue
        sub = G.subgraph(component)
        start = next(iter(sub.nodes))
        lengths = nx.single_source_dijkstra_path_length(sub, start, weight='weight')
        far_node = max(lengths, key=lengths.get)
        lengths2 = nx.single_source_dijkstra_path_length(sub, far_node, weight='weight')
        diameter = max(lengths2.values())
        if diameter > length_px:
            length_px = diameter
            winning_point = far_node

    length_cm = length_px / px_per_cm

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if winning_point is not None and num_labels > 1:
        main_label = labels[winning_point[0], winning_point[1]]
        area_px = stats[main_label, cv2.CC_STAT_AREA]
    else:
        area_px = (mask > 0).sum()
    area_cm2 = area_px / (px_per_cm ** 2)
    return length_cm, area_cm2


def measure_leaf_area(mask, px_per_cm):
    """
    Total leaf area = sum of area of all separate leaf blobs.
    Also returns the leaf count (number of separate blobs), since leaves
    are laid out non-overlapping, so each blob corresponds to one leaf.
    """
    area_px = (mask > 0).sum()
    area_cm2 = area_px / (px_per_cm ** 2)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    leaf_count = sum(1 for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] > 200)

    return area_cm2, leaf_count


def load_image(path):
    if path.lower().endswith('.heic'):
        import subprocess, tempfile
        tmp = tempfile.mktemp(suffix='.jpg')
        subprocess.run(['convert', path, '-auto-orient', tmp], check=True)
        img = cv2.imread(tmp)
        os.remove(tmp)
        return img
    return cv2.imread(path)


def main():
    rows = []
    for system in os.listdir(GRID_DIR):
        system_path = os.path.join(GRID_DIR, system)
        if not os.path.isdir(system_path):
            continue
        for board in os.listdir(system_path):
            board_path = os.path.join(system_path, board)
            if not os.path.isdir(board_path):
                continue
            for plant_id in os.listdir(board_path):
                plant_path = os.path.join(board_path, plant_id)
                if not os.path.isdir(plant_path):
                    continue

                files = [f for f in os.listdir(plant_path)
                         if f.lower().endswith(('.jpg', '.jpeg', '.heic', '.png'))]
                if len(files) == 0:
                    print(f"WARNING: no images found in {plant_path}. Skipping.")
                    continue
                if len(files) != 2:
                    print(f"WARNING: expected 2 images in {plant_path}, found {len(files)} "
                          f"({files}). Processing available image(s) only; missing kind(s) "
                          f"will be blank in the output row.")

                row = {"system": system, "board": board, "plant_id": plant_id}

                for f in files:
                    img = load_image(os.path.join(plant_path, f))
                    img = crop_to_blue_mat(img)  # exclude background clutter outside the mat
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    px_per_cm = detect_grid_scale_px_per_cm(gray)
                    mask = segment_against_blue(img)

                    # Primary: classify by filename ("root" / "leaf" expected in the name).
                    fname_lower = f.lower()
                    if 'root' in fname_lower:
                        kind = "root"
                    elif 'leaf' in fname_lower:
                        kind = "leaf"
                    else:
                        # Fallback: classify by blob count if filename doesn't say.
                        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
                        num_blobs = sum(1 for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] > 200)
                        kind = "leaf" if num_blobs > 5 else "root"
                        print(f"  NOTE: '{f}' has no root/leaf in filename; "
                              f"guessed '{kind}' from blob count ({num_blobs}). Verify manually.")

                    if px_per_cm is None:
                        continue
                    if kind == "root":
                        length_cm, area_cm2 = measure_root(mask, px_per_cm)
                        row["true_root_length_cm"] = round(length_cm, 2)
                        row["true_root_area_cm2"] = round(area_cm2, 2)
                        row["root_px_per_cm"] = round(px_per_cm, 2)
                    else:
                        area_cm2, leaf_count = measure_leaf_area(mask, px_per_cm)
                        row["true_leaf_area_cm2"] = round(area_cm2, 2)
                        row["leaf_px_per_cm"] = round(px_per_cm, 2)
                        row["leaf_count"] = leaf_count

                rows.append(row)
                print(f"Processed {system}/{board}/{plant_id}: {row}")

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()