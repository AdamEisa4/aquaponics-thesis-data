"""
Reference code: skeleton-based root length calculation, with mask cleanup
to guard against the main failure mode of this approach (fragmented or
noisy skeletons inflating the length).

Requires: scikit-image, networkx (pip install scikit-image networkx --break-system-packages)
"""
import numpy as np
import cv2
from skimage.morphology import skeletonize
import networkx as nx


def _clean_mask_for_skeleton(mask: np.ndarray) -> np.ndarray:
    """
    Morphological closing bridges small gaps (broken root hairs in the
    mask), and keeping only the largest connected component removes
    isolated noise specks that would otherwise become spurious short
    branches in the skeleton.
    """
    binary = (mask > 0).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return closed > 0
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return labels == largest


def _prune_spurs(skeleton: np.ndarray, min_branch_len: int = 6) -> np.ndarray:
    """
    Removes short dead-end branches (spurs) from the skeleton, a standard
    step in root-skeleton analysis. Without this, small noise on the mask
    edge shows up as a short spike in the skeleton and inflates the total
    length. Iterative: repeatedly trims endpoints with a short path back
    to a branch point.
    """
    skel = skeleton.copy()
    ys, xs = np.where(skel)
    coords = set(zip(ys.tolist(), xs.tolist()))

    def neighbors(p):
        y, x = p
        return [(y+dy, x+dx) for dy in (-1,0,1) for dx in (-1,0,1)
                if (dy,dx) != (0,0) and (y+dy, x+dx) in coords]

    changed = True
    while changed:
        changed = False
        endpoints = [p for p in coords if len(neighbors(p)) == 1]
        for ep in endpoints:
            # walk from endpoint until a branch point (>2 neighbors) or dead end, up to min_branch_len steps
            path = [ep]
            current = ep
            prev = None
            for _ in range(min_branch_len):
                nbrs = [n for n in neighbors(current) if n != prev]
                if len(nbrs) != 1:
                    break
                prev, current = current, nbrs[0]
                path.append(current)
            else:
                continue  # branch survived min_branch_len steps, keep it
            if len(neighbors(current)) > 2:  # short spur into a branch point -> prune it
                for p in path[:-1]:
                    coords.discard(p)
                changed = True

    pruned = np.zeros_like(skel)
    for y, x in coords:
        pruned[y, x] = True
    return pruned


def total_skeleton_length_cm(mask: np.ndarray, pixels_per_cm: float) -> float:
    """Option A (recommended): cleaned, pruned total skeleton length."""
    clean = _clean_mask_for_skeleton(mask)
    skeleton = skeletonize(clean)
    skeleton = _prune_spurs(skeleton)

    ys, xs = np.where(skeleton)
    coords = set(zip(ys.tolist(), xs.tolist()))
    total_len_px = 0.0
    for y, x in coords:
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            if (y + dy, x + dx) in coords:
                total_len_px += np.hypot(dy, dx)

    return total_len_px / pixels_per_cm


def longest_path_length_cm(mask: np.ndarray, pixels_per_cm: float,
                            root_base_yx: tuple) -> float:
    """Option B: cleaned, pruned longest path from attachment point to farthest tip."""
    clean = _clean_mask_for_skeleton(mask)
    skeleton = skeletonize(clean)
    skeleton = _prune_spurs(skeleton)

    ys, xs = np.where(skeleton)
    coords = list(zip(ys.tolist(), xs.tolist()))
    coord_set = set(coords)

    G = nx.Graph()
    for y, x in coords:
        for dy, dx in [(0,1),(1,0),(1,1),(1,-1),(0,-1),(-1,0),(-1,-1),(-1,1)]:
            neighbor = (y + dy, x + dx)
            if neighbor in coord_set:
                G.add_edge((y, x), neighbor, weight=np.hypot(dy, dx))

    if root_base_yx not in G:
        root_base_yx = min(coords, key=lambda p: np.hypot(p[0]-root_base_yx[0], p[1]-root_base_yx[1]))

    lengths = nx.single_source_dijkstra_path_length(G, root_base_yx, weight='weight')
    farthest_len_px = max(lengths.values()) if lengths else 0.0
    return farthest_len_px / pixels_per_cm


# --- Integration: replace in tryingrootscode.py ---
#   root_length_px = y_max - y_min
#   root_length_cm = root_length_px / pixels_per_cm
# with:
#   root_length_cm = total_skeleton_length_cm(clean_mask_crop, pixels_per_cm)
