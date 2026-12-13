import numpy as np
import cv2
import heapq
from skimage.morphology import skeletonize


def calculate_longest_skeleton_path(root_mask, pixels_per_cm):
    """
    Calculate root length using the longest path on the skeleton.

    Parameters
    ----------
    root_mask : np.ndarray
        Binary mask of the root.
        Root pixels should be > 0, background should be 0.

    pixels_per_cm : float
        Scale factor: how many pixels are equal to 1 cm.

    Returns
    -------
    result : dict
        {
            "root_length_px": length in pixels,
            "root_length_cm": length in cm,
            "skeleton": skeleton image,
            "longest_path_mask": mask of the longest path,
            "n_skeleton_pixels": number of skeleton pixels,
            "n_endpoints": number of endpoints
        }
    """

    # -------------------------------------------------
    # 1. Make sure mask is binary
    # -------------------------------------------------
    mask = (root_mask > 0).astype(np.uint8)

    if mask.sum() == 0:
        return {
            "root_length_px": 0.0,
            "root_length_cm": 0.0,
            "skeleton": np.zeros_like(mask, dtype=np.uint8),
            "longest_path_mask": np.zeros_like(mask, dtype=np.uint8),
            "n_skeleton_pixels": 0,
            "n_endpoints": 0,
        }

    # -------------------------------------------------
    # 2. Keep only largest connected component
    #    This helps remove small noise
    # -------------------------------------------------
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (labels == largest_label).astype(np.uint8)

    # -------------------------------------------------
    # 3. Skeletonize
    # -------------------------------------------------
    skeleton_bool = skeletonize(mask.astype(bool))
    skeleton = skeleton_bool.astype(np.uint8)

    coords = np.column_stack(np.where(skeleton > 0))  # each row is [y, x]

    if len(coords) == 0:
        return {
            "root_length_px": 0.0,
            "root_length_cm": 0.0,
            "skeleton": skeleton,
            "longest_path_mask": np.zeros_like(mask, dtype=np.uint8),
            "n_skeleton_pixels": 0,
            "n_endpoints": 0,
        }

    # -------------------------------------------------
    # 4. Convert skeleton pixels to graph nodes
    # -------------------------------------------------
    h, w = skeleton.shape
    index_map = -np.ones((h, w), dtype=np.int32)

    for idx, (y, x) in enumerate(coords):
        index_map[y, x] = idx

    # 8-neighborhood
    neighbors = [
        (-1, -1, np.sqrt(2)),
        (-1,  0, 1.0),
        (-1,  1, np.sqrt(2)),
        ( 0, -1, 1.0),
        ( 0,  1, 1.0),
        ( 1, -1, np.sqrt(2)),
        ( 1,  0, 1.0),
        ( 1,  1, np.sqrt(2)),
    ]

    graph = [[] for _ in range(len(coords))]
    degrees = np.zeros(len(coords), dtype=np.int32)

    for idx, (y, x) in enumerate(coords):
        for dy, dx, weight in neighbors:
            ny, nx = y + dy, x + dx

            if 0 <= ny < h and 0 <= nx < w:
                neighbor_idx = index_map[ny, nx]

                if neighbor_idx != -1:
                    graph[idx].append((neighbor_idx, weight))

        degrees[idx] = len(graph[idx])

    # -------------------------------------------------
    # 5. Find endpoints
    # Endpoint = skeleton pixel with only one neighbor
    # -------------------------------------------------
    endpoints = np.where(degrees == 1)[0]

    # If no endpoints, use all skeleton points as candidates
    # This can happen in loops/noisy masks
    if len(endpoints) >= 2:
        candidate_nodes = endpoints
    else:
        candidate_nodes = np.arange(len(coords))

    # -------------------------------------------------
    # 6. Dijkstra shortest path from one node
    # -------------------------------------------------
    def dijkstra(start_node):
        distances = np.full(len(coords), np.inf)
        previous = np.full(len(coords), -1, dtype=np.int32)

        distances[start_node] = 0.0
        heap = [(0.0, start_node)]

        while heap:
            current_dist, current_node = heapq.heappop(heap)

            if current_dist > distances[current_node]:
                continue

            for neighbor_node, weight in graph[current_node]:
                new_dist = current_dist + weight

                if new_dist < distances[neighbor_node]:
                    distances[neighbor_node] = new_dist
                    previous[neighbor_node] = current_node
                    heapq.heappush(heap, (new_dist, neighbor_node))

        return distances, previous

    # -------------------------------------------------
    # 7. Find the longest shortest path between endpoints
    # -------------------------------------------------
    best_length_px = 0.0
    best_start = None
    best_end = None
    best_previous = None

    for start_node in candidate_nodes:
        distances, previous = dijkstra(start_node)

        for end_node in candidate_nodes:
            if start_node == end_node:
                continue

            if np.isfinite(distances[end_node]) and distances[end_node] > best_length_px:
                best_length_px = distances[end_node]
                best_start = start_node
                best_end = end_node
                best_previous = previous

    # -------------------------------------------------
    # 8. Reconstruct longest path
    # -------------------------------------------------
    longest_path_mask = np.zeros_like(mask, dtype=np.uint8)

    if best_start is not None and best_end is not None:
        path_nodes = []
        current = best_end

        while current != -1:
            path_nodes.append(current)

            if current == best_start:
                break

            current = best_previous[current]

        for node in path_nodes:
            y, x = coords[node]
            longest_path_mask[y, x] = 255

    # -------------------------------------------------
    # 9. Convert pixels to cm
    # -------------------------------------------------
    root_length_cm = best_length_px / pixels_per_cm

    return {
        "root_length_px": float(best_length_px),
        "root_length_cm": float(root_length_cm),
        "skeleton": (skeleton * 255).astype(np.uint8),
        "longest_path_mask": longest_path_mask,
        "n_skeleton_pixels": int(len(coords)),
        "n_endpoints": int(len(endpoints)),
    }
