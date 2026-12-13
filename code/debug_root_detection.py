import cv2
import numpy as np
import matplotlib.pyplot as plt
from rootsdetect import (
    detect_red_reference_cap,
    remove_long_side_lines,
    remove_border_touching_components,
    keep_largest_seed_component,
    zhang_suen_thinning,
    prune_short_skeleton_branches,
    largest_skeleton_component,
    longest_path_on_skeleton,
)

# Load image
input_file = r"/Users/adameisa/Desktop/experiment 1/roots/1006/rightsystem/board6/c4.jpg"
img = cv2.imread(input_file)
h, w = img.shape[:2]
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

print(f"Image shape: {h}x{w}")

# Step 1: Detect red cap
cap_mask, cap_info = detect_red_reference_cap(img)
print(f"Step 1 - Red cap mask non-zero: {np.count_nonzero(cap_mask)}")

# Step 2: LAB processing
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
L, A, B = cv2.split(lab)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
L_eq = clahe.apply(L)
L_blur = cv2.GaussianBlur(L_eq, (5, 5), 0)

# Step 3: Root candidate mask
_, bright_mask = cv2.threshold(L_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

root_mask = np.zeros_like(bright_mask)
root_mask[(bright_mask > 0) & (B > 130)] = 255
root_mask[(L_blur > 165) & (B > 140)] = 255

if np.count_nonzero(root_mask) < 1200:
    root_mask = bright_mask.copy()

root_mask[cap_mask > 0] = 0

print(f"Step 3a - Initial root mask: {np.count_nonzero(root_mask)}")

# Step 3b: Morphological operations
root_mask = cv2.medianBlur(root_mask, 3)
root_mask = cv2.morphologyEx(
    root_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1
)
root_mask = cv2.morphologyEx(
    root_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
)

print(f"Step 3b - After initial morph: {np.count_nonzero(root_mask)}")

# Step 4: Remove side lines
safe_roi = (
    int(w * 0.18),
    0,
    int(w * 0.82),
    int(h * 0.80)
)

no_lines, lines_mask = remove_long_side_lines(root_mask, safe_roi)
print(f"Step 4 - After removing lines: {np.count_nonzero(no_lines)}")

# Don't remove border components - seed selection will handle it
cleaned = no_lines.copy()
print(f"Step 5a - Skipping border removal, keeping all: {np.count_nonzero(cleaned)}")


# Step 6: Seed selection
seed_x1 = int(w * 0.35)
seed_x2 = int(w * 0.65)
seed_y1 = 0
seed_y2 = int(h * 0.18)
seed_rect = (seed_x1, seed_y1, seed_x2, seed_y2)

final_mask = keep_largest_seed_component(cleaned, seed_rect)
print(f"Step 6a - After seed selection: {np.count_nonzero(final_mask)}")

if np.count_nonzero(final_mask) == 0:
    print("  -> Trying expanded seed region...")
    seed_x1 = int(w * 0.25)
    seed_x2 = int(w * 0.75)
    seed_y1 = 0
    seed_y2 = int(h * 0.25)
    seed_rect = (seed_x1, seed_y1, seed_x2, seed_y2)
    final_mask = keep_largest_seed_component(cleaned, seed_rect)
    print(f"Step 6b - After expanded seed: {np.count_nonzero(final_mask)}")

# Step 7: Final cleanup
final_mask_orig = final_mask.copy()

final_mask = cv2.morphologyEx(
    final_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1
)
final_mask = cv2.morphologyEx(
    final_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1
)

print(f"Step 7a - After final morph: {np.count_nonzero(final_mask)}")

num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
    final_mask, connectivity=8
)
clean_final = np.zeros_like(final_mask)

min_area_px = 80
for i in range(1, num_labels):
    if stats[i, cv2.CC_STAT_AREA] > min_area_px:
        clean_final[labels == i] = 255

final_mask = clean_final
print(f"Step 7b - After size filtering (min {min_area_px}px): {np.count_nonzero(final_mask)}")

# Show component sizes
print("\nComponent sizes before filtering:")
for i in range(1, min(10, num_labels)):
    area = stats[i, cv2.CC_STAT_AREA]
    print(f"  Component {i}: {area} pixels")

# Visualize
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.flatten()

axes[0].imshow(img_rgb)
axes[0].set_title(f"Input image")
axes[0].axis("off")

axes[1].imshow(root_mask, cmap="gray")
axes[1].set_title(f"Initial root mask ({np.count_nonzero(root_mask)} px)")
axes[1].axis("off")

axes[2].imshow(lines_mask, cmap="gray")
axes[2].set_title(f"Removed lines ({np.count_nonzero(lines_mask)} px)")
axes[2].axis("off")

axes[3].imshow(no_lines, cmap="gray")
axes[3].set_title(f"After line removal ({np.count_nonzero(no_lines)} px)")
axes[3].axis("off")

axes[4].imshow(cleaned, cmap="gray")
axes[4].set_title(f"After cleanup ({np.count_nonzero(cleaned)} px)")
axes[4].axis("off")

vis_seed = cleaned.copy()
vis_seed = cv2.cvtColor(vis_seed, cv2.COLOR_GRAY2BGR)
cv2.rectangle(vis_seed, (seed_x1, seed_y1), (seed_x2, seed_y2), (0, 255, 0), 2)
axes[5].imshow(cv2.cvtColor(vis_seed, cv2.COLOR_BGR2RGB))
axes[5].set_title(f"Seed ROI")
axes[5].axis("off")

axes[6].imshow(final_mask_orig, cmap="gray")
axes[6].set_title(f"Seed component ({np.count_nonzero(final_mask_orig)} px)")
axes[6].axis("off")

axes[7].imshow(clean_final, cmap="gray")
axes[7].set_title(f"Final mask after filtering ({np.count_nonzero(clean_final)} px)")
axes[7].axis("off")

axes[8].axis("off")

plt.tight_layout()
plt.savefig("/Users/adameisa/Desktop/PythonProject4/debug_stages.png", dpi=150, bbox_inches="tight")
print("\nDebug visualization saved to: debug_stages.png")
plt.close()
