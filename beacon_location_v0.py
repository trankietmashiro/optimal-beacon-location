import numpy as np
from itertools import product, combinations
import matplotlib.pyplot as plt

def beacon_coverage(grid_points, candidate_positions, R):
    gp = np.array(grid_points)
    cp = np.array(candidate_positions)
    dists = np.linalg.norm(cp[:, None, :] - gp[None, :, :], axis=2)
    return dists <= R

def are_non_collinear(p, a, b, c, tol=1e-9):
    p = np.array(p)
    a, b, c = np.array(a), np.array(b), np.array(c)
    pa, pb, pc = a - p, b - p, c - p
    return (abs(np.cross(pa, pb)) > tol or
            abs(np.cross(pa, pc)) > tol or
            abs(np.cross(pb, pc)) > tol)

def has_three_noncollinear(p, beacons):
    if len(beacons) < 3:
        return False
    for a, b, c in combinations(beacons, 3):
        if are_non_collinear(p, a, b, c):
            return True
    return False

def strict_beacon_selection_noncollinear(coverage_matrix, grid_points, candidate_positions):
    selected = []
    coverage_info = [[] for _ in range(len(grid_points))]

    # Precompute which grid points each beacon covers
    beacon_covers = [set(np.where(row)[0]) for row in coverage_matrix]
    
    iter = 0

    while iter < 50:
        uncovered_points = [
            i for i, beacons in enumerate(coverage_info)
            if not has_three_noncollinear(grid_points[i], beacons)
        ]
        if not uncovered_points:
            break

        best_idx, best_gain = -1, -1
        for i, covers in enumerate(beacon_covers):
            gain = sum(
                1 for gp_idx in uncovered_points
                if gp_idx in covers and has_three_noncollinear(grid_points[gp_idx], coverage_info[gp_idx] + [candidate_positions[i]])
            )
            if gain > best_gain:
                best_gain, best_idx = gain, i

        if best_idx == -1:
            print("Impossible to achieve full triple non-collinear coverage!")
            break

        selected.append(best_idx)
        for gp_idx in beacon_covers[best_idx]:
            coverage_info[gp_idx].append(candidate_positions[best_idx])
        iter += 1
    return selected

# === Parameters ===
map_width, map_height = 10, 10
grid_spacing = 1.0
R = 7

grid_points = list(product(np.arange(0, map_width+1, grid_spacing),
                           np.arange(0, map_height+1, grid_spacing)))

candidate_positions = list(product(np.arange(0, map_width+1, 2.0),
                                   np.arange(0, map_height+1, 2.0)))

coverage_matrix = beacon_coverage(grid_points, candidate_positions, R)
selected_indices = strict_beacon_selection_noncollinear(
    coverage_matrix, grid_points, candidate_positions
)
selected_beacons = [candidate_positions[i] for i in selected_indices]

# Calculate coverage count
final_coverage = np.sum(coverage_matrix[selected_indices], axis=0)

print(f"Selected {len(selected_beacons)} beacons at:")
for pos in selected_beacons:
    print(pos)

# === Visualization ===
fig, ax = plt.subplots(figsize=(8, 8))
gx, gy = zip(*grid_points)
colors = ["green" if c >= 3 else "yellow" if c == 2 else "orange" if c == 1 else "red"
          for c in final_coverage]
ax.scatter(gx, gy, color=colors, s=40, alpha=0.6, marker="s")

bx, by = zip(*selected_beacons)
ax.scatter(bx, by, color="black", s=100, label="Beacons", zorder=3)
for (x, y) in selected_beacons:
    ax.add_artist(plt.Circle((x, y), R, color='black', fill=False, alpha=0.3))

ax.set_xlim(-1, map_width+1)
ax.set_ylim(-1, map_height+1)
ax.set_aspect('equal')
ax.grid(True, which="both", ls="--", lw=0.5)
ax.legend()
plt.show()

