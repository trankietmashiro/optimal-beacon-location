import numpy as np
import matplotlib.pyplot as plt

def covers(sensor, point, sensor_range):
    return np.linalg.norm(sensor - point) <= sensor_range

def compute_coverage_matrix(candidate_sensors, points, sensor_range):
    coverage = np.zeros((len(candidate_sensors), len(points)), dtype=bool)
    for i, sensor in enumerate(candidate_sensors):
        for j, point in enumerate(points):
            coverage[i, j] = covers(sensor, point, sensor_range)
    return coverage

def greedy_k_coverage(candidate_sensors, points, sensor_range, k):
    coverage = compute_coverage_matrix(candidate_sensors, points, sensor_range)
    coverage_counts = np.zeros(len(points), dtype=int)
    selected_sensors = []
    uncovered_points = set(range(len(points)))

    while True:
        need_coverage = [idx for idx in uncovered_points if coverage_counts[idx] < k]
        if not need_coverage:
            break

        best_sensor = None
        best_cover_count = 0
        for i in range(len(candidate_sensors)):
            if i in selected_sensors:
                continue
            covers_needed = sum(coverage[i, idx] for idx in need_coverage)
            if covers_needed > best_cover_count:
                best_cover_count = covers_needed
                best_sensor = i

        if best_sensor is None:
            print("Warning: Cannot cover all points k times with given candidates.")
            break

        selected_sensors.append(best_sensor)
        for idx in range(len(points)):
            if coverage[best_sensor, idx]:
                coverage_counts[idx] += 1
                if coverage_counts[idx] >= k and idx in uncovered_points:
                    uncovered_points.remove(idx)

    return selected_sensors

# Example data
N = 13
points = np.array([[x, y] for x in range(N) for y in range(N)])
step = 3
candidate_sensors = np.array([[x, y] for x in range(0, N, step) for y in range(0, N, step)])


sensor_range = 7
k = 3

selected = greedy_k_coverage(candidate_sensors, points, sensor_range, k)
num_selected = len(selected)
print(f"Number of selected sensors: {num_selected}")
# Visualization
plt.figure(figsize=(8, 8))
plt.scatter(points[:, 0], points[:, 1], c='blue', s=20, label='Points to cover')

# Candidate sensors (all)
plt.scatter(candidate_sensors[:, 0], candidate_sensors[:, 1], marker='s', facecolors='none', edgecolors='gray', s=100, label='Candidate sensors')

# Selected sensors
selected_coords = candidate_sensors[selected]
plt.scatter(selected_coords[:, 0], selected_coords[:, 1], marker='s', color='red', s=100, label='Selected sensors')

# Draw sensor coverage circles
for sensor in selected_coords:
    circle = plt.Circle(sensor, sensor_range, color='red', alpha=0.2)
    plt.gca().add_patch(circle)

plt.title(f'Greedy k-Coverage (k={k}) Sensor Selection')
plt.xlabel('X')
plt.ylabel('Y')
plt.axis('equal')
plt.legend()
plt.grid(True)
plt.show()

