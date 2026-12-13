# exploration and map updates
import math

import numpy as np

from frame2d import Frame2D
from localisation import landmark_observations, local_rotation, wrap
from navigation import grid_index, cell_world, intersects, landmark_intersects
from object2d import Object2D

# map and observation settings
MAP_TILE_MM = 500.0
MIN_MAP_RADIUS_MM = 350.0
CLIFF_OFFSET_MM = 20
OBSERVATION_DISTANCE_MM = 20.0
OBSERVATION_HEADING_DEG = 5
VISIBILITY_BATCH_SIZE = 64

# landmark revisit settings
REVISIT_DISTANCES_MM = (120.0, 220.0, 300.0)
REVISIT_INCREMENT_RAD = math.pi / 6
APPROACH_REOBSERVATION_DISTANCE_MM = 100
APPROACH_MARGIN_MM = 120.0


def tabletop_cliffs(corners, spacing_mm):
    corners = np.asarray(corners, dtype=float)
    cliffs = set()
    # sample each edge, including the closing edge
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        count = max(1, math.ceil(np.linalg.norm(b - a) / spacing_mm))
        for x, y in np.linspace(a, b, count, endpoint=False):
            cliffs.add((x, y))
    return cliffs


def rebuild_grid(cmap, particle):
    # keep the shared map consistent with the particle used for planning
    grid = cmap.grid
    # rebuild nominal occupancy for visibility; navigation uses a fixed margin
    grid.gridData[:] = particle_grid(grid, particle)
    if getattr(cmap, "tabletop_corners", None) is not None:
        for x, y in tabletop_cliffs(cmap.tabletop_corners, grid.gridStepSize):
            cell = grid_index(grid, x, y)
            if cell is not None:
                grid.gridData[cell] = grid.HOLE
    cmap.landmarks.clear()
    cmap.lightcube_ids = set()
    for landmark_id, landmark in particle.landmarks.items():
        x, y, heading = landmark.mean
        cmap.landmarks[landmark_id] = Object2D(Frame2D.fromXYA(float(x), float(y), float(heading)),
            *landmark.dimensions)
        if landmark.kind == 'cube':
            cmap.lightcube_ids.add(landmark_id)
    cmap.cliff_cells = set()
    for x, y in np.argwhere(grid.gridData == grid.HOLE):
        cmap.cliff_cells.add((x, y))


def particle_grid(grid, particle):
    # nominal representative map for visibility, not navigation inflation
    cells = np.full_like(grid.gridData, grid.FREE)
    i, j = np.indices(cells.shape)
    points = np.stack((grid.gridStart.x + i * grid.gridStepSize,
                       grid.gridStart.y + j * grid.gridStepSize), axis=-1)
    for landmark in particle.landmarks.values():
        rotation = local_rotation(landmark.mean[2])
        half = np.asarray(landmark.dimensions) / 2 + grid.gridStepSize / 2 * np.sum(abs(rotation), axis=1)
        cells[np.all(abs((points - landmark.mean[:2]) @ rotation.T) <= half, axis=-1)] = grid.OCCUPIED
    for x, y in particle.cliffs:
        cell = grid_index(grid, x, y)
        if cell is not None:
            cells[cell] = grid.HOLE
    return cells


def camera_rays(grid, robot):
    # sample camera bearings and ranges at half-cell intervals
    ray_count = round(2 * robot.camera_half_angle_deg / robot.camera_ray_increment_deg) + 1
    angles = np.deg2rad(np.linspace(-robot.camera_half_angle_deg, robot.camera_half_angle_deg, ray_count))
    distances = np.arange(grid.gridStepSize / 2, robot.camera_range_mm + 1.0, grid.gridStepSize / 2)
    ray_x = np.cos(angles)[:, None] * distances
    ray_y = np.sin(angles)[:, None] * distances
    return ray_x, ray_y


def visible_cells_batch(grid, cells, poses, ray_x, ray_y):
    # cast all rays for a batch of poses on the same particle map
    poses = np.asarray(poses).reshape(-1, 3)
    # broadcast pose coordinates over all camera rays and range samples
    x, y, heading = poses.T[:, :, None, None]
    c, s = np.cos(heading), np.sin(heading)
    i = np.rint((x + c * ray_x - s * ray_y - grid.gridStart.x) / grid.gridStepSize).astype(int)
    j = np.rint((y + s * ray_x + c * ray_y - grid.gridStart.y) / grid.gridStepSize).astype(int)
    # clip indices for safe array access but retain the original validity mask
    valid = (i >= 0) & (i < grid.gridSizeX) & (j >= 0) & (j < grid.gridSizeY)
    safe_i = np.clip(i, 0, grid.gridSizeX - 1)
    safe_j = np.clip(j, 0, grid.gridSizeY - 1)
    stop = ~valid | (cells[safe_i, safe_j] == grid.OCCUPIED)
    # include the first obstacle cell on each ray
    # use a cumulative stop mask so cells behind the first obstacle are excluded
    previous_stop = np.zeros_like(stop)
    previous_stop[..., 1:] = np.logical_or.accumulate(stop[..., :-1], axis=-1)
    visible = valid & ~previous_stop
    return i[visible], j[visible]


def visible_cells(grid, cells, x, y, heading, ray_x, ray_y):
    return visible_cells_batch(grid, cells, [(x, y, heading)], ray_x, ray_y)


def required_map_bounds(particle_filter, grid, robot):
    # maintain surrounding map space independently of heading
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    # reserve space around every pose hypothesis, not just the representative one
    for particle in particle_filter.particles:
        radius = max(MIN_MAP_RADIUS_MM, robot.camera_range_mm) + grid.gridStepSize
        xmin = min(xmin, particle.x - radius)
        xmax = max(xmax, particle.x + radius)
        ymin = min(ymin, particle.y - radius)
        ymax = max(ymax, particle.y + radius)
        for landmark in particle.landmarks.values():
            x, y, heading = landmark.mean
            # reserve space around the estimated landmark
            radius = math.hypot(*landmark.dimensions) / 2
            radius += grid.gridStepSize * 2
            xmin = min(xmin, x - radius)
            xmax = max(xmax, x + radius)
            ymin = min(ymin, y - radius)
            ymax = max(ymax, y + radius)
    return xmin, xmax, ymin, ymax


def expand_map(cmap, explored, bounds):
    # allow exploration beyond the initially allocated environment
    # grow the shared grid in 500 mm increments
    grid = cmap.grid
    tile_mm = MAP_TILE_MM
    tile_cells = round(tile_mm / grid.gridStepSize)
    xmin, xmax, ymin, ymax = bounds
    # calculate the number of whole tiles needed on each side
    left = max(0, math.ceil((grid.minX() - xmin) / tile_mm)) * tile_cells
    right = max(0, math.ceil((xmax - grid.maxX()) / tile_mm)) * tile_cells
    bottom = max(0, math.ceil((grid.minY() - ymin) / tile_mm)) * tile_cells
    top = max(0, math.ceil((ymax - grid.maxY()) / tile_mm)) * tile_cells
    if not any((left, right, bottom, top)):
        return False
    padding = ((left, right), (bottom, top))
    grid.gridData = np.pad(grid.gridData, padding, constant_values=grid.FREE)
    # shift the grid origin so existing cells retain their world coordinates
    grid.gridStart.x -= left * grid.gridStepSize
    grid.gridStart.y -= bottom * grid.gridStepSize
    grid.gridSizeX, grid.gridSizeY = grid.gridData.shape
    # resize the shared exploration array in place to preserve references
    expanded = np.pad(explored, padding, constant_values=False)
    explored.resize(expanded.shape, refcheck=False)
    explored[:] = expanded
    cmap.cliff_cells = {(i + left, j + bottom)
        for i, j in getattr(cmap, 'cliff_cells', set())}
    return True


def assimilate_observation(cmap, explored, particle_filter, observation, robot):
    # keep exploration evidence consistent with revised SLAM estimates
    # update landmark estimates before recalculating visibility
    particle_filter.sensor_update(observation)
    grid = cmap.grid
    expand_map(cmap, explored, required_map_bounds(particle_filter, grid, robot))
    for particle in particle_filter.particles:
        # project the cliff reading a short distance ahead of each pose hypothesis
        if observation['cliff_detected']:
            particle.cliffs.add((particle.x + CLIFF_OFFSET_MM * math.cos(particle.heading),
                particle.y + CLIFF_OFFSET_MM * math.sin(particle.heading)))
        # retain observation poses for retrospective visibility
        pose = (particle.x, particle.y, particle.heading)
        if not particle.observation_poses:
            particle.observation_poses.append(pose)
        else:
            last_x, last_y, last_heading = particle.observation_poses[-1]
            # retain a new viewpoint only after sufficient translation or rotation
            distance = math.hypot(particle.x - last_x, particle.y - last_y)
            heading_change = abs(wrap(particle.heading - last_heading))
            if distance >= OBSERVATION_DISTANCE_MM or heading_change >= math.radians(OBSERVATION_HEADING_DEG):
                particle.observation_poses.append(pose)
    # construct only the representative particle map
    particle = particle_filter.representative()
    rebuild_grid(cmap, particle)
    # include the current viewpoint even if it was not retained
    pose = (particle.x, particle.y, particle.heading)
    poses = particle.observation_poses
    if pose != poses[-1]:
        poses = poses + [pose]
    # replay visibility against the current representative map
    explored.fill(False)
    ray_x, ray_y = camera_rays(grid, robot)
    for x, y, heading in poses:
        cell = grid_index(grid, x, y)
        if cell is not None:
            explored[cell] = True
    # process poses in batches of 64 (memory usage)
    for start in range(0, len(poses), VISIBILITY_BATCH_SIZE):
        batch = poses[start:start + VISIBILITY_BATCH_SIZE]
        i, j = visible_cells_batch(grid, grid.gridData, batch, ray_x, ray_y)
        explored[i, j] = True
    if hasattr(cmap, 'landmark_observation_positions'):
        estimated = particle_filter.estimate()
        positions = observation.get('observation_positions', {})
        c, s = math.cos(estimated.angle()), math.sin(estimated.angle())
        for landmark_id, _, _, _ in landmark_observations(observation):
            # record the detection position rather than the processing position
            dx, dy, _ = positions.get(landmark_id, (0.0, 0.0, 0.0))
            x = estimated.x() + c * dx - s * dy
            y = estimated.y() + s * dx + c * dy
            cmap.landmark_observation_positions[landmark_id] = (x, y)
    if hasattr(robot, 'record_pose'):
        robot.record_pose(particle_filter)
    live_map = getattr(cmap, 'live_map', None)
    if live_map is not None:
        live_map.update(cmap, explored, particle_filter, particle)


def localisation_context(cmap, particle_filter):
    # increase the value of landmark revisits when localisation is uncertain
    settings = getattr(cmap, 'settings', None)
    if settings is None or settings.localisation_weight == 0:
        return None
    maximum = settings.localisation_weight
    position_ref = settings.localisation_position_threshold_mm
    heading_ref = settings.localisation_heading_threshold_deg
    separation = settings.landmark_reobservation_distance_mm
    landmark_ref = settings.landmark_reference_uncertainty_mm
    # scale revisit priority by the larger normalised pose uncertainty
    position_std, heading_std = particle_filter.pose_uncertainty()
    weight = maximum * min(1.0, max(position_std / position_ref, heading_std / heading_ref))
    landmarks = particle_filter.representative().landmarks
    records = []
    # favour reliable landmarks as localisation references
    for landmark_id, landmark in landmarks.items():
        variance = max(0.0, np.trace(landmark.covariance[:2, :2]))
        confidence = 1 / (1 + variance / landmark_ref ** 2)
        records.append((landmark.mean[:2], local_rotation(landmark.mean[2]),
            np.array(landmark.dimensions) / 2, confidence,
            cmap.landmark_observation_positions.get(landmark_id)))
    return weight, separation, records


def landmark_view_gains(robot, x, y, context):
    # reward viewpoints that can improve landmark estimates
    # predict centre visibility using nominal landmark rectangles
    if context is None or context[0] == 0:
        return []
    _, separation, records = context
    origin = np.array([x, y])
    gains = []
    for index, (centre, _, _, confidence, last) in enumerate(records):
        # reject targets outside camera range and discount recently observed viewpoints
        delta = centre - origin
        distance = np.linalg.norm(delta)
        if distance > robot.camera_range_mm or distance == 0:
            continue
        recency = 1.0
        if last is not None:
            recency = min(1.0, math.dist(origin, last) / separation)
        if recency == 0:
            continue
        occluded = False
        for other_index, (other, rotation, half, _, _) in enumerate(records):
            if index == other_index:
                # express the sight line in the frame of each potential occluder
                continue
            a = rotation @ (origin - other)
            b = rotation @ (centre - other)
            # intersect the parametric sight line with both rectangle slabs
            if intersects(a, b, half):
                occluded = True
                break
        if not occluded:
            # discount distant landmarks even when their centres are visible
            gain = confidence * recency / (1 + (distance / robot.camera_range_mm) ** 2)
            gains.append((math.atan2(delta[1], delta[0]), gain))
    return gains


def best_view(robot, grid, explored, x, y, heading, ray_x, ray_y, travel_time, turn_speed_degps,
    increment_deg, observation_time_s, min_gain, localisation=None):
    # balance exploration and localisation benefits against movement cost
    # select heading by information gain per second
    best_heading = None
    best_score = 0.0
    turn_speed = math.radians(turn_speed_degps)
    # include exact landmark bearings alongside regularly spaced headings
    landmark_gains = landmark_view_gains(robot, x, y, localisation)
    headings = [heading + math.radians(k * increment_deg) for k in range(math.ceil(360 / increment_deg))]
    headings.extend(bearing for bearing, _ in landmark_gains)
    for angle in headings:
        if robot.expired(robot.deadline):
            break
        # count unique unseen free cells so overlapping rays do not inflate gain
        i, j = visible_cells(grid, grid.gridData, x, y, angle, ray_x, ray_y)
        unseen = ~explored[i, j] & (grid.gridData[i, j] == grid.FREE)
        cell_ids = i[unseen] * grid.gridSizeY + j[unseen]
        gain = np.unique(cell_ids).size
        # add landmark gain only for bearings inside the camera field of view
        if localisation is not None:
            gain += localisation[0] * sum(value for bearing, value in landmark_gains
                if abs(wrap(bearing - angle)) <= math.radians(robot.camera_half_angle_deg))
        if gain < min_gain:
            # include travel, rotation and observation time in the score
            continue
        turn = wrap(angle - heading)
        duration = travel_time + abs(turn) / turn_speed + observation_time_s
        score = gain / duration
        if score > best_score:
            best_heading = angle
            best_score = score
    return best_heading, best_score


def update_after_motion(robot, particle_filter, cmap, explored, turn=0.0, distance=0.0):
    # propagate odometry before incorporating observations from the new pose
    if turn or distance:
        particle_filter.motion_update(turn, distance)
    observation = robot.observe()
    if observation is not None:
        assimilate_observation(cmap, explored, particle_filter, observation, robot)
    return observation


class LiveMap:
    def __init__(self, grid, target_cubes=3):
        # reuse plot artists to avoid rebuilding the display every cycle
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        self.cycle = 0
        self.target_cubes = target_cubes
        self.landmarks = {}
        # use cell edges rather than centres for the image extent
        step_mm = grid.gridStepSize
        xmin = grid.gridStart.x - step_mm / 2
        ymin = grid.gridStart.y - step_mm / 2
        xmax = xmin + grid.gridSizeX * step_mm
        ymax = ymin + grid.gridSizeY * step_mm
        plt.ion()
        self.fig = plt.figure('Cozmo FastSLAM', figsize=(8, 8))
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        ax = self.ax
        # assign distinct display colours to unknown, explored, occupied and cliff cells
        colours = ListedColormap(['lightgrey', 'white', 'dimgray', 'red'])
        self.image = ax.imshow(np.zeros_like(grid.gridData).T, origin='lower',
            extent=[xmin, xmax, ymin, ymax], cmap=colours, vmin=0, vmax=3,
            interpolation='nearest')
        self.robot = ax.scatter([], [], color='blue', s=60, zorder=5)
        self.heading = ax.arrow(0, 0, 45, 0, head_width=15, head_length=15,
            color='blue', length_includes_head=True, zorder=6)
        self.route, = ax.plot([], [], color='green', marker='o', linewidth=2,
            zorder=4, label='Planned route')
        ax.set_xlabel('X position (mm)')
        ax.set_ylabel('Y position (mm)')
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect('equal')
        legend = [Patch(facecolor=colour, edgecolor='black', label=label)
            for colour, label in [('lightgrey', 'Unexplored'), ('white', 'Explored'),
                ('dimgray', 'Occupied'), ('red', 'Cliff'), ('orange', 'Cube'),
                ('black', 'Wall'), ('blue', 'Robot')]]
        ax.legend(handles=legend + [self.route], loc='upper left', fontsize=8)
        ax.set_title('FastSLAM - Cycle 0\nCubes: 0 | Explored: 0% | ESS: 0')
        self.fig.tight_layout()

    def set_path(self, path):
        # clear the route artist when no route is active
        if path is None or len(path) == 0:
            self.route.set_data([], [])
        else:
            path = np.asarray(path)
            self.route.set_data(path[:, 0], path[:, 1])

    def update(self, cmap, explored, particle_filter, particle=None):
        from matplotlib.patches import Rectangle, Ellipse
        from matplotlib.transforms import Affine2D

        if particle is None:
            particle = particle_filter.representative()
        # encode map states with obstacles and cliffs taking precedence over exploration
        grid = cmap.grid
        display = np.zeros_like(grid.gridData, dtype=int)
        display[explored] = 1
        display[grid.gridData == grid.OCCUPIED] = 2
        display[grid.gridData == grid.HOLE] = 3
        self.image.set_data(display.T)
        ax = self.ax
        # update plot limits when the allocated grid expands
        extent = [grid.minX(), grid.maxX(), grid.minY(), grid.maxY()]
        if list(self.image.get_extent()) != extent:
            self.image.set_extent(extent)
            ax.set_xlim(extent[:2])
            ax.set_ylim(extent[2:])
        # remove landmarks absent from the representative particle
        for landmark_id in list(self.landmarks):
            if landmark_id not in particle.landmarks:
                for artist in self.landmarks.pop(landmark_id):
                    artist.remove()
        # create new landmarks and update existing artists
        for landmark_id, landmark in particle.landmarks.items():
            x, y, heading = landmark.mean
            size_x, size_y = landmark.dimensions
            colour = 'orange' if landmark.kind == 'cube' else 'black'
            if landmark_id not in self.landmarks:
                footprint = Rectangle((0, 0), size_x, size_y,
                    facecolor=colour, edgecolor='black', alpha=0.8)
                ellipse = Ellipse((x, y), 0, 0, facecolor='none',
                    edgecolor='darkorange', linestyle='--', linewidth=1.5)
                ax.add_patch(footprint)
                ax.add_patch(ellipse)
                arrow = ax.arrow(x, y, 25, 0, head_width=8, head_length=8,
                    color=colour, length_includes_head=True)
                label = landmark_id
                if landmark.kind == 'wall':
                    label = getattr(cmap, 'wall_markers', {}).get(landmark_id[1], landmark_id[1])
                text = ax.text(x + 15, y + 15, f'{landmark.kind} {label}', fontsize=8)
                self.landmarks[landmark_id] = footprint, ellipse, arrow, text
            footprint, ellipse, arrow, text = self.landmarks[landmark_id]
            # rotate the footprint about its centre before translating it into world coordinates
            footprint.set_bounds(-size_x / 2, -size_y / 2, size_x, size_y)
            # use covariance eigenvectors and eigenvalues for the uncertainty ellipse
            footprint.set_transform(Affine2D().rotate(heading).translate(x, y) + ax.transData)
            values, vectors = np.linalg.eigh(landmark.covariance[:2, :2])
            values = np.maximum(values, 0)
            major = vectors[:, 1]
            ellipse.set_center((x, y))
            ellipse.set_width(4 * math.sqrt(values[1]))
            ellipse.set_height(4 * math.sqrt(values[0]))
            ellipse.set_angle(math.degrees(math.atan2(major[1], major[0])))
            arrow.set_data(x=x, y=y, dx=25 * math.cos(heading), dy=25 * math.sin(heading))
            text.set_position((x + 15, y + 15))
        self.robot.set_offsets([[particle.x, particle.y]])
        self.heading.set_data(x=particle.x, y=particle.y,
            dx=45 * math.cos(particle.heading), dy=45 * math.sin(particle.heading))
        # show exploration coverage and particle weight degeneracy alongside the map
        ess = particle_filter.last_ess or particle_filter.effective_sample_size()
        ax.set_title(f'FastSLAM - Cycle {self.cycle}\n'
            f'Cubes: {len(cmap.lightcube_ids)}/{self.target_cubes} | '
            f'Explored: {100 * np.mean(explored):.1f}% | ESS: {ess:.1f}')
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def plot_map(cmap, explored, particle_filter, path=None):
    live_map = cmap.live_map
    live_map.set_path(path)
    live_map.update(cmap, explored, particle_filter)


def candidate_views(robot, cmap, explored, planner, context, include_explored=False):
    # unseen free cells adjacent to explored space, plus landmark revisit viewpoints
    grid = cmap.grid
    padded = np.pad(explored, 1)
    adjacent = np.zeros_like(explored)
    for i in range(3):
        for j in range(3):
            adjacent |= padded[i:i + grid.gridSizeX, j:j + grid.gridSizeY]
    blocked = planner.blocked
    frontier = adjacent & ~explored & ~blocked & (grid.gridData == grid.FREE)
    # during forced exploration, also consider safe viewpoints in explored space
    if include_explored:
        frontier |= planner.allowed & (grid.gridData == grid.FREE)
    candidates = set()
    for x, y in np.argwhere(frontier):
        candidates.add((x, y))
    if context is not None and context[0] > 0:
        _, separation, records = context
        for centre, _, _, _, last in records:
            for distance in REVISIT_DISTANCES_MM:
                for angle in np.arange(0, 2 * math.pi, REVISIT_INCREMENT_RAD):
                    point = centre + distance * np.array([math.cos(angle), math.sin(angle)])
                    cell = grid_index(grid, *point)
                    if cell is not None and planner.allowed[cell] and (last is None or math.dist(point, last) >= separation):
                        candidates.add(cell)
    return sorted(candidates)


def approach_heading(robot, pf, cmap, waypoint):
    # revisit a nearby obstacle before approaching it from a new position
    particle = pf.representative()
    origin = np.array([particle.x, particle.y])
    candidates = []
    for key, landmark in particle.landmarks.items():
        centre = landmark.mean[:2]
        distance = math.dist(centre, origin)
        angle = math.atan2(centre[1] - origin[1], centre[0] - origin[0])
        last = cmap.landmark_observation_positions.get(key)
        attempted = cmap.approach_observation_attempts.get(key)
        if not 0 < distance <= robot.camera_range_mm or abs(wrap(angle - particle.heading)) <= math.radians(robot.camera_half_angle_deg):
            continue
        if any(p is not None and math.dist(origin, p) < APPROACH_REOBSERVATION_DISTANCE_MM for p in (last, attempted)):
            continue
        if not landmark_intersects(landmark, origin, waypoint, APPROACH_MARGIN_MM):
            continue
        if any(landmark_intersects(other, origin, centre) for other_key, other in particle.landmarks.items() if other_key != key):
            continue
        candidates.append((distance, key, angle))
    if candidates:
        _, key, angle = min(candidates, key=lambda item:item[0])
        cmap.approach_observation_attempts[key] = tuple(origin)
        return angle
    return None
