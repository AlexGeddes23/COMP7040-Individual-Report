# geometry, path search and destination selection
import heapq
import math

import numpy as np

from localisation import local_rotation, wrap, landmark_observations

# navigation and recovery clearances (mm)
CLEARANCE = 50.0
WAYPOINT_CLEARANCE = 80.0
WAYPOINT_BUFFER = 20.0
PLANNING_CLEARANCE = WAYPOINT_CLEARANCE + WAYPOINT_BUFFER
RECOVERY_CLEARANCE = WAYPOINT_CLEARANCE
RECOVERY_BUFFER = 20.0
RECOVERY_PLANNING_CLEARANCE = RECOVERY_CLEARANCE + RECOVERY_BUFFER
REVERSE_CLEARANCE = 40.0
REVERSE_DISTANCE = 30.0
MIN_WAYPOINT_DISTANCE_MM = 1

# numerical tolerance for a segment parallel to a rectangle edge
PARALLEL_TOLERANCE = 1e-12


def grid_index(grid, x, y):
    i = round((x - grid.gridStart.x) / grid.gridStepSize)
    j = round((y - grid.gridStart.y) / grid.gridStepSize)
    if 0 <= i < grid.gridSizeX and 0 <= j < grid.gridSizeY:
        return i, j
    return None


def cell_world(grid, cell):
    origin = np.array([grid.gridStart.x, grid.gridStart.y])
    return origin + np.array(cell) * grid.gridStepSize


# rescue: share sampled grid checks between path simplification and placement
def segment_allowed(grid, allowed, a, b, origin_cell=None):
    spacing = grid.gridStepSize / 2
    count = max(2, math.ceil(math.dist(a, b) / spacing) + 1)
    for point in np.linspace(a, b, count):
        cell = grid_index(grid, *point)
        if cell is None or (cell != origin_cell and not allowed[cell]):
            return False
    return True


def intersects(a, b, half):
    # intersect the segment with the rectangle bounds
    a = np.asarray(a)
    b = np.asarray(b)
    direction = b - a
    low = 0.0
    high = 1.0
    for axis in range(2):
        if abs(direction[axis]) < PARALLEL_TOLERANCE:
            if abs(a[axis]) > half[axis]:
                return False
        else:
            t1 = (-half[axis] - a[axis]) / direction[axis]
            t2 = (half[axis] - a[axis]) / direction[axis]
            entry, exit = sorted((t1, t2))
            low = max(low, entry)
            high = min(high, exit)
    return low <= high


def landmark_intersects(landmark, a, b, margin=0.0):
    # express the segment in the landmark frame before checking intersection
    rotation = local_rotation(landmark.mean[2])
    centre = landmark.mean[:2]
    start = rotation @ (a - centre)
    end = rotation @ (b - centre)
    half = np.asarray(landmark.dimensions) / 2 + margin
    return intersects(start, end, half)


def box_clear(a, b, half, escape=False, margin=CLEARANCE):
    # during recovery, do not move closer to a nearby rectangle
    if escape and np.all(np.abs(a) <= half + RECOVERY_CLEARANCE):
        nearest = np.clip(a, -half, half)
        if (a - nearest) @ (b - a) < 0:
            return False
    if not intersects(a, b, half + margin):
        return True
    # allow recovery to leave a clearance region without crossing the obstacle
    if not escape:
        return False
    if not np.all(np.abs(a) <= half + margin):
        return False
    if not np.any(np.abs(b) > half + margin):
        return False
    return not intersects(a, b, half)


def visible_path_clear(observation, distance, escape=False, ignored_cubes=()):
    # check visible landmarks in the robot frame
    for key, kind, pose, dimensions in landmark_observations(observation):
        if kind == 'cube' and key in ignored_cubes:
            continue
        rotation = local_rotation(pose.angle())
        a = rotation @ -np.array([pose.x(), pose.y()])
        b = a + rotation @ np.array([distance, 0.0])
        if not box_clear(a, b, np.asarray(dimensions) / 2, escape, CLEARANCE):
            return False
    return True


class MapGeometry:
    def __init__(self, particle, boundary=None, extra_clearance=0.0, ignored_cubes=()):
        # rescue: extra waypoint/recovery clearance and exclude delivered cubes
        self.extra_clearance = extra_clearance
        # cache landmark geometry for repeated clearance checks
        self.boxes = []
        self.landmark_boxes = []
        for key, landmark in particle.landmarks.items():
            if landmark.kind == 'cube' and key in ignored_cubes:
                continue
            centre = landmark.mean[:2]
            rotation = local_rotation(landmark.mean[2])
            half = np.asarray(landmark.dimensions) / 2
            box = (centre, rotation, half)
            self.boxes.append(box)
            if landmark.kind != 'cliff':
                self.landmark_boxes.append(box)
        # represent tabletop edges as rectangles with zero thickness
        if boundary is not None:
            for a, b in zip(boundary, np.roll(boundary, -1, axis=0)):
                d = b - a
                self.boxes.append(((a + b)/2, local_rotation(math.atan2(d[1], d[0])),
                                   np.array([np.linalg.norm(d) / 2, 0.0])))
        self.cliffs = np.asarray(list(particle.cliffs), dtype=float).reshape(-1, 2)

    def clear(self, a, b, escape=False, margin=CLEARANCE):
        # rescue: increase waypoint and recovery clearance, not normal transit clearance
        if escape or margin in (WAYPOINT_CLEARANCE, PLANNING_CLEARANCE,
                                RECOVERY_CLEARANCE, RECOVERY_PLANNING_CLEARANCE):
            margin += self.extra_clearance
        a, b = np.asarray(a), np.asarray(b)
        for centre, rotation, half in self.boxes:
            x, y = rotation @ (a - centre), rotation @ (b - centre)
            if not box_clear(x, y, half, escape, margin):
                return False
        if len(self.cliffs):
            d = b - a
            length = d @ d
            # project cliff points onto the finite segment
            if length:
                t = np.clip((self.cliffs - a) @ d / length, 0, 1)
            else:
                t = 0.0
            nearest = a + np.asarray(t)[..., None] * d
            near = np.linalg.norm(self.cliffs - nearest, axis=1) <= margin
            # allow escape only when leaving the cliff clearance region without moving closer
            if escape:
                start_near = np.linalg.norm(self.cliffs - a, axis=1) <= margin
                end_clear = np.linalg.norm(self.cliffs - b, axis=1) > margin
                moving_away = (a - self.cliffs) @ d >= 0
                leaving = start_near & end_clear & moving_away
                near &= ~leaving
            if np.any(near):
                return False
        return True

    def clearance(self, point):
        # distance to the nearest mapped obstacle surface or cliff point
        point = np.asarray(point)
        distance = math.inf
        for centre, rotation, half in self.boxes:
            local = rotation @ (point - centre)
            nearest = np.clip(local, -half, half)
            distance = min(distance, np.linalg.norm(local - nearest))
        if len(self.cliffs):
            distance = min(distance, np.min(np.linalg.norm(self.cliffs - point, axis=1)))
        return distance

    def reverse_clear(self, a, b):
        # check the reverse segment against landmarks only
        for centre, rotation, half in self.landmark_boxes:
            start = rotation @ (a - centre)
            end = rotation @ (b - centre)
            if intersects(start, end, half + REVERSE_CLEARANCE):
                return False
        return True

    def blocked(self, grid, margin=CLEARANCE):
        # mark cells within the clearance distance
        # rescue: keep transit cells at the normal clearance
        if margin in (WAYPOINT_CLEARANCE, PLANNING_CLEARANCE,
                      RECOVERY_CLEARANCE, RECOVERY_PLANNING_CLEARANCE):
            margin += self.extra_clearance
        i, j = np.indices(grid.gridData.shape)
        points = np.stack((grid.gridStart.x + i * grid.gridStepSize,
                           grid.gridStart.y + j * grid.gridStepSize), axis=-1)
        blocked = np.zeros(i.shape, dtype=bool)
        for centre, rotation, half in self.boxes:
            local_points = (points - centre) @ rotation.T
            inside = np.all(np.abs(local_points) <= half + margin, axis=-1)
            blocked |= inside
        for cliff in self.cliffs:
            blocked |= np.sum((points - cliff)**2, axis=-1) <= margin ** 2
        return blocked


def successors(state, allowed, turns):
    # generate adjacent cells without turning in transit-only cells
    u, incoming = state
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            direction = (dx, dy)
            if not (dx or dy):
                continue
            if not turns[u] and direction != incoming:
                continue
            v = (u[0] + dx, u[1] + dy)
            if not (0 <= v[0] < allowed.shape[0] and 0 <= v[1] < allowed.shape[1]):
                continue
            # prevent diagonal corner cutting
            if dx and dy:
                if not allowed[u[0] + dx, u[1]] or not allowed[u[0], u[1] + dy]:
                    continue
            yield v, direction, math.hypot(dx, dy)


def route_cells(state, parents):
    path = []
    while state is not None:
        path.append(state[0])
        state = parents[state]
    return path[::-1]


def shared_search(start, allowed, turns, edge, goals, expired=None, search_counts=None):
    # find shortest routes to all candidate destinations in a single search
    if start is None or not allowed[start] or not turns[start]:
        return {}, {}
    goals = set(goals)
    remaining = goals.copy()
    initial = (start, (0, 0))
    queue = [(0.0, initial)]
    costs = {initial: 0.0}
    parents = {initial: None}
    reached = {}
    while queue and remaining:
        if expired is not None and expired():
            break
        cost, state = heapq.heappop(queue)
        if cost != costs[state]:
            continue
        if search_counts is not None:
            search_counts['shared_expanded_states'] += 1
        u, incoming = state
        if u in remaining:
            reached[u] = state
            remaining.remove(u)
        # unexplored destinations can be reached but not passed through
        if not allowed[u]:
            continue
        for v, direction, step in successors(state, allowed, turns):
            if not allowed[v] and v not in goals:
                continue
            if turns[v] or v in goals:
                successor = (v, (0, 0))
            else:
                successor = (v, direction)
            new = cost + step
            if new < costs.get(successor, math.inf) and edge(u, v):
                costs[successor] = new
                parents[successor] = state
                heapq.heappush(queue, (new, successor))
    return reached, parents


def astar(start, goal, allowed, edge, heuristic=True, turn_allowed=None, search_counts=None):
    # only change direction at cells with planning clearance
    if turn_allowed is None:
        turn_allowed = allowed
    if (start is None or goal is None or not allowed[start] or not allowed[goal]
            or not turn_allowed[start] or not turn_allowed[goal]):
        return None
    initial = (start, (0, 0))
    queue = [(0.0, 0.0, initial)]
    costs = {initial: 0.0}
    parents = {initial: None}
    while queue:
        _, cost, state = heapq.heappop(queue)
        if cost != costs[state]:
            continue
        if search_counts is not None:
            search_counts['astar_expanded_states'] += 1
        u, incoming = state
        if u == goal:
            return route_cells(state, parents)
        for v, direction, step in successors(state, allowed, turn_allowed):
            if not allowed[v]:
                continue
            # retain the incoming direction only where further turns are forbidden
            if turn_allowed[v]:
                successor = (v, (0, 0))
            else:
                successor = (v, direction)
            new = cost + step
            if new < costs.get(successor, math.inf) and edge(u, v):
                costs[successor] = new
                parents[successor] = state
                remaining = 0.0
                if heuristic:
                    remaining = math.dist(v, goal)
                heapq.heappush(queue, (new + remaining, new, successor))
    return None


def simplify(points, clear):
    # find the shortest valid subsequence of waypoints
    costs = [0.0] + [math.inf]*(len(points) - 1)
    parents = [None] * len(points)
    for j in range(1, len(points)):
        for i in range(j):
            cost = costs[i] + math.dist(points[i], points[j])
            if cost < costs[j] and clear(points[i], points[j]):
                costs[j] = cost
                parents[j] = i
    if not math.isfinite(costs[-1]):
        return None
    path = []
    j = len(points) - 1
    while j is not None:
        path.append(points[j])
        j = parents[j]
    return path[::-1]


class Planner:
    def __init__(self, grid, geometry, explored, origin, search_counts=None):
        self.search_counts = search_counts
        self.grid = grid
        self.geometry = geometry
        self.origin = np.asarray(origin)
        # distinguish cells safe to pass through from cells safe to turn in
        self.blocked = geometry.blocked(grid, PLANNING_CLEARANCE)
        self.transit = ~geometry.blocked(grid) & explored
        self.allowed = ~self.blocked & explored
        self.cache = {}
        self.reached = None
        self.parents = None
        self.start = None
        # find a reachable starting cell with turning clearance
        if geometry.clear(origin, origin, margin=WAYPOINT_CLEARANCE):
            cells = []
            for x, y in np.argwhere(self.allowed):
                cells.append((x, y))
            cells.sort(key=lambda c: math.dist(origin, cell_world(grid, c)))
            for cell in cells:
                if geometry.clear(origin, cell_world(grid, cell)):
                    self.start = cell
                    break

    def candidate_cell(self, point):
        # rescue: snap an observed destination to a cell with turning clearance
        cell = grid_index(self.grid, *point)
        if cell is not None and self.allowed[cell]:
            return cell
        return None

    def edge(self, a, b):
        # reuse segment clearance checks in either direction
        key = tuple(sorted((a, b)))
        if key not in self.cache:
            self.cache[key] = self.geometry.clear(cell_world(self.grid, a), cell_world(self.grid, b))
        return self.cache[key]

    def search(self, candidates, expired=None):
        # only consider destinations with planning clearance
        goals = [cell for cell in candidates if not self.blocked[cell]]
        self.reached, self.parents = shared_search(self.start, self.transit,
            self.allowed, self.edge, goals, expired, self.search_counts)
        if self.search_counts is not None:
            self.search_counts['shared_reachable_candidates'] += len(self.reached)
            self.search_counts['shared_unreachable_candidates'] += len(goals) - len(self.reached)

    def route(self, goal, simplified=True, heuristic=True):
        if self.start is None:
            return None
        if goal is None or self.blocked[goal]:
            return None
        allowed = self.transit.copy()
        turns = self.allowed.copy()
        # allow an unexplored destination but keep intermediate cells explored
        allowed[goal] = turns[goal] = True
        if self.reached is None:
            cells = astar(self.start, goal, allowed, self.edge, heuristic, turns, self.search_counts)
        elif goal in self.reached:
            cells = route_cells(self.reached[goal], self.parents)
        else:
            return None
        if cells is None:
            return None
        # omit cells where turning is not allowed
        points = [self.origin]
        for cell in cells:
            if turns[cell]:
                points.append(cell_world(self.grid, cell))

        def shortcut(a, b):
            # sample shortcuts to ensure they remain in allowed cells
            origin_cell = grid_index(self.grid, *self.origin)
            return (segment_allowed(self.grid, allowed, a, b, origin_cell)
                    and self.geometry.clear(a, b))
        if simplified:
            points = simplify(points, shortcut)
        if points is None:
            return None
        for a, b in zip(points, points[1:]):
            if not self.geometry.clear(a, b):
                return None
        return points


def path_time(route, heading, speed, turn_speed):
    duration = 0.0
    for a, b in zip(route, route[1:]):
        if math.dist(a, b) == 0:
            continue
        # include the change in heading at each waypoint
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        duration += abs(wrap(angle - heading)) / math.radians(turn_speed) + math.dist(a, b) / speed
        heading = angle
    return duration, heading


def next_view(robot, cmap, explored, particle, context, local=True, frontier_only=False, planner=None):
    from exploration import camera_rays, best_view, candidate_views
    grid, settings = cmap.grid, cmap.settings
    origin = np.array([particle.x, particle.y])
    # rescue: allow exploration and destination navigation to share planner setup
    if planner is None:
        geometry = MapGeometry(particle, cmap.tabletop_corners)
        planner = Planner(grid, geometry, explored, origin, getattr(cmap, 'search_counts', None))
    geometry = planner.geometry
    if not geometry.clear(origin, origin, margin=WAYPOINT_CLEARANCE):
        return None, None
    rays = camera_rays(grid, robot)
    def score(route):
        duration, heading = path_time(route, particle.heading, robot.drive_max_speed, robot.turn_max_speed)
        return best_view(robot, grid, explored, *route[-1], heading, *rays, duration,
            robot.turn_max_speed, settings.increment_deg, settings.observation_time_s, settings.min_gain, context)
    heading = None
    value = 0.0
    if local and geometry.clear(origin, origin, margin=WAYPOINT_CLEARANCE):
        heading, value = score([origin])
    best = (None, None)
    if heading is not None:
        best = ([origin], heading)
    # find reachable destinations, then rank them by estimated direct travel cost
    ranked = []
    candidates = candidate_views(robot, cmap, explored, planner, context, frontier_only)
    if frontier_only:
        # exclude the current cell and destinations too close to require movement
        origin_cell = grid_index(grid, *origin)
        candidates = [cell for cell in candidates if cell != origin_cell
            and math.dist(origin, cell_world(grid, cell)) > MIN_WAYPOINT_DISTANCE_MM]
    planner.search(candidates, lambda: robot.expired(robot.deadline))
    for cell in candidates:
        if robot.expired(robot.deadline):
            break
        if cell not in planner.reached:
            continue
        angle, gain = score([origin, cell_world(grid, cell)])
        if angle is not None:
            ranked.append((gain, cell))
    # accept the first ranked route that improves on the best local view
    for _, cell in sorted(ranked, reverse=True):
        if robot.expired(robot.deadline):
            break
        route = planner.route(cell)
        if route is None:
            continue
        angle, gain = score(route)
        if angle is not None and gain > value:
            return route, angle
    return best
