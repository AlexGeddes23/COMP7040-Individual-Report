# robot simulator
import math
import time

import numpy as np

from frame2d import Frame2D
from localisation import wrap, measurements, landmark_observations, local_rotation
from navigation import visible_path_clear

# robot constants
robot_radius_mm = 35.0
cliff_radius_mm = 10.0

# rescue manipulation model (mm, degrees)
PICKUP_OFFSET_MM = 70.0
MANIPULATION_TIME_S = 1.0
DROP_OFFSET_MM = 70.0
DROP_HALF_WIDTH_MM = 22.0
DROP_CLEARANCE_MM = 32.0


class SimulatedRobot:
    def __init__(self, seed, width_mm, height_mm, motion_noise, odometry_noise,
        measurement_noise, start_pose=(0.0, 0.0, 0.0), speed_mmps=35.0,
        turn_speed_degps=45.0, observation_time_s=0.5):
        # camera model
        self.camera_range_mm = 350.0
        self.camera_half_angle_deg = 20.0
        self.camera_ray_increment_deg = 2.0
        self.speed_mmps = self.drive_max_speed = speed_mmps
        self.turn_speed_degps = self.turn_max_speed = turn_speed_degps
        self.observation_time_s = observation_time_s
        self.rotation_deg = 0.0
        self.motion_noise = motion_noise
        self.odometry_noise = odometry_noise
        self.measurement_noise = measurement_noise
        self.seed = seed
        self.width_mm = width_mm
        self.height_mm = height_mm
        self.rng = np.random.default_rng(seed)
        self.start_pose = tuple(start_pose)
        self.x, self.y, self.heading = self.start_pose
        self.cubes = {}
        # rescue: store the carried cube separately from static landmarks
        self.ignored_cube = None
        self.ignored_cubes = set()
        self.held = None
        self.walls = {}
        self.landmarks = {}
        self.pending_landmarks = {}
        self.cliffs = []
        self.deadline = math.inf
        self.distance_mm = 0.0
        self.collision_stops = 0
        self.motion_time_s = 0.0
        self.observation_elapsed_s = 0.0
        self.computation_deadline = math.inf
        self.diagnostics = []
        self.trajectory = [(self.x, self.y, self.heading)]

    def set_environment(self, cubes, walls, cliffs):
        # assign landmarks and cliffs to the simulated environment
        self.cubes = dict(cubes)
        self.walls = {}
        for index, wall in enumerate(walls):
            self.walls[('wall', index + 1)] = wall
        self.landmarks = {**self.cubes, **self.walls}
        self.cliffs = list(cliffs)
        self.pending_landmarks.clear()

    def world_to_map(self, x, y):
        # transform world coordinates into the initial robot frame
        start_x, start_y, start_heading = self.start_pose
        dx, dy = x - start_x, y - start_y
        c, s = math.cos(start_heading), math.sin(start_heading)
        return c * dx + s * dy, -s * dx + c * dy

    def map_to_world(self, x, y):
        # transform map coordinates into tabletop coordinates
        start_x, start_y, start_heading = self.start_pose
        c, s = math.cos(start_heading), math.sin(start_heading)
        return start_x + c * x - s * y, start_y + s * x + c * y

    def validate_start_pose(self):
        # check initial physical clearance
        if not all(math.isfinite(value) for value in self.start_pose):
            raise ValueError('slam start pose must be finite')
        if (abs(self.x) + robot_radius_mm >= self.width_mm / 2
            or abs(self.y) + robot_radius_mm >= self.height_mm / 2):
            raise ValueError('slam start pose too close to tabletop edge')
        position = (self.x, self.y)
        for landmark in self.landmarks.values():
            if self.intersects(position, position, landmark, robot_radius_mm):
                raise ValueError('slam start pose too close to landmark')
        for cliff in self.cliffs:
            if self.intersects(position, position, cliff, robot_radius_mm):
                raise ValueError('slam start pose too close to cliff')

    def intersects(self, start, end, landmark, margin=0.0):
        # segment intersection in local coordinates
        x, y, angle, thickness, width = landmark
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)
        rotation = np.array([[cos_angle, sin_angle], [-sin_angle, cos_angle]])
        a = rotation @ (np.array(start) - [x, y])
        b = rotation @ (np.array(end) - [x, y])
        low, high = 0.0, 1.0
        for axis, half in enumerate((thickness / 2 + margin, width / 2 + margin)):
            delta = b[axis] - a[axis]
            if abs(delta) < 1e-12:
                if abs(a[axis]) > half:
                    return False
            else:
                t1 = (-half - a[axis]) / delta
                t2 = (half - a[axis]) / delta
                low = max(low, min(t1, t2))
                high = min(high, max(t1, t2))
                if low > high:
                    return False
        return True

    def cliff_cells(self, grid, include_cell_area=False):
        # find cliff cells
        cells = np.zeros_like(grid.gridData, dtype=bool)
        x = grid.gridStart.x + np.arange(grid.gridSizeX) * grid.gridStepSize
        y = grid.gridStart.y + np.arange(grid.gridSizeY) * grid.gridStepSize
        world_x, world_y = self.map_to_world(x[:, None], y[None, :])
        for cliff in self.cliffs:
            cx, cy, angle, thickness, width = cliff
            c, s = math.cos(angle), math.sin(angle)
            dx = world_x - cx
            dy = world_y - cy
            margin = 0.0
            if include_cell_area:
                relative_angle = angle - self.start_pose[2]
                margin = grid.gridStepSize * (abs(math.cos(relative_angle))
                    + abs(math.sin(relative_angle))) / 2
            inside_x = abs(c * dx + s * dy) <= thickness / 2 + margin
            inside_y = abs(-s * dx + c * dy) <= width / 2 + margin
            cells |= inside_x & inside_y
        return cells

    def record_pose(self, particle_filter):
        # record pose errors against ground truth
        particle = particle_filter.representative()
        pose = particle.pose()
        true_x, true_y = self.world_to_map(self.x, self.y)
        true_heading = wrap(self.heading - self.start_pose[2])
        error = math.hypot(pose.x() - true_x, pose.y() - true_y)
        heading_error = math.degrees(wrap(pose.angle() - true_heading))
        self.diagnostics.append((error, heading_error))


    def clock(self):
        return self.motion_time_s + self.observation_elapsed_s

    def expired(self, deadline):
        return self.clock() >= deadline - 1e-9 or time.monotonic() >= self.computation_deadline

    def visible_landmarks(self):
        # determine visible landmarks at the current pose
        cubes = {}
        walls = {}
        cos_heading = math.cos(self.heading)
        sin_heading = math.sin(self.heading)
        for landmark_id, landmark in self.landmarks.items():
            # rescue: ignore the manipulated cube in camera observations
            if landmark_id == self.ignored_cube:
                continue
            x, y, angle, thickness, width = landmark
            dx, dy = x - self.x, y - self.y
            relative_x = cos_heading * dx + sin_heading * dy
            relative_y = -sin_heading * dx + cos_heading * dy
            if math.hypot(dx, dy) > self.camera_range_mm:
                continue
            if abs(math.atan2(relative_y, relative_x)) > math.radians(self.camera_half_angle_deg):
                continue
            occluded = False
            for other_id, other in self.landmarks.items():
                if other_id != landmark_id and self.intersects((self.x, self.y), (x, y), other):
                    occluded = True
                    break
            if occluded:
                continue
            pose = Frame2D.fromXYA(relative_x, relative_y, wrap(angle - self.heading))
            if landmark_id in self.cubes:
                cubes[landmark_id] = pose
            else:
                walls[landmark_id] = {'pose': pose, 'thickness_mm': thickness, 'width_mm': width}
        return {'visible_cubes': cubes, 'visible_walls': walls}

    def record_landmarks(self, observation=None):
        # keep the latest detection of each landmark during motion
        if observation is None:
            observation = self.visible_landmarks()
        seen = (self.x, self.y, self.heading)
        for landmark_id, kind, pose, dimensions in landmark_observations(observation):
            self.pending_landmarks[landmark_id] = (kind, pose, dimensions, seen)

    def observe(self, safety_only=False):
        # charge observation time only for full observations
        if not safety_only:
            if self.expired(self.deadline):
                return None
            remaining_s = self.deadline - self.clock()
            if remaining_s < self.observation_time_s - 1e-9:
                self.observation_elapsed_s += remaining_s
                return None
            self.observation_elapsed_s += min(remaining_s, self.observation_time_s)
        observation = self.visible_landmarks()
        self.record_landmarks(observation)
        if not safety_only:
            # express retained detections in the current robot frame
            observation = {'visible_cubes': {}, 'visible_walls': {}, 'observation_positions': {}}
            c, s = math.cos(self.heading), math.sin(self.heading)
            for landmark_id, (kind, pose, dimensions, seen) in self.pending_landmarks.items():
                # rescue: do not reintroduce a moving cube from a retained detection
                if landmark_id == self.ignored_cube:
                    continue
                dx, dy = seen[0] - self.x, seen[1] - self.y
                x, y = c * dx + s * dy, -s * dx + c * dy
                heading = wrap(seen[2] - self.heading)
                observation['observation_positions'][landmark_id] = (x, y, heading)
                c_seen, s_seen = math.cos(heading), math.sin(heading)
                relative = Frame2D.fromXYA(x + c_seen * pose.x() - s_seen * pose.y(),
                    y + s_seen * pose.x() + c_seen * pose.y(), wrap(pose.angle() + heading))
                if kind == 'cube':
                    observation['visible_cubes'][landmark_id] = relative
                else:
                    observation['visible_walls'][landmark_id] = {'pose': relative,
                        'thickness_mm': dimensions[0], 'width_mm': dimensions[1]}
            self.pending_landmarks.clear()
        cubes = observation['visible_cubes']
        walls = observation['visible_walls']
        cliff_active = self.cliff_detected()
        observation.update(cliff_detected=cliff_active, cliff_active=cliff_active,
            cliff_events=getattr(self, 'cliff_events', 0))
        if self.measurement_noise:
            # sample measurement noise
            for landmark_id, kind, dimensions, z, covariance in measurements(observation):
                noisy = z + self.rng.multivariate_normal(np.zeros(3), covariance)
                pose = Frame2D.fromXYA(noisy[0], noisy[1], wrap(noisy[2]))
                if kind == 'cube':
                    cubes[landmark_id] = pose
                else:
                    walls[landmark_id]['pose'] = pose
        return observation

    def cliff_detected(self):
        # check tabletop edge
        x = self.x + 20 * math.cos(self.heading)
        y = self.y + 20 * math.sin(self.heading)
        if abs(x) >= self.width_mm / 2 - 20 or abs(y) >= self.height_mm / 2 - 20:
            return True
        # check internal cliffs
        for cliff in self.cliffs:
            if self.intersects((x, y), (x, y), cliff):
                return True
        return False

    def turn(self, angle_rad):
        # simulate rotation and noisy odometry
        self.motion_stop = 'completed'
        if self.expired(self.deadline) or angle_rad == 0 or self.cliff_detected():
            self.motion_stop = 'turn_not_started'
            return 0.0
        actual = angle_rad
        if self.motion_noise:
            actual += self.rng.normal(0, math.radians(2))
        speed = math.radians(self.turn_speed_degps)
        max_angle = max(0.0, self.deadline - self.clock()) * speed
        if abs(actual) > max_angle:
            self.motion_stop = 'deadline'
        actual = float(np.clip(actual, -max_angle, max_angle))
        # stop a turn if the cliff sensor detects a hole during rotation
        travelled = 0.0
        sign = 1 if actual >= 0 else -1
        self.record_landmarks()
        while abs(travelled) < abs(actual) and not self.expired(self.deadline):
            step = sign * min(math.radians(2), abs(actual - travelled))
            self.heading = wrap(self.heading + step)
            travelled += step
            self.motion_time_s += abs(step) / speed
            self.record_landmarks()
            if self.cliff_detected():
                self.motion_stop = 'cliff'
                self.cliff_events = getattr(self, 'cliff_events', 0) + 1
                break
        if abs(travelled) < abs(actual) and self.motion_stop != 'cliff':
            self.motion_stop = 'deadline'
        actual = travelled
        self.rotation_deg += abs(math.degrees(actual))
        self.trajectory.append((self.x, self.y, self.heading))
        if self.odometry_noise:
            actual += self.rng.normal(0, math.radians(1))
        return wrap(actual)

    def translate(self, distance_mm, reverse=False, escape=False):
        self.motion_stop = 'completed'
        if distance_mm <= 0 or self.expired(self.deadline):
            self.motion_stop = 'translation_not_started'
            return 0.0
        # perturb the commanded distance independently of the returned odometry
        target = distance_mm
        if self.motion_noise:
            target = max(0.0, target + self.rng.normal(0, 0.03 * target))
        sign = -1 if reverse else 1
        speed = min(self.speed_mmps, 30.0) if reverse else self.speed_mmps
        travelled = 0.0
        previous_cliff = self.cliff_detected()
        if reverse:
            self.record_landmarks()
        while travelled < target and not self.expired(self.deadline):
            if not reverse:
                if self.cliff_detected():
                    self.motion_stop = 'cliff'
                    break
                if not visible_path_clear(self.observe(safety_only=True), target - travelled, escape, self.ignored_cubes):
                    self.motion_stop = 'visible_landmark_clearance'
                    break
            step = min(2.0, target - travelled, max(0.0, self.deadline - self.clock()) * speed)
            if step <= 0:
                self.motion_stop = 'deadline'
                break
            x = self.x + sign * step * math.cos(self.heading)
            y = self.y + sign * step * math.sin(self.heading)
            # ground truth is independent of estimated planning geometry
            blocked = abs(x) > self.width_mm / 2 - cliff_radius_mm or abs(y) > self.height_mm / 2 - cliff_radius_mm
            blocked |= any(self.intersects((self.x, self.y), (x, y), cliff, cliff_radius_mm) for cliff in self.cliffs)
            blocked |= any(self.intersects((self.x, self.y), (x, y), landmark, robot_radius_mm)
                           for key, landmark in self.landmarks.items() if key not in self.ignored_cubes)
            if blocked:
                self.motion_stop = 'ground_truth_collision_stop'
                self.collision_stops += 1
                break
            self.x, self.y = x, y
            travelled += step
            self.motion_time_s += step / speed
            # forward safety checks record detections at the start of each step
            if reverse:
                self.record_landmarks()
            cliff = self.cliff_detected()
            # stop on a new cliff event while allowing reverse from an active cliff
            if cliff and not previous_cliff:
                self.motion_stop = 'cliff'
                self.cliff_events = getattr(self, 'cliff_events', 0) + 1
                break
            previous_cliff = cliff
        if travelled < target and self.motion_stop == 'completed':
            self.motion_stop = 'deadline'
        # retain the final viewpoint even if the last step stopped motion
        if travelled > 0 and not reverse:
            self.record_landmarks()
        self.distance_mm += travelled
        self.trajectory.append((self.x, self.y, self.heading))
        if self.odometry_noise and travelled > 0:
            travelled += self.rng.normal(0, 0.02 * travelled)
        return max(0.0, travelled)

    def drive(self, distance_mm, escape=False):
        return self.translate(distance_mm, escape=escape)

    def reverse(self, distance_mm):
        return self.translate(distance_mm, reverse=True)

    # rescue: idealised pickup and placement operations
    def carrying(self):
        return self.held is not None

    def relative_motion(self, start):
        return start.inverse().mult(Frame2D.fromXYA(self.x, self.y, self.heading))

    def manipulation_time(self):
        remaining = max(0.0, self.deadline - self.clock())
        self.motion_time_s += min(remaining, MANIPULATION_TIME_S)
        return not self.expired(self.deadline) and not self.cliff_detected()

    def pickup_cube(self, cube_id):
        # approximate the SDK approach; return net ground-truth pose change
        if cube_id not in self.visible_landmarks()['visible_cubes']:
            return Frame2D(), True
        start = Frame2D.fromXYA(self.x, self.y, self.heading)
        cube = self.cubes[cube_id]
        self.ignored_cube = cube_id
        dx, dy = cube[0] - self.x, cube[1] - self.y
        self.turn(wrap(math.atan2(dy, dx) - self.heading))
        distance = max(0.0, math.hypot(dx, dy) - PICKUP_OFFSET_MM)
        self.drive(distance)
        completed = self.manipulation_time()
        succeeded = completed and math.hypot(cube[0] - self.x, cube[1] - self.y) <= PICKUP_OFFSET_MM + 8
        if succeeded:
            self.held = (cube_id, cube)
            del self.cubes[cube_id]
            del self.landmarks[cube_id]
        return self.relative_motion(start), completed

    def place_cube(self, cube_id):
        if not self.carrying():
            return Frame2D(), True
        if not self.manipulation_time():
            return Frame2D(), False
        _, cube = self.held
        x = self.x + DROP_OFFSET_MM * math.cos(self.heading)
        y = self.y + DROP_OFFSET_MM * math.sin(self.heading)
        if (abs(x) + DROP_HALF_WIDTH_MM >= self.width_mm / 2
                or abs(y) + DROP_HALF_WIDTH_MM >= self.height_mm / 2):
            return Frame2D(), True
        obstacles = [landmark for key, landmark in self.landmarks.items()
                     if key not in self.ignored_cubes]
        for landmark in obstacles + self.cliffs:
            if self.intersects((x, y), (x, y), landmark, DROP_CLEARANCE_MM):
                return Frame2D(), True
        self.cubes[cube_id] = self.landmarks[cube_id] = (x, y, self.heading, *cube[3:])
        self.held = None
        return Frame2D(), not self.expired(self.deadline)

    def release_observation(self, cube_id):
        # discard detections made before manipulation
        self.pending_landmarks.pop(cube_id, None)
        self.ignored_cube = None

