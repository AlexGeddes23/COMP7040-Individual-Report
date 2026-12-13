#!/usr/bin/env python3
# robot interface and SLAM loop
import math
import threading
import time

import numpy as np

from cmap import Coord2D, OccupancyGrid, CozmoMap
from exploration import (
    LiveMap, plot_map, expand_map, rebuild_grid, update_after_motion,
    localisation_context, approach_heading
)
from frame2d import Frame2D
from localisation import ParticleFilter, wrap
from navigation import (
    MapGeometry, Planner, next_view, visible_path_clear, CLEARANCE,
    RECOVERY_CLEARANCE, RECOVERY_PLANNING_CLEARANCE, WAYPOINT_CLEARANCE,
    REVERSE_DISTANCE, MIN_WAYPOINT_DISTANCE_MM
)

import cozmoclad
def _skip(*args, **kwargs):
	return None
cozmoclad.assert_clad_match = _skip
cozmoclad.__build_version__ = "00000.00000.00000"

# SLAM settings
duration_s = 600.0
particle_count = 500
show_map = True
tabletop_corners = None

# initial map settings (mm)
INITIAL_GRID_ORIGIN = -490.0
GRID_STEP_MM = 20.0
INITIAL_GRID_CELLS = 50
TABLETOP_PADDING_MM = 40

# recovery settings
RECOVERY_INCREMENT_DEG = 30
RECOVERY_DISTANCES_MM = (100.0, 150.0, 50.0)
MIN_RECOVERY_MOTION_MM = 1
MAX_UNPRODUCTIVE_CYCLES = 6
MIN_EXPLORATION_GAIN_CELLS = 10
MAX_REPLANS = 3
MAX_RECOVERY_ATTEMPTS = 3
# rescue: limits for repeated navigation to a specified destination
MAX_ROUTE_STEPS = 30
GOAL_TOLERANCE = 22.0

# camera settings
CAMERA_RANGE_MM = 350.0
CAMERA_HALF_ANGLE_DEG = 20.0
CAMERA_RAY_INCREMENT_DEG = 2.0

# motor and observation settings
TURN_MAX_SPEED = 20.0
DRIVE_MAX_SPEED = 60.0
ACCELERATION = 200.0
SAMPLE_INTERVAL_S = 0.025
REVERSE_SPEED_MMPS = 30.0
GYRO_CALIBRATION_SAMPLES = 10
GYRO_CALIBRATION_INTERVAL_S = 0.05
OBSERVATION_WAIT_S = 0.5
TURN_TIMEOUT_SPEED_DEGPS = 30
MOTION_TIMEOUT_PADDING_S = 3

# rescue manipulation settings
MANIPULATION_TIMEOUT_S = 30.0
MANIPULATION_POLL_S = 0.05
MANIPULATION_CANCEL_TIMEOUT_S = 2.0


class SLAMSettings:
    def __init__(self, increment_deg=40.0, min_gain=5, observation_time_s=0.5):
        self.increment_deg = increment_deg
        self.min_gain = min_gain
        self.observation_time_s = observation_time_s
        self.localisation_weight = 30.0
        self.localisation_position_threshold_mm = 30.0
        self.localisation_heading_threshold_deg = 5.0
        self.landmark_reobservation_distance_mm = 50.0
        self.landmark_reference_uncertainty_mm = 30.0


def create_cozmo_walls(robot):
    from cozmo.objects import CustomObjectTypes, CustomObjectMarkers
    types = [
        CustomObjectTypes.CustomType01,
        CustomObjectTypes.CustomType02,
        CustomObjectTypes.CustomType03,
        CustomObjectTypes.CustomType04,
        CustomObjectTypes.CustomType05,
        CustomObjectTypes.CustomType06,
        CustomObjectTypes.CustomType07,
        CustomObjectTypes.CustomType08,
        CustomObjectTypes.CustomType09,
        CustomObjectTypes.CustomType10,
        CustomObjectTypes.CustomType11,
        CustomObjectTypes.CustomType12,
        CustomObjectTypes.CustomType13,
        CustomObjectTypes.CustomType14,
        CustomObjectTypes.CustomType15,
        CustomObjectTypes.CustomType16,
    ]
    markers = [
        CustomObjectMarkers.Circles2,
        CustomObjectMarkers.Diamonds2,
        CustomObjectMarkers.Hexagons2,
        CustomObjectMarkers.Triangles2,
        CustomObjectMarkers.Circles3,
        CustomObjectMarkers.Diamonds3,
        CustomObjectMarkers.Hexagons3,
        CustomObjectMarkers.Triangles3,
        CustomObjectMarkers.Circles4,
        CustomObjectMarkers.Diamonds4,
        CustomObjectMarkers.Hexagons4,
        CustomObjectMarkers.Triangles4,
        CustomObjectMarkers.Circles5,
        CustomObjectMarkers.Diamonds5,
        CustomObjectMarkers.Hexagons5,
        CustomObjectMarkers.Triangles5,
    ]
    walls = []
    wall_markers = {}
    for object_type, marker in zip(types, markers):
        if marker in [
            CustomObjectMarkers.Triangles2,
            CustomObjectMarkers.Triangles3,
            CustomObjectMarkers.Triangles4,
            CustomObjectMarkers.Triangles5,
            CustomObjectMarkers.Diamonds2,
            CustomObjectMarkers.Diamonds3,
            CustomObjectMarkers.Circles5,
            CustomObjectMarkers.Hexagons2
        ]:
            width_mm = 200
        else:
            width_mm = 300
        wall = robot.world.define_custom_wall(
            object_type, marker, width_mm, 60, 50, 50, True
        )
        if wall is None:
            raise RuntimeError(f'Failed to register wall {object_type}')
        walls.append(wall)
        wall_markers[object_type] = marker.name
    return walls, wall_markers


class CozmoRobotAdapter:
    def __init__(self, robot, camera_range_mm=CAMERA_RANGE_MM,
        camera_half_angle_deg=CAMERA_HALF_ANGLE_DEG,
        camera_ray_increment_deg=CAMERA_RAY_INCREMENT_DEG,
        turn_max_speed=TURN_MAX_SPEED, drive_max_speed=DRIVE_MAX_SPEED,
        acceleration=ACCELERATION, sample_interval=SAMPLE_INTERVAL_S, wall_types=()):
        import cozmo
        self.robot = robot
        self.camera_range_mm = camera_range_mm
        self.camera_half_angle_deg = camera_half_angle_deg
        self.camera_ray_increment_deg = camera_ray_increment_deg
        self.turn_max_speed = turn_max_speed
        self.drive_max_speed = drive_max_speed
        self.acceleration = acceleration
        self.sample_interval = sample_interval
        self.wall_types = wall_types
        self.visible_landmarks = {}
        self.pending_landmarks = {}
        self.landmark_lock = threading.Lock()
        # rescue: exclude a cube during manipulation
        self.ignored_cube = None
        self.ignored_cubes = set()
        self.deadline = math.inf
        self.cliff_seen = False
        self.cliff_active = robot.is_cliff_detected
        robot.add_event_handler(cozmo.objects.EvtObjectObserved, self.on_landmark_observed)
        robot.add_event_handler(cozmo.objects.EvtObjectDisappeared, self.on_landmark_disappeared)
        robot.add_event_handler(cozmo.robot.EvtRobotStateUpdated, self.on_robot_state_updated)
        robot.enable_stop_on_cliff(True)
        robot.stop_all_motors()
        # estimate gyro bias while the robot is stationary
        readings = []
        for _ in range(GYRO_CALIBRATION_SAMPLES):
            self._safe()
            readings.append(self._angular_speed())
            time.sleep(GYRO_CALIBRATION_INTERVAL_S)
        self.gyro_bias = sum(readings) / len(readings)

    def clock(self):
        return time.monotonic()

    def expired(self, deadline):
        return self.clock() >= deadline

    def cliff_detected(self):
        return self.robot.is_cliff_detected

    def _safe(self):
        if self.robot.is_picked_up or self.robot.is_falling:
            self.robot.stop_all_motors()
            raise RuntimeError('Robot lifted or falling; localisation invalid')

    def _angular_speed(self):
        return self.robot.gyro.z

    def _linear_speed(self):
        return (self.robot.left_wheel_speed.speed_mmps + self.robot.right_wheel_speed.speed_mmps) / 2

    def on_landmark_observed(self, evt, obj, **kwargs):
        import cozmo
        if isinstance(obj, cozmo.objects.LightCube):
            record = ('visible_cubes', obj.cube_id, obj.pose, None, None)
        elif isinstance(obj, cozmo.objects.CustomObject) and obj.object_type in self.wall_types:
            record = ('visible_walls', ('wall', obj.object_type), obj.pose, obj.x_size_mm, obj.y_size_mm)
        else:
            return
        kind, key, pose, thickness, width = record
        seen_pose = self.robot.pose
        if pose is not None and seen_pose.is_comparable(pose):
            # snapshot the landmark and robot poses at detection
            record = (kind, key, Frame2D.fromPose(pose), thickness, width,
                seen_pose, Frame2D.fromPose(seen_pose))
            with self.landmark_lock:
                if kind == 'visible_cubes' and key == self.ignored_cube:
                    return
                self.visible_landmarks[obj.object_id] = record
                self.pending_landmarks[key] = record

    def on_landmark_disappeared(self, evt, obj, **kwargs):
        # retain pending detections even after the landmark disappears
        with self.landmark_lock:
            self.visible_landmarks.pop(obj.object_id, None)

    def on_robot_state_updated(self, evt, **kwargs):
        active = self.robot.is_cliff_detected
        # retain new cliff events even if the sensor clears before observation
        if active and not self.cliff_active:
            self.cliff_seen = True
        self.cliff_active = active

    def observe(self, safety_only=False):
        self._safe()
        if not safety_only:
            remaining = max(0.0, self.deadline - self.clock())
            time.sleep(min(OBSERVATION_WAIT_S, remaining))
        robot_pose = self.robot.pose
        active = self.cliff_detected()
        observation = {
            'cliff_detected': active or self.cliff_seen,
            'cliff_active': active,
            'visible_cubes': {},
            'visible_walls': {},
            'observation_positions': {}
        }
        # clear recorded cliff events only after a full observation
        if not safety_only:
            self.cliff_seen = False
        # consume pending detections only during a full observation
        with self.landmark_lock:
            landmarks = {record[1]: record for record in self.visible_landmarks.values()}
            if not safety_only:
                landmarks.update(self.pending_landmarks)
                self.pending_landmarks.clear()
        # convert landmark and detection poses into the current robot frame
        heading = robot_pose.rotation.angle_z.radians
        c, s = math.cos(heading), math.sin(heading)
        for kind, key, pose, thickness, width, seen_pose, seen in landmarks.values():
            # rescue: do not use a moving cube for localisation
            if kind == 'visible_cubes' and key == self.ignored_cube:
                continue
            if not robot_pose.is_comparable(seen_pose):
                continue
            dx, dy = pose.x() - robot_pose.position.x, pose.y() - robot_pose.position.y
            relative = Frame2D.fromXYA(c * dx + s * dy, -s * dx + c * dy, wrap(pose.angle() - heading))
            if not safety_only:
                dx, dy = seen.x() - robot_pose.position.x, seen.y() - robot_pose.position.y
                observation['observation_positions'][key] = (
                    c * dx + s * dy, -s * dx + c * dy, wrap(seen.angle() - heading))
            if kind == 'visible_cubes':
                observation[kind][key] = relative
            else:
                observation[kind][key] = {
                    'pose': relative,
                    'thickness_mm': thickness,
                    'width_mm': width
                }
        return observation

    def _move(self, amount, turning=False, reverse=False, escape=False):
        # integrate odometry at fixed motor speed
        self._safe()
        if not amount or self.expired(self.deadline) or (not reverse and self.cliff_detected()):
            return 0.0
        sign = 1
        if reverse or amount < 0:
            sign = -1
        if turning:
            speed = self.turn_max_speed
            def reading():
                return self._angular_speed() - self.gyro_bias
            timeout_speed = math.radians(TURN_TIMEOUT_SPEED_DEGPS)
            left = -sign * speed
            right = sign * speed
        else:
            speed = self.drive_max_speed
            if reverse:
                speed = min(REVERSE_SPEED_MMPS, self.drive_max_speed)
            reading = self._linear_speed
            timeout_speed = speed
            left = sign * speed
            right = sign * speed
        travelled = 0.0
        rate = reading()
        previous = self.clock()
        until = previous + abs(amount) / timeout_speed + MOTION_TIMEOUT_PADDING_S
        if not turning and not reverse and not visible_path_clear(
                self.observe(safety_only=True), abs(amount), escape, self.ignored_cubes):
            return 0.0
        if reverse:
            self.cliff_seen = False
        try:
            self.robot.drive_wheel_motors(left, right, self.acceleration, self.acceleration)
            while not self.expired(self.deadline) and self.clock() < until:
                time.sleep(self.sample_interval)
                self._safe()
                now, current = self.clock(), reading()
                if not math.isfinite(current):
                    raise RuntimeError('Invalid odometry reading')
                # integrate successive velocity readings using the trapezoidal rule
                travelled += (now - previous) * (rate + current) / 2
                previous, rate = now, current
                if abs(travelled) >= abs(amount) or self.cliff_seen or (not reverse and self.cliff_detected()):
                    break
                if not turning and not reverse:
                    # check visible landmarks before continuing
                    remaining = max(0.0, abs(amount) - abs(travelled))
                    if not visible_path_clear(self.observe(safety_only=True), remaining,
                                              escape, self.ignored_cubes):
                        break
        finally:
            self.robot.stop_all_motors()
        if turning:
            return wrap(travelled)
        return max(0.0, sign * travelled)

    def turn(self, angle_rad):
        return self._move(angle_rad, turning=True)

    def drive(self, distance_mm, escape=False):
        return self._move(distance_mm, escape=escape)

    def reverse(self, distance_mm):
        # reverse after the map clearance check
        return self._move(distance_mm, reverse=True)


    # rescue: hardware manipulation wrappers
    def _manipulate(self, start_action):
        # measure the relative SDK pose only across the manipulation action
        self._safe()
        before = self.robot.pose
        start = Frame2D.fromPose(before)
        if self.expired(self.deadline) or self.cliff_detected() or self.cliff_seen:
            return Frame2D(), False
        action = start_action()
        until = min(self.deadline, self.clock() + MANIPULATION_TIMEOUT_S)
        interrupted = False
        try:
            while not action.is_completed:
                self._safe()
                if self.expired(until) or self.cliff_detected() or self.cliff_seen:
                    interrupted = True
                    break
                time.sleep(MANIPULATION_POLL_S)
        finally:
            try:
                if not action.is_completed:
                    action.abort()
                    cancel_until = self.clock() + MANIPULATION_CANCEL_TIMEOUT_S
                    while not action.is_completed and self.clock() < cancel_until:
                        time.sleep(MANIPULATION_POLL_S)
                    if not action.is_completed:
                        raise RuntimeError('Manipulation cancellation not confirmed')
            finally:
                self.robot.stop_all_motors()
        self._safe()
        after = self.robot.pose
        if not before.is_comparable(after):
            raise RuntimeError('SDK pose origin changed during manipulation')
        motion = start.inverse().mult(Frame2D.fromPose(after))
        if not np.isfinite(motion.toXYA()).all():
            raise RuntimeError('Invalid SDK manipulation odometry')
        completed = (not interrupted and not self.expired(self.deadline)
                     and not self.cliff_seen and not self.cliff_detected())
        return motion, completed

    def pickup_cube(self, cube_id):
        cube = self.robot.world.get_light_cube(cube_id)
        self.ignored_cube = cube_id
        return self._manipulate(lambda: self.robot.pickup_object(
            cube, use_pre_dock_pose=True, num_retries=3))

    def place_cube(self, cube_id):
        cube = self.robot.world.get_light_cube(cube_id)
        return self._manipulate(lambda: self.robot.place_object_on_ground_here(
            cube, num_retries=3))

    def release_observation(self, cube_id):
        # discard both current and retained detections before observing the cube again
        with self.landmark_lock:
            for object_id, record in self.visible_landmarks.copy().items():
                if record[0] == 'visible_cubes' and record[1] == cube_id:
                    self.visible_landmarks.pop(object_id, None)
            self.pending_landmarks.pop(cube_id, None)
            self.ignored_cube = None


class SLAM:
    def __init__(self, robot, particle_count, seed, settings, tabletop_corners, show_map, target_cubes):
        self.robot = robot
        self.pf = ParticleFilter(Frame2D.fromXYA(0.0, 0.0, 0.0), particle_count=particle_count, seed=seed)
        origin = Coord2D(INITIAL_GRID_ORIGIN, INITIAL_GRID_ORIGIN)
        grid = OccupancyGrid(origin, GRID_STEP_MM, INITIAL_GRID_CELLS, INITIAL_GRID_CELLS)
        self.cmap = CozmoMap(grid, landmarks={}, targets=[])
        self.explored = np.zeros_like(grid.gridData, dtype=bool)
        self.cmap.settings = settings
        self.cmap.tabletop_corners = None
        if tabletop_corners is not None:
            self.cmap.tabletop_corners = np.asarray(tabletop_corners, dtype=float)
        self.cmap.lightcube_ids = set()
        self.cmap.wall_markers = getattr(robot, 'wall_markers', {})
        self.cmap.landmark_observation_positions = {}
        self.cmap.approach_observation_attempts = {}
        self.cmap.planning_time_s = 0.0
        self.cmap.search_counts = dict(astar_expanded_states=0, shared_expanded_states=0,
            shared_reachable_candidates=0, shared_unreachable_candidates=0)
        self.cmap.recovery_attempts = 0
        self.cmap.exploration_status = 'timeout'
        self.observation = None
        # rescue: use normal clearance unless carrying a cube
        self.extra_clearance = 0.0
        self.cycle = 0
        self.reset_navigation()
        # allocate map space for known tabletop edges before exploration
        if tabletop_corners is not None:
            corners = self.cmap.tabletop_corners
            xmin = corners[:, 0].min() - TABLETOP_PADDING_MM
            xmax = corners[:, 0].max() + TABLETOP_PADDING_MM
            ymin = corners[:, 1].min() - TABLETOP_PADDING_MM
            ymax = corners[:, 1].max() + TABLETOP_PADDING_MM
            expand_map(self.cmap, self.explored, (xmin, xmax, ymin, ymax))
            rebuild_grid(self.cmap, self.pf.representative())
        if show_map:
            self.cmap.live_map = LiveMap(grid, target_cubes)

    def update(self, turn=0.0, distance=0.0):
        self.observation = update_after_motion(self.robot, self.pf, self.cmap, self.explored,
                                               turn, distance)

    def update_relative(self, motion):
        # express a general relative pose as turn, signed drive and final turn
        distance = math.hypot(motion.x(), motion.y())
        bearing = math.atan2(motion.y(), motion.x())
        if abs(bearing) > math.pi / 2:
            bearing = wrap(bearing + math.pi)
            distance = -distance
        self.pf.motion_update(bearing, distance)
        self.update(turn=wrap(motion.angle() - bearing))

    def geometry(self, extra_clearance=None):
        # rescue: exclude delivered cubes from navigation, not localisation
        if extra_clearance is None:
            extra_clearance = self.extra_clearance
        return MapGeometry(self.pf.representative(), self.cmap.tabletop_corners,
                           extra_clearance, self.robot.ignored_cubes)

    def planner(self, origin=None, geometry=None):
        # rescue: construct the same planner for exploration and target navigation
        if origin is None:
            origin = self.position()
        if geometry is None:
            geometry = self.geometry()
        return Planner(self.cmap.grid, geometry, self.explored, origin, self.cmap.search_counts)

    def remove_landmark(self, landmark_id):
        # rescue: invalidate a moving landmark and its revisit history
        self.pf.remove_landmark(landmark_id)
        self.cmap.landmark_observation_positions.pop(landmark_id, None)
        self.cmap.approach_observation_attempts.clear()
        rebuild_grid(self.cmap, self.pf.representative())

    def survey(self):
        # observe once in each direction before choosing a destination
        heading = self.pf.representative().heading
        for angle in np.arange(self.cmap.settings.increment_deg, 360, self.cmap.settings.increment_deg):
            if self.robot.expired(self.robot.deadline) or self.cliff():
                break
            position = self.position()
            if not self.geometry().clear(position, position, margin=WAYPOINT_CLEARANCE):
                break
            if not self.turn_to(heading + math.radians(angle)):
                break

    def position(self):
        p = self.pf.representative()
        return np.array([p.x, p.y])

    def cliff(self):
        return self.robot.cliff_detected() or bool(self.observation and self.observation['cliff_detected'])

    def turn_to(self, heading, recovery=False):
        position = self.position()
        if self.cliff():
            return False
        if not recovery and not self.geometry().clear(position, position, margin=WAYPOINT_CLEARANCE):
            return False
        # update the pose and map before checking clearance again
        angle = wrap(heading - self.pf.representative().heading)
        turn = self.robot.turn(angle)
        self.update(turn=turn)
        position = self.position()
        if self.cliff():
            return False
        if recovery:
            return True
        return self.geometry().clear(position, position, margin=WAYPOINT_CLEARANCE)

    def forward(self, distance, escape=False):
        p = self.pf.representative()
        start = self.position()
        end = start + distance * np.array([math.cos(p.heading), math.sin(p.heading)])
        geometry = self.geometry()
        if self.cliff():
            return 0.0
        if not escape and not geometry.clear(start, start, margin=WAYPOINT_CLEARANCE):
            return 0.0
        # require greater clearance at the destination than along the drive
        if not geometry.clear(start, end, escape=escape, margin=CLEARANCE):
            return 0.0
        if not geometry.clear(end, end, margin=WAYPOINT_CLEARANCE):
            return 0.0
        actual = self.robot.drive(distance, escape=escape)
        self.update(distance=actual)
        return actual

    def retreat(self, distance=REVERSE_DISTANCE):
        # reverse from a detected cliff if the path is clear of landmarks
        particle = self.pf.representative()
        start = self.position()
        direction = np.array([math.cos(particle.heading), math.sin(particle.heading)])
        end = start - distance * direction
        if not self.geometry().reverse_clear(start, end):
            return False
        reverse = self.robot.reverse(distance)
        self.update(distance=-reverse)
        return reverse >= MIN_RECOVERY_MOTION_MM and not self.cliff()

    def recover(self):
        # find a clear destination and perform one turn and one drive
        self.cmap.recovery_attempts += 1
        particle = self.pf.representative()
        start = self.position()
        geometry = self.geometry()
        # order headings by turn size to break equal-clearance ties
        angles = [0]
        for angle in range(RECOVERY_INCREMENT_DEG, 180, RECOVERY_INCREMENT_DEG):
            angles.append(angle)
            angles.append(-angle)
        angles.append(180)
        best = None
        best_clearance = -math.inf
        for angle in angles:
            heading = particle.heading + math.radians(angle)
            direction = np.array([math.cos(heading), math.sin(heading)])
            for distance in RECOVERY_DISTANCES_MM:
                end = start + distance * direction
                if not geometry.clear(start, end, escape=True):
                    continue
                # reserve extra clearance for pose changes during the turn
                if not geometry.clear(end, end, margin=RECOVERY_PLANNING_CLEARANCE):
                    continue
                # prefer the destination with the greatest obstacle clearance
                clearance = geometry.clearance(end)
                if best is None or clearance > best_clearance:
                    best = (angle, heading, distance)
                    best_clearance = clearance
        if best is None:
            return False
        angle, heading, distance = best
        if not self.turn_to(heading, recovery=True):
            return False
        actual = self.forward(distance, escape=True)
        return actual > MIN_RECOVERY_MOTION_MM and not self.cliff()


    def navigate(self, local=True, frontier_only=False, destination=None):
        start_time = time.monotonic()
        if destination is None:
            # after stagnation, consider only destination views with exploration gain
            context = None if frontier_only else localisation_context(self.cmap, self.pf)
            route, heading = next_view(self.robot, self.cmap, self.explored, self.pf.representative(),
                                      context, local and not frontier_only, frontier_only, self.planner())
        else:
            # rescue: plan to an observed destination instead of choosing a view
            if math.dist(self.position(), destination) <= GOAL_TOLERANCE:
                if self.cliff() or not self.geometry().clear(self.position(), self.position(), margin=WAYPOINT_CLEARANCE):
                    return 'recovery'
                return 'arrived'
            planner = self.planner()
            route = planner.route(planner.candidate_cell(destination))
            heading = None
        self.cmap.planning_time_s += time.monotonic() - start_time
        if route is None:
            if not self.geometry().clear(self.position(), self.position(), margin=WAYPOINT_CLEARANCE):
                return 'recovery'
            return 'no_view' if destination is None else 'no_route'
        if getattr(self.cmap, 'live_map', None) is not None:
            plot_map(self.cmap, self.explored, self.pf, route)
        if len(route) == 1:
            if destination is not None:
                return 'no_route'
            if frontier_only:
                return 'no_view'
            if self.turn_to(heading):
                return 'view'
            return 'recovery'
        # execute only the first nontrivial waypoint before replanning
        waypoint = None
        for point in route[1:]:
            if math.dist(point, self.position()) > MIN_WAYPOINT_DISTANCE_MM:
                waypoint = point
                break
        if waypoint is None:
            if destination is not None:
                return 'no_route'
            if frontier_only:
                return 'no_view'
            if self.turn_to(heading):
                return 'view'
            return 'recovery'
        revisit = approach_heading(self.robot, self.pf, self.cmap, waypoint)
        if revisit is not None:
            # reobserve the landmark before continuing to the waypoint
            if not self.turn_to(revisit):
                return 'recovery'
        delta = waypoint - self.position()
        if not self.turn_to(math.atan2(delta[1], delta[0])):
            return 'recovery'
        # recalculate distance after the turn and its observation update
        distance = math.dist(waypoint, self.position())
        actual = self.forward(distance)
        position = self.position()
        if actual > MIN_WAYPOINT_DISTANCE_MM and not self.cliff():
            if self.geometry().clear(position, position, margin=WAYPOINT_CLEARANCE):
                return 'moved'
        return 'recovery'


    def reset_navigation(self):
        # rescue: start a new navigation task without retaining failure counters
        self.unproductive_cycles = 0
        self.replans = 0
        self.recovery_failures = 0

    def recovery_step(self, force=False):
        # rescue: share recovery before exploration or target selection
        position = self.position()
        if not force and not self.cliff() and self.geometry().clear(position, position, margin=RECOVERY_CLEARANCE):
            self.recovery_failures = 0
            return None
        if self.cliff() and not self.retreat():
            return 'recovery_failed'
        if self.recover():
            self.recovery_failures = 0
            return 'recovered'
        self.recovery_failures += 1
        if self.recovery_failures >= MAX_RECOVERY_ATTEMPTS:
            return 'recovery_failed'
        return 'recovery_retry'

    def step(self, destination=None):
        # rescue: use one navigation and recovery cycle in both mission loops
        self.cycle += 1
        explored_before = np.count_nonzero(self.explored)
        if getattr(self.cmap, 'live_map', None) is not None:
            self.cmap.live_map.cycle = self.cycle
        reason = self.recovery_step()
        if reason is None:
            frontier_only = destination is None and self.unproductive_cycles >= MAX_UNPRODUCTIVE_CYCLES
            reason = self.navigate(self.replans == 0 and not frontier_only, frontier_only, destination)
            # retry navigation if the current pose does not require recovery
            if reason == 'recovery' and not self.cliff():
                position = self.position()
                if self.geometry().clear(position, position, margin=RECOVERY_CLEARANCE):
                    reason = 'replan'
            if reason == 'replan':
                self.replans += 1
                if self.replans > MAX_REPLANS:
                    reason = 'navigation_blocked'
            else:
                self.replans = 0
        if destination is None:
            # force frontier exploration after consecutive cycles with little gain
            explored_after = np.count_nonzero(self.explored)
            if explored_after - explored_before >= MIN_EXPLORATION_GAIN_CELLS:
                self.unproductive_cycles = 0
            else:
                self.unproductive_cycles += 1
        return reason

    def travel(self, destination):
        # rescue: repeatedly execute the shared cycle until arrival or failure
        self.replans = 0
        for _ in range(MAX_ROUTE_STEPS):
            if self.robot.expired(self.robot.deadline):
                break
            reason = self.step(destination)
            if reason == 'arrived':
                return True
            if reason in ('no_route', 'recovery_failed', 'navigation_blocked'):
                break
        return False


def run_slam(robot, duration_s=600.0, particle_count=500, target_cubes=3, show_map=True, seed=None,
             settings=None, cycle_callback=None, tabletop_corners=None):
    if not settings:
        settings = SLAMSettings()
    system = SLAM(robot, particle_count, seed, settings, tabletop_corners, show_map, target_cubes)
    robot.deadline = robot.clock() + duration_s
    system.update()
    system.survey()
    while not robot.expired(robot.deadline):
        reason = system.step()
        if cycle_callback:
            cycle_callback(robot, system.cmap, system.pf, system.explored, system.cycle, {'reason': reason})
        if reason in ('no_view', 'recovery_failed', 'navigation_blocked'):
            system.cmap.exploration_status = reason
            break
    if show_map:
        plot_map(system.cmap, system.explored, system.pf)
    return system.cmap, system.explored, system.pf


def run_with_adapter(robot, program):
    # rescue: share hardware setup and motor shutdown between programs
    import cozmo
    try:
        robot.set_lift_height(0.0).wait_for_completed()
        robot.set_head_angle(cozmo.util.degrees(0)).wait_for_completed()
        walls, markers = create_cozmo_walls(robot)
        adapter = CozmoRobotAdapter(robot, wall_types=[wall.object_type for wall in walls])
        adapter.wall_markers = markers
        return program(adapter)
    finally:
        robot.stop_all_motors()


def run_on_cozmo(program):
    # rescue: keep SDK startup outside the mission controller
    import cozmo
    def setup(robot):
        return run_with_adapter(robot, program)
    return cozmo.run_program(setup)


def cozmo_program(robot):
    def program(adapter):
        return run_slam(adapter, duration_s, particle_count, show_map=show_map, tabletop_corners=tabletop_corners)
    try:
        return run_with_adapter(robot, program)
    finally:
        if show_map:
            from matplotlib import pyplot as plt
            plt.ioff()
            plt.show(block=True)

if __name__ == '__main__':
    import cozmo
    cozmo.run_program(cozmo_program)
