# search and rescue mission loop
import math
import time

import numpy as np

from navigation import cell_world, path_time
from slam import MAX_RECOVERY_ATTEMPTS, MAX_REPLANS, SLAM, SLAMSettings, run_on_cozmo

# mission settings
DURATION_S = 600.0
PARTICLE_COUNT = 500
TARGET_CUBES = 3
SHOW_MAP = True
TABLETOP_CORNERS = None

# rescue settings (mm, degrees)
HOME = (0.0, 0.0)
PICKUP_DISTANCES = (50, 100, 150.0, 180.0)
PICKUP_FACES = 4
PICKUP_OBSERVATIONS = 3
LOAD_EXTRA_CLEARANCE = 0.0


def direction(heading):
    return np.array([math.cos(heading), math.sin(heading)])


class Rescue:
    def __init__(self, robot, particle_count, seed, tabletop_corners, show_map, target_cubes):
        self.robot = robot
        self.slam = SLAM(robot, particle_count, seed, SLAMSettings(), tabletop_corners,
                         show_map, target_cubes)
        self.target_cubes = target_cubes
        self.discovered = set()
        # shared set of delivered cubes excluded from collision checks
        self.delivered = self.robot.ignored_cubes
        self.events = []
        self.carried = None
        self.status = 'timeout'

    def log(self, event, cube=None):
        self.events.append((round(self.robot.clock(), 2), event, cube))

    def remember(self):
        self.discovered.update(self.slam.cmap.lightcube_ids)

    def choose_pickup(self):
        particle = self.slam.pf.representative()
        cubes = [(cube_id, landmark) for cube_id, landmark in particle.landmarks.items()
                 if landmark.kind == 'cube' and cube_id not in self.delivered]
        if not cubes:
            return None
        planner = self.slam.planner()
        points = []
        for cube_id, landmark in cubes:
            for face in range(PICKUP_FACES):
                heading = landmark.mean[2] + face * 2 * math.pi / PICKUP_FACES
                for distance in PICKUP_DISTANCES:
                    point = landmark.mean[:2] - distance * direction(heading)
                    cell = planner.candidate_cell(point)
                    if cell is not None:
                        points.append((cell, cube_id))
        if not points:
            return None
        best = None
        cells = {cell for cell, _ in points}
        planner.search(cells, lambda: self.robot.expired(self.robot.deadline))
        for cell, cube_id in points:
            if self.robot.expired(self.robot.deadline):
                break
            route = planner.route(cell)
            if route is None:
                continue
            cost, _ = path_time(route, particle.heading, self.robot.drive_max_speed, self.robot.turn_max_speed)
            if best is None or cost < best[0]:
                best = (cost, cube_id, cell_world(planner.grid, cell))
        return best

    def pickup(self, cube_id, goal):
        system = self.slam
        if not system.travel(goal):
            self.status = 'pickup_navigation_failed'
            return False
        landmark = system.pf.representative().landmarks[cube_id]
        delta = landmark.mean[:2] - system.position()
        if not system.turn_to(math.atan2(delta[1], delta[0])):
            self.status = 'pickup_navigation_failed'
            return False
        # require a fresh detection before attempting pickup
        self.robot.release_observation(cube_id)
        system.update()
        if (system.observation is None or system.cliff()
                or self.robot.expired(self.robot.deadline)):
            self.status = 'pickup_interrupted'
            return False
        if cube_id not in system.observation['visible_cubes']:
            self.status = 'pickup_failed'
            return False
        motion, completed = self.robot.pickup_cube(cube_id)
        # discard the old cube position and update odometry before verification
        self.robot.ignored_cube = cube_id
        system.remove_landmark(cube_id)
        system.update_relative(motion)
        if not completed or system.cliff() or self.robot.expired(self.robot.deadline):
            self.status = 'pickup_interrupted'
            return False
        # clear old detections and look for the cube again
        self.robot.release_observation(cube_id)
        for _ in range(PICKUP_OBSERVATIONS):
            system.update()
            if (system.observation is None or system.cliff()
                    or self.robot.expired(self.robot.deadline)):
                self.status = 'pickup_interrupted'
                return False
            if cube_id in system.observation['visible_cubes']:
                self.status = 'pickup_failed'
                return False
        # assume pickup succeeded if the cube is no longer visible
        self.robot.ignored_cube = cube_id
        self.carried = cube_id
        system.extra_clearance = LOAD_EXTRA_CLEARANCE
        self.log('picked_up', cube_id)
        return True

    def drop(self):
        system = self.slam
        cube_id = self.carried
        if not system.travel(HOME):
            self.status = 'home_unreachable'
            return False
        motion, completed = self.robot.place_cube(cube_id)
        self.carried = None
        system.extra_clearance = 0.0
        self.robot.release_observation(cube_id)
        system.update_relative(motion)
        if not completed or system.cliff():
            self.status = 'drop_interrupted'
            return False
        # assume the SDK action deposited the cube
        self.delivered.add(cube_id)
        self.log('delivered', cube_id)
        return True

    def run(self, duration_s):
        system = self.slam
        self.robot.deadline = self.robot.clock() + duration_s
        system.update()
        system.survey()
        replans = 0
        recoveries = 0
        while not self.robot.expired(self.robot.deadline):
            self.remember()
            if len(self.delivered) >= self.target_cubes:
                self.status = 'complete'
                break
            if self.carried is not None:
                if self.drop():
                    replans = 0
                    recoveries = 0
                    system.reset_navigation()
                    continue
                if self.status != 'home_unreachable':
                    break
            else:
                reason = system.recovery_step()
                if reason is not None:
                    if reason == 'recovery_failed':
                        self.status = reason
                        break
                    continue
                choice = self.choose_pickup()
                if choice is None:
                    reason = system.step()
                    if reason == 'no_view':
                        self.status = 'no_reachable_rescue_or_view'
                        break
                    if reason in ('recovery_failed', 'navigation_blocked'):
                        self.status = reason
                        break
                    replans = 0
                    recoveries = 0
                    continue
                _, cube_id, goal = choice
                self.log('pickup_attempt', cube_id)
                if self.pickup(cube_id, goal):
                    replans = 0
                    recoveries = 0
                    continue
                if self.status not in ('pickup_navigation_failed', 'pickup_failed'):
                    break
            # retry failed pickup or return navigation
            replans += 1
            if replans > MAX_REPLANS:
                if recoveries >= MAX_RECOVERY_ATTEMPTS:
                    break
                if self.robot.expired(self.robot.deadline):
                    self.status = 'timeout'
                    break
                # force recovery even if the current position has enough clearance
                system.reset_navigation()
                reason = system.recovery_step(force=True)
                while reason == 'recovery_retry' and not self.robot.expired(self.robot.deadline):
                    reason = system.recovery_step(force=True)
                if reason != 'recovered':
                    self.status = 'recovery_failed' if reason == 'recovery_failed' else 'timeout'
                    break
                recoveries += 1
                replans = 0
                system.reset_navigation()
            self.status = 'timeout'
        self.remember()
        if len(self.delivered) >= self.target_cubes and self.status == 'timeout':
            self.status = 'complete'
        return self


def run_rescue(robot, duration_s=DURATION_S, particle_count=PARTICLE_COUNT,
               target_cubes=TARGET_CUBES, show_map=SHOW_MAP, seed=None,
               tabletop_corners=TABLETOP_CORNERS):
    mission = Rescue(robot, particle_count, seed, tabletop_corners, show_map, target_cubes)
    start = time.monotonic()
    mission.run(duration_s)
    print('Rescue:', mission.status, '| discovered:', sorted(mission.discovered),
          '| delivered:', sorted(mission.delivered), '| elapsed:', round(time.monotonic() - start, 2))
    return mission


if __name__ == '__main__':
    run_on_cozmo(run_rescue)
