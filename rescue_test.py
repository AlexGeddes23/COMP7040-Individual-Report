# evaluate rescue performance in simulated environments with known tabletop bounds
import argparse
import csv
import math
from pathlib import Path
import time

import matplotlib
import numpy as np

# save final maps without opening interactive windows
matplotlib.use('Agg')
from matplotlib import pyplot as plt

from exploration import LiveMap
from rescue import DURATION_S, PARTICLE_COUNT, run_rescue
from simulation import SimulatedRobot

# experiment settings (mm, seconds)
TABLE_WIDTH = 800
TABLE_HEIGHT = 600
START_POSE = (-210.0, 50.0, 0.0)
COMPUTATION_TIMEOUT_S = 600.0
RESCUE_RADIUS = 150.0
FIRST_SEED = 7
NOISY_TRIALS = 3
RESULTS_FILE = 'rescue_results.csv'
MAPS_DIR = Path('rescue_maps')

# world coordinates: x, y, heading (rad), thickness, width
# keep the start and cube positions identical in each layout
CUBES = {
    1: (-220, -160, 0, 44, 44),
    2: (210, -140, math.pi / 4, 44, 44),
    3: (210, 150, math.pi / 2, 44, 44)
}

# two internal walls obstruct direct routes to the cubes
WALLS = [
    (-370, 80, 0, 10, 150),
    (-250, -75, math.pi / 2, 10, 120),
    (65, 110, math.pi / 2, 10, 70),
    (100, -270, math.pi / 2, 10, 180)
]

# add a dividing wall and a wall near the rescue destination
COMPLEX_WALLS = WALLS + [
    (0, 180, 0, 10, 220),
    (-300, 215, math.pi / 2, 10, 100)
]

COMPLEX_CLIFFS = [(-55, 190, 0, 70, 190)]

ENVIRONMENTS = {
    'open': ([], []),
    'four_walls': (WALLS, []),
    'complex': (COMPLEX_WALLS, COMPLEX_CLIFFS)
}

def save_final_map(mission, name, seed, noisy):
    # reuse the operational map display, but render only once per experiment
    system = mission.slam
    MAPS_DIR.mkdir(exist_ok=True)
    noise = 'noisy' if noisy else 'ideal'
    path = MAPS_DIR / f'{name}_{noise}_{seed}.png'
    live_map = LiveMap(system.cmap.grid, mission.target_cubes)
    live_map.cycle = system.cycle
    live_map.update(system.cmap, system.explored, system.pf)
    live_map.fig.savefig(path, dpi=150)
    plt.close(live_map.fig)


def experiment(name, seed, noisy, particles, duration, computation_timeout=COMPUTATION_TIMEOUT_S):
    walls, cliffs = ENVIRONMENTS[name]
    robot = SimulatedRobot(seed, TABLE_WIDTH, TABLE_HEIGHT, noisy, noisy, noisy,
                           start_pose=START_POSE)
    robot.set_environment(CUBES, walls, cliffs)
    robot.validate_start_pose()
    # provide only the outer tabletop corners in the initial robot frame
    half_width = TABLE_WIDTH / 2
    half_height = TABLE_HEIGHT / 2
    corners = [(-half_width, -half_height), (half_width, -half_height),
               (half_width, half_height), (-half_width, half_height)]
    tabletop_corners = [robot.world_to_map(x, y) for x, y in corners]
    start = time.monotonic()
    robot.computation_deadline = start + computation_timeout
    mission = run_rescue(robot, duration_s=duration, particle_count=particles,
                         target_cubes=len(CUBES), show_map=False, seed=seed,
                         tabletop_corners=tabletop_corners)
    computation_s = time.monotonic() - start
    if computation_s >= computation_timeout and mission.status != 'complete':
        mission.status = 'computation_timeout'
    save_final_map(mission, name, seed, noisy)

    # measure actual cube positions, independently of the reported delivery state
    rescued = set()
    for cube_id in CUBES:
        if cube_id in robot.cubes:
            x, y = robot.world_to_map(*robot.cubes[cube_id][:2])
            if math.hypot(x, y) <= RESCUE_RADIUS:
                rescued.add(cube_id)
    # localisation error at recorded observation updates, not time-weighted
    pose_rmse = None
    if robot.diagnostics:
        position_errors = np.array(robot.diagnostics)[:, 0]
        pose_rmse = round(float(np.sqrt(np.mean(position_errors ** 2))), 2)
    return dict(environment=name, noise='noisy' if noisy else 'ideal', seed=seed,
                particles=particles, duration_limit_s=duration,
                computation_limit_s=computation_timeout, computation_s=round(computation_s, 2),
                known_tabletop_bounds=True,
                status=mission.status, discovered=len(mission.discovered),
                reported_delivered=len(mission.delivered), rescued=len(rescued),
                false_deliveries=len(mission.delivered - rescued),
                complete=len(rescued) == len(CUBES), elapsed_s=round(robot.clock(), 2),
                distance_mm=round(robot.distance_mm, 2),
                pickup_attempts=sum(event == 'pickup_attempt' for _, event, _ in mission.events),
                recoveries=mission.slam.cmap.recovery_attempts,
                cliff_events=getattr(robot, 'cliff_events', 0),
                collision_stops=robot.collision_stops, pose_rmse_mm=pose_rmse)


def summarise(results):
    print('\nResults by environment and noise condition')
    for name in ENVIRONMENTS:
        for noise in ('ideal', 'noisy'):
            group = [row for row in results if row['environment'] == name and row['noise'] == noise]
            if not group:
                continue
            successful = [row for row in group if row['complete']]
            rescued = sum(row['rescued'] for row in group)
            total = len(group) * len(CUBES)
            mean_time = round(float(np.mean([row['elapsed_s'] for row in successful])), 2) if successful else 'n/a'
            print(name, noise, '| complete:', len(successful), '/', len(group),
                  '| cubes:', rescued, '/', total, '| mean successful time (s):', mean_time,
                  '| collision stops:', sum(row['collision_stops'] for row in group),
                  '| false deliveries:', sum(row['false_deliveries'] for row in group))


def main():
    parser = argparse.ArgumentParser(description='Compare simulated search and rescue performance')
    parser.add_argument('--trials', type=int, default=NOISY_TRIALS, help='noisy trials per layout')
    parser.add_argument('--particles', type=int, default=PARTICLE_COUNT)
    parser.add_argument('--duration', type=float, default=DURATION_S, help='simulated seconds per mission')
    parser.add_argument('--computation-timeout', type=float, default=COMPUTATION_TIMEOUT_S,
                        help='real seconds per mission (excluding map export)')
    parser.add_argument('--environment', choices=tuple(ENVIRONMENTS), help='run only one layout')
    parser.add_argument('--output', default=RESULTS_FILE)
    args = parser.parse_args()
    if args.trials < 0 or args.particles < 1 or args.duration <= 0 or not math.isfinite(args.duration):
        parser.error('use nonnegative trials, positive particles and a positive finite duration')

    if args.computation_timeout <= 0 or not math.isfinite(args.computation_timeout):
        parser.error('use a positive finite computation timeout')

    results = []
    names = [args.environment] if args.environment else ENVIRONMENTS
    # one noise-free baseline and repeated noisy trials in each layout
    conditions = [(False, FIRST_SEED)]
    for seed in range(FIRST_SEED, FIRST_SEED + args.trials):
        conditions.append((True, seed))
    with open(args.output, 'w', newline='') as file:
        for name in names:
            for noisy, seed in conditions:
                print('\nRunning', name, 'noisy' if noisy else 'ideal', 'seed', seed, flush=True)
                row = experiment(name, seed, noisy, args.particles, args.duration,
                                 args.computation_timeout)
                if not results:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                results.append(row)
                print('Ground truth:', row['rescued'], '/', len(CUBES),
                      '| simulated time:', row['elapsed_s'], '| distance:', row['distance_mm'],
                      '| computation time:', row['computation_s'], '| status:', row['status'], flush=True)
    summarise(results)
    print('Saved', args.output)


if __name__ == '__main__':
    main()
