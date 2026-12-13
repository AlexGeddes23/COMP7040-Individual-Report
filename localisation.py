# fastSLAM particle filter
import math

import numpy as np

from frame2d import Frame2D

# measurement model settings
CUBE_DIMENSIONS_MM = (44.0, 44.0)
RADIAL_BASE_STD_MM = 8
RADIAL_DISTANCE_FACTOR = 0.06
RADIAL_BEARING_FACTOR = 15
TANGENTIAL_MIN_STD_MM = 5
TANGENTIAL_ANGLE_DEG = 4
TANGENTIAL_DISTANCE_FACTOR = 0.02
HEADING_BASE_STD_DEG = 8
HEADING_DISTANCE_FACTOR = 0.025
HEADING_BEARING_FACTOR = 12

# particle initialisation
DEFAULT_PARTICLE_COUNT = 500
INITIAL_XY_STD_MM = 15.0
INITIAL_ANGLE_STD_RAD = math.radians(8)

# motion model settings
TURN_BASE_STD_DEG = 1
TURN_NOISE_FACTOR = 0.05
DISTANCE_BASE_STD_MM = 2.0
DISTANCE_NOISE_FACTOR = 0.03

# particle selection and weighting
CONSENSUS_POSITION_MM = 15.0
CONSENSUS_HEADING_DEG = 8
CONSENSUS_LANDMARK_MM = 55.0
MIN_WEIGHT = 1e-300
MIN_LOG_LIKELIHOOD = -40.0
MAHALANOBIS_GATE = 16.27
RESAMPLE_FRACTION = 0.5


def wrap(heading):
    # wrap angles to [-pi, pi)
    return (heading + np.pi) % (2 * np.pi) - np.pi


class Landmark:
    def __init__(self, mean, covariance, kind, dimensions):
        # retain a conditional landmark estimate for each particle
        self.mean = mean
        self.covariance = covariance
        self.kind = kind
        self.dimensions = dimensions


class Particle:
    def __init__(self, x, y, heading, weight):
        self.x = x
        self.y = y
        self.heading = heading
        self.weight = weight
        # maintain independent map and observation history for each trajectory hypothesis
        self.landmarks = {}
        self.observation_poses = []
        self.cliffs = set()

    def clone(self):
        # copy particle state without sharing map data
        particle = Particle(self.x, self.y, self.heading, self.weight)
        # deep-copy mutable landmark estimates so resampled particles can diverge
        for landmark_id, landmark in self.landmarks.items():
            particle.landmarks[landmark_id] = Landmark(
                landmark.mean.copy(),
                landmark.covariance.copy(),
                landmark.kind,
                landmark.dimensions
            )
        # copy observation history and continuous cliff points with the trajectory
        particle.observation_poses = self.observation_poses.copy()
        particle.cliffs = self.cliffs.copy()
        return particle

    def pose(self):
        # provide the pose format expected by the map interface
        return Frame2D.fromXYA(self.x, self.y, self.heading)


def local_rotation(heading):
    # construct the inverse planar rotation from world to local axes
    c, s = math.cos(heading), math.sin(heading)
    return np.array([[c, s], [-s, c]])


def landmark_observations(observation):
    # give wall and cube observations a common representation
    landmarks = []
    for kind, records in (('cube', observation['visible_cubes']),
        ('wall', observation['visible_walls'])):
        for landmark_id, value in records.items():
            # use known cube dimensions or the registered wall dimensions
            if kind == 'cube':
                dimensions = CUBE_DIMENSIONS_MM
            else:
                dimensions = (value['thickness_mm'], value['width_mm'])
                value = value['pose']
            landmarks.append((landmark_id, kind, value, dimensions))
    return landmarks


def measurements(observation):
    # account for measurement reliability in landmark updates
    # distance and bearing dependent uncertainty
    observations = []
    for landmark_id, kind, value, dimensions in landmark_observations(observation):
        z = np.array([value.x(), value.y(), value.angle()])
        # discard non-finite measurements before constructing a sensor model
        if not np.isfinite(z).all():
            continue
        # recover the original detection geometry for delayed observations
        dx, dy, heading = observation.get('observation_positions', {}).get(landmark_id, (0.0, 0.0, 0.0))
        relative = local_rotation(heading) @ (z[:2] - [dx, dy])
        distance_mm = math.hypot(*relative)
        bearing = math.atan2(relative[1], relative[0])
        # rotate measurement covariance into the current robot frame
        c, s = math.cos(bearing + heading), math.sin(bearing + heading)
        U = np.array([[c, -s], [s, c]])
        # increase radial and tangential noise with distance and viewing angle
        R = np.zeros((3, 3))
        radial_std = (RADIAL_BASE_STD_MM + RADIAL_DISTANCE_FACTOR * distance_mm
            + RADIAL_BEARING_FACTOR * abs(bearing))
        tangential_angle = math.radians(TANGENTIAL_ANGLE_DEG + TANGENTIAL_DISTANCE_FACTOR * distance_mm)
        tangential_std = max(TANGENTIAL_MIN_STD_MM, distance_mm * tangential_angle)
        R[:2, :2] = U @ np.diag([radial_std ** 2, tangential_std ** 2]) @ U.T
        # express heading variance in radians squared
        heading_std_deg = (HEADING_BASE_STD_DEG + HEADING_DISTANCE_FACTOR * distance_mm
            + HEADING_BEARING_FACTOR * abs(math.sin(z[2] - heading - bearing)))
        R[2, 2] = math.radians(heading_std_deg) ** 2
        observations.append((landmark_id, kind, dimensions, z, R))
    return observations


class ParticleFilter:

    def __init__(self, initial_pose, particle_count=DEFAULT_PARTICLE_COUNT,
        initial_xy_std_mm=INITIAL_XY_STD_MM,
        initial_angle_std_rad=INITIAL_ANGLE_STD_RAD, seed=None):
        # sample particles around the initial pose
        self.rng = np.random.default_rng(seed)
        self.last_ess = None
        self._retained_representative = None
        self.particles = []
        for _ in range(particle_count):
            # sample independent position and heading perturbations with equal initial weights
            x = initial_pose.x() + self.rng.normal(0, initial_xy_std_mm)
            y = initial_pose.y() + self.rng.normal(0, initial_xy_std_mm)
            heading = wrap(initial_pose.angle() + self.rng.normal(0, initial_angle_std_rad))
            self.particles.append(Particle(x, y, heading, 1 / particle_count))

    def remove_landmark(self, landmark_id):
        # rescue: discard a moved landmark and the cached representative
        for particle in self.particles:
            particle.landmarks.pop(landmark_id, None)
        self._retained_representative = None

    def representative(self):
        return self.consensus_particle()[0]

    def consensus_particle(self):
        # provide a coherent pose and map for planning rather than mixing particles
        weights = np.array([p.weight for p in self.particles])
        positions = np.array([[p.x, p.y] for p in self.particles])
        angles = np.array([p.heading for p in self.particles])
        # keep the selected hypothesis until new motion or landmark evidence arrives
        if self._retained_representative is not None:
            return self._retained_representative, weights, positions, angles
        centre = np.average(positions, axis=0, weights=weights)
        # circular heading mean
        heading = math.atan2(
            np.dot(weights, np.sin(angles)), np.dot(weights, np.cos(angles))
        )
        # normalise pose differences
        position_errors = np.sum((positions - centre) ** 2, axis=1)
        heading_errors = wrap(angles - heading) ** 2
        distances = (position_errors / CONSENSUS_POSITION_MM ** 2
            + heading_errors / math.radians(CONSENSUS_HEADING_DEG) ** 2)
        # collect landmark positions across particles
        landmark_ids = list(self.particles[0].landmarks)
        if landmark_ids:
            landmark_positions = np.array([
                [p.landmarks[lid].mean[:2] for lid in landmark_ids]
                for p in self.particles
            ])

            # calculate weighted mean landmark positions
            landmark_means = np.average(
                landmark_positions, axis=0, weights=weights
            )
            # normalise mean squared landmark position differences
            differences = landmark_positions - landmark_means
            squared_distances = np.sum(differences ** 2, axis=2)
            map_errors = np.mean(squared_distances, axis=1)
            distances += map_errors / CONSENSUS_LANDMARK_MM ** 2

        particle = self.particles[np.argmin(distances)]
        # select an existing particle nearest the weighted pose and map consensus
        return particle, weights, positions, angles


    def estimate(self):
        return self.representative().pose()

    def pose_uncertainty(self):
        # weighted position and circular heading dispersion
        weights = np.array([p.weight for p in self.particles])
        weights /= weights.sum()
        positions = np.array([(p.x, p.y) for p in self.particles])
        # use weighted radial dispersion for position uncertainty
        centre = weights @ positions
        position_std = math.sqrt(weights @ np.sum((positions - centre) ** 2, axis=1))
        headings = np.array([p.heading for p in self.particles])
        resultant = math.hypot(weights @ np.cos(headings), weights @ np.sin(headings))
        # derive circular standard deviation from the mean heading resultant
        heading_std = math.sqrt(-2 * math.log(min(1.0, max(1e-12, resultant))))
        return position_std, math.degrees(heading_std)

    def effective_sample_size(self):
        # detect particle weight degeneracy before resampling
        squared_weight_sum = 0.0
        for particle in self.particles:
            squared_weight_sum += particle.weight ** 2
        return 1 / squared_weight_sum

    def motion_update(self, turn_rad, distance_mm):
        if turn_rad or distance_mm:
            self._retained_representative = None
        # represent odometry uncertainty as particles move
        # motion-dependent uncertainty
        # combine baseline and motion-proportional noise in quadrature
        turn_std_rad = math.hypot(math.radians(TURN_BASE_STD_DEG), TURN_NOISE_FACTOR * abs(turn_rad))
        distance_std_mm = math.hypot(DISTANCE_BASE_STD_MM, DISTANCE_NOISE_FACTOR * abs(distance_mm))
        # add noise only during movement
        for particle in self.particles:
            if turn_rad:
                particle.heading = wrap(particle.heading + turn_rad + self.rng.normal(0,
                    turn_std_rad))
            # apply rotation before projecting noisy translation along the particle heading
            if distance_mm:
                noisy_distance_mm = distance_mm + self.rng.normal(0, distance_std_mm)
                particle.x += noisy_distance_mm * math.cos(particle.heading)
                particle.y += noisy_distance_mm * math.sin(particle.heading)


    def sensor_update(self, observation):
        # use landmark evidence to refine pose hypotheses and conditional maps
        observations = measurements(observation)
        if not observations:
            return
        self._retained_representative = None
        logs = []
        for particle in self.particles:
            # construct the forward and inverse measurement rotations for this particle
            c, s = math.cos(particle.heading), math.sin(particle.heading)
            G = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            H = G.T
            offset = np.array([particle.x, particle.y, particle.heading])
            # use log likelihoods to avoid underflow
            w = math.log(max(particle.weight, MIN_WEIGHT))
            for landmark_id, kind, dimensions, z, R in observations:
                landmark = particle.landmarks.get(landmark_id)
                # initialise unseen landmarks by transforming measurements into world coordinates
                if landmark is None:
                    m = offset + G @ z
                    m[2] = wrap(m[2])
                    particle.landmarks[landmark_id] = Landmark(m, G @ R @ G.T, kind, dimensions)
                    continue
                # form the innovation and its covariance in the robot measurement frame
                e = z - H @ (landmark.mean - offset)
                e[2] = wrap(e[2])
                S = H @ landmark.covariance @ H.T + R
                # solve linear system to avoid matrix inverse
                q = float(e @ np.linalg.solve(S, e))
                # accumulate a bounded Gaussian log likelihood using the Mahalanobis error
                log_likelihood = -0.5 * (q + np.linalg.slogdet(S)[1] + 3 * math.log(2 * math.pi))
                w += max(MIN_LOG_LIKELIHOOD, log_likelihood)
                # gate outliers after allowing them to reduce particle weight
                if q > MAHALANOBIS_GATE:
                    continue
                K = np.linalg.solve(S, H @ landmark.covariance).T
                # compute Kalman gain by solving the linear system
                landmark.mean += K @ e
                landmark.mean[2] = wrap(landmark.mean[2])
                # joseph covariance update
                A = np.eye(3) - K @ H
                landmark.covariance = A @ landmark.covariance @ A.T + K @ R @ K.T
                landmark.covariance = (landmark.covariance + landmark.covariance.T) / 2
            # restore covariance symmetry after the numerical update
            logs.append(w)
        # normalise log weights
        w = np.exp(np.array(logs) - max(logs))
        w /= w.sum()
        for particle, value in zip(self.particles, w):
            particle.weight = float(value)
        # resample below half the population
        self.last_ess = self.effective_sample_size()
        if self.last_ess < len(w) * RESAMPLE_FRACTION:
            self.resample()

    def resample(self):
        # systematic resampling
        representative = self.consensus_particle()[0]
        representative_index = self.particles.index(representative)
        n = len(self.particles)
        # construct the cumulative weight distribution for evenly spaced samples
        c = np.cumsum([particle.weight for particle in self.particles])
        c /= c[-1]
        c[-1] = 1
        ids = np.searchsorted(c, (self.rng.random() + np.arange(n)) / n, side='right')
        old = self.particles
        # retain highest-weight particle
        best = 0
        for i in range(n):
            if old[i].weight > old[best].weight:
                # ensure the highest-weight hypothesis survives the resampling step
                best = i
        ids = list(ids)
        if best in ids:
            ids.remove(best)
        else:
            ids.pop()
        ids.insert(0, best)
        # preserve the selected hypothesis without removing the highest-weight particle
        if representative_index not in ids:
            ids[-1] = representative_index
        # clone selected hypotheses and reset their weights uniformly
        self.particles = [old[i].clone() for i in ids]
        for particle in self.particles:
            particle.weight = 1 / n
        self._retained_representative = self.particles[ids.index(representative_index)]

