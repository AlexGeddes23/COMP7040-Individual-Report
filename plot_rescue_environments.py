import math
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, Polygon
from matplotlib.transforms import Affine2D

# match the layouts in rescue_test.py
TABLE_WIDTH = 800
TABLE_HEIGHT = 600
START_POSE = (-210.0, 50.0, 0.0)
CUBES = {
    1: (-220, -160, 0, 44, 44),
    2: (210, -140, math.pi / 4, 44, 44),
    3: (210, 150, math.pi / 2, 44, 44)
}
WALLS = [
    (-370, 80, 0, 10, 150),
    (-250, -75, math.pi / 2, 10, 120),
    (65, 110, math.pi / 2, 10, 70),
    (100, -270, math.pi / 2, 10, 180)
]
COMPLEX_WALLS = WALLS + [
    (0, 180, 0, 10, 220),
    (-300, 215, math.pi / 2, 10, 100)
]
COMPLEX_CLIFFS = [(-55, 190, 0, 70, 190)]
CORNERS = [(-400, -300), (400, -300), (400, 300), (-400, 300)]

SCENARIOS = [
    ('open', TABLE_WIDTH, TABLE_HEIGHT, START_POSE, CUBES, [], [], CORNERS),
    ('four_walls', TABLE_WIDTH, TABLE_HEIGHT, START_POSE, CUBES, WALLS, [], CORNERS),
    ('complex', TABLE_WIDTH, TABLE_HEIGHT, START_POSE, CUBES,
     COMPLEX_WALLS, COMPLEX_CLIFFS, CORNERS)
]

X_LIM = (-450, 450)
Y_LIM = (-350, 350)
X_TICKS = range(-400, 401, 200)
Y_TICKS = range(-300, 301, 100)


def rotate_point(x, y, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    return c * x - s * y, s * x + c * y


def transform_pose(pose, rotation):
    x, y, heading = pose[:3]
    rx, ry = rotate_point(x, y, rotation)
    return (rx, ry, heading + rotation, *pose[3:])


def transform_corners(corners, rotation):
    return [rotate_point(x, y, rotation) for x, y in corners]


def draw_footprint(ax, pose, colour, label=None, label_offset=(15, 15)):
    x, y, heading, size_x, size_y = pose
    footprint = Rectangle((-size_x / 2, -size_y / 2), size_x, size_y,
                          facecolor=colour, edgecolor='black', alpha=0.8,
                          linewidth=0.7, zorder=3)
    footprint.set_transform(Affine2D().rotate(heading).translate(x, y) + ax.transData)
    ax.add_patch(footprint)
    if label is not None:
        ax.arrow(x, y, 25 * math.cos(heading), 25 * math.sin(heading),
                 head_width=8, head_length=8, color=colour,
                 length_includes_head=True, zorder=4)
        ax.text(x + label_offset[0], y + label_offset[1], label, fontsize=8, zorder=7)


def draw_environment(ax, scenario, align_start_heading=True):
    name, width, height, start, cubes, walls, cliffs, corners = scenario
    rotation = -start[2] if align_start_heading else 0.0

    start = transform_pose(start, rotation)
    cubes = {k: transform_pose(v, rotation) for k, v in cubes.items()}
    walls = [transform_pose(w, rotation) for w in walls]
    cliffs = [transform_pose(c, rotation) for c in cliffs]
    corners = transform_corners(corners, rotation)
    # Draw the actual rotated tabletop, not its axis-aligned bounding box.
    ax.set_facecolor('lightgrey')
    ax.add_patch(Polygon(corners, closed=True, facecolor='white',
                         edgecolor='red', linewidth=1.2))

    for cliff in cliffs:
        draw_footprint(ax, cliff, 'red')
    for key, cube in cubes.items():
        draw_footprint(ax, cube, 'orange', f'cube {key}')
    for key, wall in enumerate(walls, start=1):
        offset = (15, 15)
        if key == 5:
            offset = (15, -85)
        draw_footprint(ax, wall, 'black', f'wall {key}', offset)

    x, y, heading = start
    ax.scatter([x], [y], color='blue', s=60, zorder=5)
    ax.arrow(x, y, 60 * math.cos(heading), 60 * math.sin(heading),
             head_width=15, head_length=15, color='blue',
             length_includes_head=True, zorder=6)
    ax.set_xlabel('X position (mm)')
    ax.set_ylabel('Y position (mm)')
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)
    ax.set_aspect('equal')
    ax.set_xticks(X_TICKS)
    ax.set_yticks(Y_TICKS)
    title_suffix = 'ground truth'
    title = name.replace('_', ' ').capitalize()
    ax.set_title(f'{title} environment\n{width} × {height} mm | {title_suffix}')


def save_individual_plots(output_dir):
    legend = [Patch(facecolor=colour, edgecolor='black', label=label)
        for colour, label in [('lightgrey', 'Outside tabletop'), ('white', 'Tabletop'),
            ('red', 'Cliff'), ('orange', 'Cube'),
            ('black', 'Wall'), ('blue', 'Robot')]]
    for scenario in SCENARIOS:
        fig, ax = plt.subplots(figsize=(7.4, 6.7))
        draw_environment(ax, scenario, align_start_heading=True)
        ax.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, -0.13),
                  ncol=3, fontsize=8)
        fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.23)
        name = scenario[0]
        fig.savefig(output_dir / f'{name}_environment.png', dpi=300,
                    facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    output_dir = Path(__file__).resolve().parent
    save_individual_plots(output_dir)
