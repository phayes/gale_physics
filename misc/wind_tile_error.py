"""Measure how blending nearby texture samples affects gusts and eddies.

Print the figures behind the accuracy table in `shaders/fields/wind.wesl`. For each
resolution, compare a repeating pattern built from random gradients with samples
blended from a 3D texture. This isolates blending error from the rounding that occurs
when a GPU stores and samples the texture.

With NumPy installed, run the following command. It takes about 15 seconds.

    python3 misc/wind_tile_error.py
"""

import numpy as np

CELLS = 8
POINTS = 40_000
SEEDS = (1, 2)
CORNERS = [np.array(corner) for corner in np.ndindex(2, 2, 2)]

# The 12 unit vectors point from the cube's centre towards its edge midpoints.
SIGNS = [(a, b) for a in (1, -1) for b in (1, -1)]
DIRECTIONS = np.array(
    [(a, b, 0) for a, b in SIGNS] + [(a, 0, b) for a, b in SIGNS] + [(0, a, b) for a, b in SIGNS]
) / np.sqrt(2)


def exact(points, gradients):
    """Return three eddy velocity components and one gust value per point."""
    first = np.floor(points).astype(int)
    part = points - first
    fade = part**3 * (part * (6 * part - 15) + 10)
    fade_slope = 30 * part**2 * (part - 1) ** 2

    eddies = np.zeros_like(points)
    gusts = np.zeros(len(points))
    for corner in CORNERS:
        x, y, z = ((first + corner) % CELLS).T
        gradient = gradients[x, y, z]
        offset = part - corner

        # Find this corner's weight and how it changes along each axis.
        weights = np.where(corner, fade, 1 - fade)
        slopes = np.where(corner, fade_slope, -fade_slope)
        weight = weights.prod(axis=1)
        slope = slopes * np.roll(weights, -1, axis=1) * np.roll(weights, 1, axis=1)

        # The first three noise values form a vector. Its curl measures local
        # rotation and gives the eddy velocity. Both the vector and its weight
        # vary with position.
        a, b, c = gradient[:, 0], gradient[:, 1], gradient[:, 2]
        curl = np.stack([c[:, 1] - b[:, 2], a[:, 2] - c[:, 0], b[:, 0] - a[:, 1]], axis=1)
        potential = np.einsum("nij,nj->ni", gradient[:, :3], offset)
        eddies += weight[:, None] * curl + np.cross(slope, potential)
        gusts += weight * (gradient[:, 3] * offset).sum(axis=1)
    return np.column_stack([eddies, gusts])


def bake(texels, gradients):
    """Sample texel centres with `texels` samples per cell on each axis."""
    side = texels * CELLS
    centres = (np.arange(side) + 0.5) / texels
    points = np.stack(np.meshgrid(centres, centres, centres, indexing="ij"), axis=-1).reshape(-1, 3)
    blocks = [exact(points[i : i + 200_000], gradients) for i in range(0, len(points), 200_000)]
    return np.concatenate(blocks).reshape(side, side, side, 4)


def read(tile, points, texels):
    """Blend eight texels around each point, wrapping at the tile edges."""
    place = points * texels - 0.5
    first = np.floor(place).astype(int)
    part = place - first
    total = 0
    for corner in CORNERS:
        x, y, z = ((first + corner) % len(tile)).T
        weight = np.where(corner, part, 1 - part).prod(axis=1)
        total = total + weight[:, None] * tile[x, y, z]
    return total


def rms(vectors):
    """Return the square root of the mean of the squared vector lengths."""
    return np.sqrt((vectors**2).sum(axis=-1).mean())


def main():
    print("texels per cell | eddy error | eddy speed lost | gust error | size")
    for texels in (4, 6, 8, 12, 16):
        results = []
        for seed in SEEDS:
            random = np.random.default_rng(seed)
            gradients = DIRECTIONS[random.integers(0, 12, (CELLS, CELLS, CELLS, 4))]
            points = random.random((POINTS, 3)) * CELLS
            truth = exact(points, gradients)
            blended = read(bake(texels, gradients), points, texels)

            # At full gust strength the wind adds twice the noise times `gust_strength`.
            # Double the noise error to express it as a fraction of that strength.
            speed = rms(truth[:, :3])
            results.append((
                rms(blended[:, :3] - truth[:, :3]) / speed,
                1 - rms(blended[:, :3]) / speed,
                2 * rms(blended[:, 3:] - truth[:, 3:]),
            ))
        eddy, lost, gust = 100 * np.mean(results, axis=0)
        size = (texels * CELLS) ** 3 * 8 / 1e6
        print(f"{texels:15} | {eddy:9.2f}% | {lost:14.2f}% | {gust:9.2f}% | {size:.1f} MB")


if __name__ == "__main__":
    main()
