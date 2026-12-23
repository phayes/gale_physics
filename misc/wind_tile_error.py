"""Measure how much detail the wind loses when read from a texture.

Prints the numbers behind the accuracy table in `shaders/fields/wind.wesl`. It builds
repeating noise from random gradients, stores it at several resolutions and blends between
texels as a GPU sampler does. It needs NumPy and takes about 15 seconds:

    python3 misc/wind_tile_error.py
"""

import numpy as np

CELLS = 8
POINTS = 40_000
SEEDS = (1, 2)
CORNERS = [np.array(corner) for corner in np.ndindex(2, 2, 2)]

# The 12 unit vectors that point from the centre of a cube to its edges.
SIGNS = [(a, b) for a in (1, -1) for b in (1, -1)]
DIRECTIONS = np.array(
    [(a, b, 0) for a, b in SIGNS] + [(a, 0, b) for a, b in SIGNS] + [(0, a, b) for a, b in SIGNS]
) / np.sqrt(2)


def exact(points, gradients):
    """Return the eddy velocity and gust noise at each point, as four columns."""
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

        # Blend weight of this corner and its slope along each axis.
        weights = np.where(corner, fade, 1 - fade)
        slopes = np.where(corner, fade_slope, -fade_slope)
        weight = weights.prod(axis=1)
        slope = slopes * np.roll(weights, -1, axis=1) * np.roll(weights, 1, axis=1)

        # Three noises form a vector potential, whose curl is the eddy velocity.
        a, b, c = gradient[:, 0], gradient[:, 1], gradient[:, 2]
        curl = np.stack([c[:, 1] - b[:, 2], a[:, 2] - c[:, 0], b[:, 0] - a[:, 1]], axis=1)
        potential = np.einsum("nij,nj->ni", gradient[:, :3], offset)
        eddies += weight[:, None] * curl + np.cross(slope, potential)
        gusts += weight * (gradient[:, 3] * offset).sum(axis=1)
    return np.column_stack([eddies, gusts])


def bake(texels, gradients):
    """Return the tile with `texels` per cell, sampled at texel centres."""
    side = texels * CELLS
    centres = (np.arange(side) + 0.5) / texels
    points = np.stack(np.meshgrid(centres, centres, centres, indexing="ij"), axis=-1).reshape(-1, 3)
    blocks = [exact(points[i : i + 200_000], gradients) for i in range(0, len(points), 200_000)]
    return np.concatenate(blocks).reshape(side, side, side, 4)


def read(tile, points, texels):
    """Blend the eight texels around each point."""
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
    """Return the root mean square length."""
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

            # Gusts add twice the noise times `gust_strength`.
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
