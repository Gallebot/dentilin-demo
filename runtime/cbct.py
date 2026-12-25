"""Geometría dental compartida; la lectura de volúmenes CBCT no forma parte de la demo."""
import numpy as np
from skimage.measure import marching_cubes


FDI_LABELS = {q * 10 + t for q in range(1, 5) for t in range(1, 9)}
STRUCTURE_NAMES = {
    1: 'Mandíbula', 2: 'Maxilar superior',
    3: 'Canal mandibular izquierdo', 4: 'Canal mandibular derecho',
    5: 'Seno maxilar izquierdo', 6: 'Seno maxilar derecho', 7: 'Faringe',
}


def label_color(label: int) -> tuple[int, int, int]:
    palette = [(83, 184, 213), (223, 182, 118), (243, 113, 112), (153, 136, 219),
               (106, 204, 165), (242, 194, 93), (220, 142, 191), (149, 189, 101)]
    return palette[label % len(palette)]


def surface_mesh(mask: np.ndarray, spacing: tuple, origin: tuple) -> tuple[np.ndarray, np.ndarray]:
    if not mask.any():
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)
    # Padding closes surfaces at the field-of-view boundary; subtract its physical offset.
    vertices, faces, _, _ = marching_cubes(np.pad(mask.astype(np.uint8), 1), 0.5,
                                          spacing=spacing[::-1], allow_degenerate=False)
    vertices = vertices[:, ::-1] - np.array(spacing) + np.array(origin)
    return vertices, faces
