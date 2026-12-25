"""Experimental tooth reconstruction; trained on local synthetic projections."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn

from .cbct import FDI_LABELS, surface_mesh


REFERENCE_STRUCTURES = {1: .35, 2: .35, 3: 1.0, 4: 1.0, 5: .3, 6: .3, 7: .3}


def load_reference(path: Path) -> dict:
    """Reference CBCT anatomy (tools/build_anatomy_reference.py): LPS mm meshes plus FDI tooth centroids."""
    with np.load(path, allow_pickle=False) as data:
        return {'case': str(data['case']),
                'centroids': {int(f): c for f, c in zip(data['fdi'], data['centroids'])},
                'structures': {int(label): (data[f'v{label}'], data[f'f{label}'])
                               for label in REFERENCE_STRUCTURES if f'v{label}' in data}}


def reference_anatomy(meshes: dict, reference: dict) -> dict:
    """Place the reference CBCT bones around the estimated teeth with a similarity fit on shared FDI centroids."""
    from .cbct import STRUCTURE_NAMES, label_color
    shared = sorted(set(meshes) & set(reference['centroids']))
    if len(shared) < 4:
        return {}
    source = np.array([reference['centroids'][fdi] for fdi in shared], dtype=float)
    target = np.array([meshes[fdi][0].mean(axis=0) for fdi in shared], dtype=float)
    source_centre, target_centre = source.mean(axis=0), target.mean(axis=0)
    a, b = source - source_centre, target - target_centre
    if np.linalg.matrix_rank(a, tol=1e-6 * max(np.abs(a).max(), 1e-12)) < 2:
        return {}
    # Umeyama: proper rotation (both spaces are LPS), uniform scale, translation.
    u, sigma, vt = np.linalg.svd(b.T @ a)
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt)) or 1])
    rotation = u @ d @ vt
    scale = float(np.trace(np.diag(sigma) @ d) / (a ** 2).sum())
    return {f'{STRUCTURE_NAMES[label]} (referencia CBCT)':
            ((vertices - source_centre) @ rotation.T * scale + target_centre, faces,
             label_color(label), REFERENCE_STRUCTURES[label])
            for label, (vertices, faces) in reference['structures'].items() if len(faces)}


class ToothReconstructor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(), nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128), nn.SiLU())
        self.fdi = nn.Embedding(49, 16)
        self.seed = nn.Linear(144, 32 * 4 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(32, 16, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose3d(16, 8, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose3d(8, 1, 4, 2, 1))

    def forward(self, patches, fdi):
        features = torch.cat((self.encoder(patches), self.fdi(fdi)), dim=1)
        return self.decoder(self.seed(features).reshape(-1, 32, 4, 4, 4))


def prepare_patch(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = np.asarray(gray, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if gray.ndim != 2 or gray.shape != mask.shape or not np.isfinite(gray).all() or not mask.any():
        raise ValueError('El recorte dental no es válido.')
    y, x = np.nonzero(mask)
    side = max(2, int(np.ceil(max(x.max() - x.min() + 1, y.max() - y.min() + 1) * 1.15)))
    left = int(np.floor((x.min() + x.max() + 1 - side) / 2))
    top = int(np.floor((y.min() + y.max() + 1 - side) / 2))
    box = (left, top, left + side, top + side)
    crop = np.asarray(Image.fromarray(gray).crop(box).resize((64, 64), Image.Resampling.BILINEAR))
    low, high = np.percentile(crop, [1, 99])
    crop = np.clip((crop - low) / max(float(high - low), 1e-6), 0, 1)
    silhouette = np.asarray(Image.fromarray(mask.astype(np.uint8)).crop(box).resize(
        (64, 64), Image.Resampling.NEAREST), dtype=np.float32)
    return np.stack((crop, silhouette)).astype(np.float32)


def assemble_tooth(probability: np.ndarray, box: tuple, image_size: tuple) -> tuple:
    probability = np.asarray(probability)
    if probability.shape != (32, 32, 32) or not np.isfinite(probability).all():
        raise ValueError('La ocupación 3D no es válida.')
    components, count = ndimage.label(probability >= .5)
    if not count:
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    vertices, faces = surface_mesh(components == sizes.argmax(), (1, 1, 1), (0, 0, 0))
    extent = np.maximum(np.ptp(vertices, axis=0), 1)
    vertices = vertices - (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    x1, y1, x2, y2 = box
    width, height = image_size
    center_x = ((x1 + x2) / 2 - width / 2) / width
    center_z = (height / 2 - (y1 + y2) / 2) / width
    scale_x, scale_z = (x2 - x1) / width / extent[0], (y2 - y1) / width / extent[2]
    vertices *= (scale_x, (scale_x + scale_z) / 2, scale_z)
    # shortcut: arch curvature/depth are assumed, until paired real studies establish patient geometry.
    tangent = np.array([1., 2.8 * center_x, 0.])
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0], 0.])
    vertices = vertices @ np.column_stack((tangent, normal, [0, 0, 1])).T
    vertices += (center_x, 1.4 * center_x ** 2, center_z)
    return vertices, faces


def load_reconstructor(path: Path):
    if path.stat().st_size > 20 * 1024 * 1024:
        raise ValueError('Los pesos 3D superan el tamaño admitido.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('state_dict'), dict):
        raise ValueError('El archivo no contiene un estimador dental 3D válido.')
    metadata = checkpoint.get('metadata', {})
    if (not isinstance(metadata, dict) or checkpoint.get('format_version') != 1 or metadata.get('grid_size') != 32
            or metadata.get('method') != 'synthetic_tooth_occupancy_v1'
            or not set(metadata.get('trained_fdi', [])).issubset(FDI_LABELS)
            or not metadata.get('trained_fdi')):
        raise ValueError('Los pesos no corresponden al experimento dental 3D.')
    model = ToothReconstructor()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    return model, metadata


@torch.inference_mode()
def reconstruct_teeth(model, metadata: dict, original: Image.Image, teeth: list[dict]) -> tuple:
    gray = np.asarray(original.convert('L'))
    meshes, skipped = {}, []
    for tooth in teeth:
        fdi = int(tooth['fdi'])
        mask = np.asarray(tooth['mask'], dtype=bool)
        if fdi not in metadata['trained_fdi'] or not mask.any():
            skipped.append(fdi)
            continue
        patch = torch.from_numpy(prepare_patch(gray, mask))[None]
        occupancy = model(patch, torch.tensor([fdi])).sigmoid()[0, 0].numpy()
        y, x = np.nonzero(mask)
        mesh = assemble_tooth(occupancy, (x.min(), y.min(), x.max() + 1, y.max() + 1), original.size)
        if len(mesh[1]):
            meshes[fdi] = mesh
        else:
            skipped.append(fdi)
    return meshes, skipped
