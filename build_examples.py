"""Analiza examples/*.jpg y guarda los resultados que muestra la página.

Requiere los pesos en models/ (no se distribuyen): python build_examples.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.measure import approximate_polygon, find_contours

from runtime.cbct import label_color
from runtime.glb import export_glb
from runtime.inference import fdi_to_spanish_name, load_fdi_model, preprocess_image, run_fdi_inference
from runtime.pano3d import load_reconstructor, reconstruct_teeth

ROOT = Path(__file__).resolve().parent
EXAMPLES, MODELS = ROOT / 'examples', ROOT / 'models'
DISCLAIMER = ('EXPERIMENTAL · NO está a escala; no apto para uso clínico. '
              'Derivado de ToothFairy2, CC BY-NC-SA 4.0.')


def outline(mask: np.ndarray) -> list:
    """Contorno mayor de la máscara en píxeles de la imagen; el borde añadido cierra las que tocan el límite."""
    contour = max(find_contours(np.pad(mask, 1).astype(float), .5), key=len)
    return (approximate_polygon(contour, 1.5)[:, ::-1] - 1).round().astype(int).tolist()


def main() -> None:
    cpu = torch.device('cpu')
    detector, size = load_fdi_model(MODELS / 'fdi.pt', cpu)
    reconstructor, metadata = load_reconstructor(MODELS / 'pano3d.pt')
    index = []
    for path in sorted(EXAMPLES.glob('*.jpg')):
        with Image.open(path) as image:
            tensor, original, geometry = preprocess_image(image, size)
        teeth = run_fdi_inference(detector, tensor, geometry, cpu)
        meshes, _ = reconstruct_teeth(reconstructor, metadata, original, teeth)
        surfaces = {f'Diente FDI {fdi}': (*mesh, label_color(fdi), 1.0) for fdi, mesh in meshes.items()}
        path.with_suffix('.glb').write_bytes(
            export_glb(surfaces, .12, {'units': 'relative', 'disclaimer': DISCLAIMER}))
        index.append({'id': path.stem, 'width': original.width, 'height': original.height, 'teeth': [
            {'fdi': t['fdi'], 'name': fdi_to_spanish_name(t['fdi']), 'score': round(t['score'], 3),
             'outline': outline(t['mask'])} for t in teeth]})
        print(f'{path.stem}: {len(teeth)} dientes, {len(meshes)} en 3D')
    (EXAMPLES / 'index.json').write_text(json.dumps(index, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')


if __name__ == '__main__':
    main()
