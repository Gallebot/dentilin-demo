"""Export centred LPS surfaces as a self-contained glTF 2.0 binary."""

import json
import struct

import numpy as np


def export_glb(meshes: dict[str, tuple], scale: float, extras: dict) -> bytes:
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('La escala debe ser positiva y finita.')
    surfaces = []
    for name, (vertices, faces, color, alpha) in meshes.items():
        if not len(faces):
            continue
        vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
                or not np.issubdtype(faces.dtype, np.integer)
                or faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError(f'Geometría inválida: {name}')
        rgba = np.array([*color, alpha], dtype=float)
        if (rgba.shape != (4,) or not np.isfinite(rgba).all()
                or np.any(rgba < 0) or np.any(rgba[:3] > 255) or alpha > 1):
            raise ValueError(f'Color u opacidad inválidos: {name}')
        surfaces.append((name, vertices, faces, rgba))
    if not surfaces:
        raise ValueError('No hay superficies con triángulos para exportar.')
    low = np.min([v.min(axis=0) for _, v, _, _ in surfaces], axis=0)
    high = np.max([v.max(axis=0) for _, v, _, _ in surfaces], axis=0)
    centre = low + (high - low) / 2
    document = {'asset': {'version': '2.0', 'extras': extras}, 'scene': 0,
                'scenes': [{'nodes': list(range(len(surfaces)))}], 'nodes': [],
                'meshes': [], 'materials': [], 'accessors': [], 'bufferViews': []}
    binary = bytearray()

    def accessor(array, component_type, kind, target, bounds=False):
        view = {'buffer': 0, 'byteOffset': len(binary), 'byteLength': array.nbytes, 'target': target}
        document['bufferViews'].append(view)
        binary.extend(array.tobytes())
        binary.extend(b'\0' * (-len(binary) % 4))
        entry = {'bufferView': len(document['bufferViews']) - 1, 'componentType': component_type,
                 'count': len(array), 'type': kind}
        if bounds:
            entry.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        document['accessors'].append(entry)
        return len(document['accessors']) - 1

    # shortcut: no decimation; large meshes may be slow on Quest, upgrade above ~500k triangles.
    for index, (name, vertices, faces, rgba) in enumerate(surfaces):
        relative = (vertices - centre) * scale
        positions = np.asarray(relative[:, [0, 2, 1]] * [1, 1, -1], dtype='<f4')
        if not np.isfinite(positions).all():
            raise ValueError(f'Coordenadas fuera del rango float32: {name}')
        normals = np.zeros(positions.shape, dtype=np.float64)
        triangles = positions[faces].astype(np.float64)
        face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        for corner in range(3):
            np.add.at(normals, faces[:, corner], face_normals)
        lengths = np.linalg.norm(normals, axis=1)
        normals[lengths == 0] = (0, 1, 0)
        normals /= np.where(lengths > 0, lengths, 1)[:, None]
        position = accessor(positions, 5126, 'VEC3', 34962, bounds=True)
        normal = accessor(normals.astype('<f4'), 5126, 'VEC3', 34962)
        indices = accessor(faces.astype('<u4').ravel(), 5125, 'SCALAR', 34963)
        material = {'pbrMetallicRoughness': {'baseColorFactor': [*(rgba[:3] / 255), float(rgba[3])],
                                           'metallicFactor': 0, 'roughnessFactor': .6},
                    'doubleSided': True}
        if rgba[3] < 1:
            material['alphaMode'] = 'BLEND'
        document['materials'].append(material)
        document['meshes'].append({'primitives': [{'attributes': {'POSITION': position, 'NORMAL': normal},
                                                  'indices': indices, 'material': index}]})
        document['nodes'].append({'name': name, 'mesh': index})
    document['buffers'] = [{'byteLength': len(binary)}]
    encoded = json.dumps(document, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    encoded += b' ' * (-len(encoded) % 4)
    return (struct.pack('<4sII', b'glTF', 2, 28 + len(encoded) + len(binary))
            + struct.pack('<I4s', len(encoded), b'JSON') + encoded
            + struct.pack('<I4s', len(binary), b'BIN\0') + binary)
