---
title: Dentilin Demo
emoji: 🦷
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
short_description: De radiografía panorámica a dientes FDI y modelo 3D
---

# Dentilin · Demo

Explora cinco radiografías panorámicas analizadas con Dentilin: cada diente localizado, su número FDI y un modelo 3D
estimado de los dientes que puedes girar y descargar en formato GLB.

**Pruébala en línea:** <https://huggingface.co/spaces/Gallebot/dentilin-demo>

> **Experimental, no es un producto sanitario.** No sirve para diagnosticar, medir ni planificar tratamientos.

Los resultados están generados de antemano, tal como los produjo el sistema y con sus errores. La página es estática:
no analiza imágenes nuevas, no recibe archivos y no necesita servidor ni GPU.

## Cómo funciona

| Paso | Método | Resultado en pruebas internas |
|---|---|---|
| Detección, contorno y número FDI | Mask R-CNN ResNet-50 FPN, 535 panorámicas de entrenamiento | F1 0.906 (78 radiografías) y 0.937 (32 radiografías) |
| Forma 3D de cada diente | Red de ocupación 32³ entrenada con 17 estudios CBCT | Dice 0.80 sobre proyecciones **sintéticas** |

## Límites

- La validación externa y la revisión odontológica siguen pendientes.
- El 3D no se ha validado con panorámicas reales. Una sola imagen no contiene la profundidad: la curva de la
  arcada es una aproximación y el modelo no está a escala.
- Solo reconoce dentición permanente. Puede confundir piezas vecinas, prótesis, implantes y terceros molares.

## Ejecución local

Necesitas [Git](https://git-scm.com/downloads), [Python 3](https://www.python.org/downloads/) y conexión a internet
(three.js se carga de jsDelivr). No hay que instalar dependencias ni hace falta GPU.

```bash
git clone https://github.com/Gallebot/dentilin-demo.git
cd dentilin-demo
python -m http.server 8000
```

Abre <http://localhost:8000> y elige una de las cinco radiografías incluidas. Para terminar, pulsa `Ctrl+C`.

- **Sin Git:** en [GitHub](https://github.com/Gallebot/dentilin-demo), **Code → Download ZIP**; descomprímelo y ejecuta
  el último comando dentro de la carpeta.
- **En macOS o Linux**, si `python` no existe, usa `python3`.
- Abrir `index.html` con doble clic no funciona: el navegador bloquea la carga de los ejemplos.

| Ruta | Contenido |
|---|---|
| `index.html`, `viewer.js` | Página y visor 3D |
| `examples/` | Radiografías, modelos GLB y detecciones (`index.json`) |
| `runtime/`, `build_examples.py` | Código de análisis que generó los ejemplos |

Los pesos entrenados **no se distribuyen**, por lo que `build_examples.py` solo funciona para quien los tenga en
`models/`.

Comprobación de los ejemplos: `python -m unittest discover -s tests`.

## Datos y licencias

| Material | Origen | Licencia |
|---|---|---|
| `examples/*.jpg` (reducidas y recomprimidas) | [Dental Panoramic Radiography Dataset](https://doi.org/10.17632/jrz4nj82zv.1), Chowdhury, Awsaf, Rahman y Rahaman. No se usaron para entrenar el detector | CC BY 4.0 |
| Entrenamiento del detector | [OPG teeth segmentation and numbering](https://doi.org/10.5281/zenodo.10538750), Adnan | CC BY 4.0 |
| Entrenamiento del detector | [Teeth Segmentation on dental X-ray images](https://www.kaggle.com/datasets/humansintheloop/teeth-segmentation-on-dental-x-ray-images), Humans in the Loop | CC0 1.0 |
| `examples/*.glb` | Derivados de [ToothFairy2](https://toothfairy2.grand-challenge.org/dataset/) | CC BY-NC-SA 4.0, **solo uso no comercial** |

Referencias de ToothFairy2:

1. Bolelli, F., Lumetti, L., van Nistelrooij, N. et al. *Multi-structure segmentation in CBCT volumes: The ToothFairy2 challenge.* Medical Image Analysis, 104095. <https://doi.org/10.1016/j.media.2026.104095>
2. Bolelli, F., Marchesini, K., van Nistelrooij, N. et al. (2025). *Segmenting Maxillofacial Structures in CBCT Volumes.* CVPR.
3. Lumetti, L., Pipoli, V., Bolelli, F., Ficarra, E. y Grana, C. (2024). *Enhancing Patch-Based Learning for the Segmentation of the Mandibular Canal.* IEEE Access. <https://doi.org/10.1109/ACCESS.2024.3408629>
