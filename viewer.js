import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const QUADRANT_COLORS = {1: '#f44336', 2: '#2196f3', 3: '#4caf50', 4: '#ff9800'};
const MARK = '#ffce3c';
let example = null, selected = null, model = null, view = null;

function create3D() {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, .001, 10);
    const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.domElement.setAttribute('role', 'img');
    renderer.domElement.setAttribute('aria-label', 'Modelo 3D dental: arrastra para girar y usa la rueda para ampliar');
    $('preview').prepend(renderer.domElement);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x455568, 2));
    const light = new THREE.DirectionalLight(0xffffff, 2.5);
    light.position.set(1, 2, 3);
    scene.add(light);
    const controls = new OrbitControls(camera, renderer.domElement);
    // Solo se dibuja cuando algo cambia: la página no consume GPU en reposo.
    const render = () => renderer.render(scene, camera);
    controls.addEventListener('change', render);
    new ResizeObserver(() => {
        const {clientWidth: width, clientHeight: height} = $('preview');
        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
        render();
    }).observe($('preview'));
    return {scene, camera, controls, render, loader: new GLTFLoader()};
}

function resetView() {
    if (!model) return;
    const size = new THREE.Box3().setFromObject(model).getSize(new THREE.Vector3()).length();
    view.camera.position.set(0, size * .08, size);
    view.controls.target.set(0, 0, 0);
    view.controls.update();
    view.render();
}

function paint3D() {
    if (!model) return;
    for (const mesh of model.children) {
        const {tooth, color, opacity} = mesh.userData;
        const marked = tooth !== null && tooth === selected;
        mesh.visible = tooth !== null || $('bones').checked;
        mesh.material.color.copy(marked ? new THREE.Color(MARK) : color);
        mesh.material.opacity = selected === null || marked ? opacity : opacity * .25;
        mesh.material.transparent = mesh.material.opacity < 1;
        mesh.material.depthWrite = !mesh.material.transparent;
    }
    view.render();
}

async function load3D(current) {
    if (!view) return;
    if (model) {
        view.scene.remove(model);
        for (const mesh of model.children) { mesh.geometry.dispose(); mesh.material.dispose(); }
        model = null;
        view.render();
    }
    $('loading').textContent = 'Cargando modelo 3D…';
    try {
        const gltf = await view.loader.loadAsync(`examples/${current.id}.glb`);
        if (example !== current) return; // El visitante ya eligió otra radiografía.
        model = gltf.scene;
        for (const mesh of model.children) {
            const match = /^Diente FDI (\d+)$/.exec(mesh.userData.name ?? mesh.name);
            mesh.material = mesh.material.clone(); // Varias piezas comparten material en el archivo.
            Object.assign(mesh.userData, {tooth: match ? Number(match[1]) : null,
                color: mesh.material.color.clone(), opacity: mesh.material.opacity});
        }
        view.scene.add(model);
        $('loading').textContent = '';
        paint3D();
        resetView();
    } catch (error) {
        if (example === current) $('loading').textContent = `No se pudo cargar el modelo 3D: ${error.message}`;
    }
}

function select(fdi) {
    selected = selected === fdi ? null : fdi;
    const tooth = example.teeth.find(item => item.fdi === selected);
    $('detail').textContent = tooth
        ? `FDI ${tooth.fdi} · ${tooth.name} · confianza del detector ${Math.round(tooth.score * 100)} %`
        : 'Toca un diente en la radiografía o en el esquema.';
    $('xray').querySelectorAll('polygon').forEach(item => item.classList.toggle('selected', Number(item.dataset.fdi) === selected));
    $('chart').querySelectorAll('button').forEach(item => item.setAttribute('aria-pressed', Number(item.textContent) === selected));
    paint3D();
}

function drawXray({id, width, height, teeth}) {
    const svg = document.createElementNS(SVG, 'svg'), image = document.createElementNS(SVG, 'image');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', `Radiografía panorámica con ${teeth.length} dientes detectados`);
    image.setAttribute('href', `examples/${id}.jpg`);
    image.setAttribute('width', width);
    image.setAttribute('height', height);
    svg.append(image, ...teeth.map(tooth => {
        const shape = document.createElementNS(SVG, 'polygon'), title = document.createElementNS(SVG, 'title');
        shape.setAttribute('points', tooth.outline.join(' '));
        shape.setAttribute('fill', QUADRANT_COLORS[Math.floor(tooth.fdi / 10)]);
        shape.setAttribute('stroke', QUADRANT_COLORS[Math.floor(tooth.fdi / 10)]);
        shape.dataset.fdi = tooth.fdi;
        title.textContent = `FDI ${tooth.fdi} · ${tooth.name}`;
        shape.append(title);
        shape.onclick = () => select(tooth.fdi);
        return shape;
    }));
    $('xray').replaceChildren(svg);
}

function drawChart(teeth) {
    // Disposición habitual del odontograma: la derecha del paciente queda a la izquierda.
    const quadrants = {1: [8, 7, 6, 5, 4, 3, 2, 1], 2: [1, 2, 3, 4, 5, 6, 7, 8], 4: [8, 7, 6, 5, 4, 3, 2, 1], 3: [1, 2, 3, 4, 5, 6, 7, 8]};
    $('chart').replaceChildren(...[1, 2, 4, 3].map(quadrant => {
        const group = document.createElement('div');
        group.style.setProperty('--quadrant', QUADRANT_COLORS[quadrant]);
        group.append(...quadrants[quadrant].map(position => {
            const fdi = quadrant * 10 + position, tooth = teeth.find(item => item.fdi === fdi);
            const button = document.createElement('button');
            button.textContent = fdi;
            button.disabled = !tooth;
            button.title = tooth ? tooth.name : 'No detectado';
            button.setAttribute('aria-label', tooth ? `FDI ${fdi}, ${tooth.name}` : `FDI ${fdi}, no detectado`);
            button.onclick = () => select(fdi);
            return button;
        }));
        return group;
    }));
}

function open(next) {
    example = next;
    selected = null;
    $('examples').querySelectorAll('button').forEach(item => item.setAttribute('aria-pressed', item.dataset.id === next.id));
    $('count').textContent = `${next.teeth.length} de 32 posiciones`;
    $('download').href = `examples/${next.id}.glb`;
    drawXray(next);
    drawChart(next.teeth);
    load3D(next);
    select(null);
}

$('contours').onchange = () => $('xray').classList.toggle('plain', !$('contours').checked);
$('bones').onchange = paint3D;
$('reset').onclick = resetView;

try {
    view = create3D();
} catch {
    $('loading').textContent = 'Este navegador no permite ver gráficos 3D (WebGL). Puedes descargar el modelo.';
}
try {
    const response = await fetch('examples/index.json');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const examples = await response.json();
    $('examples').replaceChildren(...examples.map((item, index) => {
        const button = document.createElement('button'), image = document.createElement('img');
        image.src = `examples/${item.id}.jpg`;
        image.alt = '';
        button.dataset.id = item.id;
        button.append(image, `Radiografía ${index + 1}`);
        button.onclick = () => open(item);
        return button;
    }));
    open(examples[0]);
} catch (error) {
    $('loading').textContent = `No se pudieron cargar los ejemplos: ${error.message}`;
}
