import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

interface EarthGlobe3DProps {
  className?: string;
  interactive?: boolean;
  focusIndia?: boolean;
  showControlsHint?: boolean;
  height?: string;
}

const INDIA_AOIS = [
  { name: 'New Delhi (NRSC / NCR)', lat: 28.6139, lon: 77.209, role: 'Urban Monitoring AOI' },
  { name: 'Bengaluru (Space Command)', lat: 12.9716, lon: 77.5946, role: 'Mission Reference Node' },
  { name: 'Ludhiana (Punjab)', lat: 30.901, lon: 75.8573, role: 'Agriculture AOI' },
  { name: 'Guwahati (Assam)', lat: 26.1445, lon: 91.7362, role: 'Flood Delta AOI' },
  { name: 'Ahmedabad (Gujarat)', lat: 23.0225, lon: 72.5714, role: 'Semi-Arid Calibration AOI' },
  { name: 'Hyderabad (Telangana)', lat: 17.385, lon: 78.4867, role: 'Remote Sensing Node' },
];

const _vecA = new THREE.Vector3();
const _vecB = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0);

function detectSoftwareGl(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

function latLonToVec3(lat: number, lon: number, radius: number, out = new THREE.Vector3()): THREE.Vector3 {
  const phi = ((90 - lat) * Math.PI) / 180;
  const theta = ((lon + 180) * Math.PI) / 180;
  out.set(
    -radius * Math.sin(phi) * Math.cos(theta),
    radius * Math.cos(phi),
    radius * Math.sin(phi) * Math.sin(theta)
  );
  return out;
}

function drawPolygon(
  ctx: CanvasRenderingContext2D,
  coords: Array<[number, number]>,
  w: number,
  h: number,
  fill: string | CanvasGradient,
  stroke?: string,
  lineWidth = 1
) {
  ctx.beginPath();
  coords.forEach(([lon, lat], i) => {
    const x = ((lon + 180) / 360) * w;
    const y = ((90 - lat) / 180) * h;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }
}

function createEarthTextures() {
  const width = 2048;
  const height = 1024;

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = width;
  albedoCanvas.height = height;
  const ctx = albedoCanvas.getContext('2d')!;

  // Deep midnight ocean bathymetry
  const oceanGrad = ctx.createLinearGradient(0, 0, 0, height);
  oceanGrad.addColorStop(0, '#0c233c');
  oceanGrad.addColorStop(0.25, '#071b33');
  oceanGrad.addColorStop(0.5, '#05152a');
  oceanGrad.addColorStop(0.75, '#071b33');
  oceanGrad.addColorStop(1, '#0d2642');
  ctx.fillStyle = oceanGrad;
  ctx.fillRect(0, 0, width, height);

  // Subtle ocean depth noise bands
  for (let i = 0; i < 420; i++) {
    const rx = (i * 197) % width;
    const ry = (i * 83) % height;
    const rad = 20 + (i % 55);
    const rg = ctx.createRadialGradient(rx, ry, 2, rx, ry, rad);
    rg.addColorStop(0, 'rgba(20, 72, 118, 0.14)');
    rg.addColorStop(1, 'rgba(5, 21, 42, 0)');
    ctx.fillStyle = rg;
    ctx.fillRect(rx - rad, ry - rad, rad * 2, rad * 2);
  }

  // Stylized yet geographically faithful world continents (equirectangular lon/lat)
  const continents: Array<{ pts: Array<[number, number]>; fill: string; highlight?: boolean }> = [
    // North America
    {
      pts: [[-168, 66], [-142, 70], [-95, 70], [-64, 60], [-53, 47], [-66, 44], [-75, 35], [-81, 25], [-97, 26], [-96, 18], [-84, 9], [-78, 8], [-86, 13], [-105, 20], [-115, 32], [-124, 42], [-135, 58], [-162, 55]],
      fill: '#133042',
    },
    // Greenland
    {
      pts: [[-52, 60], [-42, 61], [-18, 72], [-22, 82], [-56, 82], [-72, 77], [-58, 68]],
      fill: '#23445e',
    },
    // South America
    {
      pts: [[-78, 10], [-62, 10], [-49, 2], [-35, -6], [-39, -18], [-48, -28], [-58, -38], [-68, -54], [-74, -50], [-71, -30], [-78, -12], [-81, -4]],
      fill: '#12353d',
    },
    // Europe
    {
      pts: [[-9, 36], [3, 42], [-4, 48], [8, 54], [5, 60], [16, 68], [30, 70], [42, 66], [32, 50], [27, 41], [19, 38], [12, 44], [2, 39]],
      fill: '#183649',
    },
    // Africa
    {
      pts: [[-17, 15], [-12, 28], [-5, 35], [10, 37], [25, 32], [33, 31], [43, 12], [51, 12], [41, -4], [40, -16], [32, -28], [20, -35], [15, -24], [12, -6], [8, 4], [-7, 5], [-14, 10]],
      fill: '#1f3640',
    },
    // Eurasia (mainland without India tip for crisp India highlight)
    {
      pts: [[28, 41], [42, 42], [48, 45], [40, 66], [68, 72], [105, 75], [142, 72], [176, 66], [160, 58], [142, 53], [130, 42], [122, 39], [122, 30], [116, 22], [108, 20], [105, 10], [100, 14], [97, 18], [92, 22], [88, 22], [72, 24], [66, 25], [56, 26], [48, 30], [36, 36]],
      fill: '#163143',
    },
    // Arabian Peninsula
    {
      pts: [[35, 30], [43, 12], [53, 15], [59, 22], [52, 25], [48, 30], [39, 32]],
      fill: '#2a3c47',
    },
    // India Subcontinent (crisp glowing emphasis)
    {
      pts: [
        [68.2, 23.8], [69.5, 22.0], [72.6, 21.6], [72.8, 19.0], [74.0, 15.0], [76.2, 10.0],
        [77.5, 8.1], [79.8, 10.4], [80.3, 13.1], [82.2, 16.9], [85.8, 19.8], [88.9, 22.2],
        [91.8, 22.5], [95.0, 26.8], [97.1, 28.0], [92.0, 27.6], [88.1, 27.8], [84.0, 27.5],
        [80.2, 30.2], [77.8, 32.5], [75.0, 34.5], [74.0, 32.8], [71.0, 28.0], [69.5, 26.2],
      ],
      fill: '#14495e',
      highlight: true,
    },
    // Sri Lanka
    {
      pts: [[79.7, 9.8], [80.8, 8.8], [81.8, 7.2], [80.5, 5.9], [79.8, 7.2]],
      fill: '#184b60',
      highlight: true,
    },
    // Japan
    {
      pts: [[130, 31], [136, 34], [141, 38], [145, 44], [141, 45], [138, 39], [132, 34]],
      fill: '#1d4054',
    },
    // Indonesia / SE Asia islands
    {
      pts: [[95, 5], [104, -5], [116, -8], [118, -6], [106, -3], [98, 4]],
      fill: '#143844',
    },
    {
      pts: [[109, 2], [118, 6], [118, -2], [111, -3]],
      fill: '#143844',
    },
    // Australia
    {
      pts: [[114, -22], [122, -17], [136, -12], [142, -11], [153, -27], [149, -37], [138, -36], [125, -34], [114, -34]],
      fill: '#233b46',
    },
    // Antarctica
    {
      pts: [[-180, -72], [-120, -75], [-60, -68], [0, -72], [60, -70], [120, -68], [180, -72], [180, -90], [-180, -90]],
      fill: '#2a4a66',
    },
  ];

  continents.forEach((c) => {
    drawPolygon(
      ctx,
      c.pts,
      width,
      height,
      c.fill,
      c.highlight ? 'rgba(34, 211, 238, 0.92)' : 'rgba(56, 189, 248, 0.28)',
      c.highlight ? 2.4 : 1.0
    );
  });

  // Subtle city lights on India and global hubs
  const hubs: Array<[number, number, number]> = [
    [77.2, 28.6, 5], // Delhi
    [72.8, 19.0, 4], // Mumbai
    [77.6, 12.9, 4], // Bengaluru
    [88.3, 22.5, 4], // Kolkata
    [80.2, 13.0, 3.5], // Chennai
    [78.5, 17.4, 3.5], // Hyderabad
    [72.6, 23.0, 3.5], // Ahmedabad
    [75.8, 30.9, 3], // Punjab
    [91.7, 26.1, 3], // Guwahati
    [55.3, 25.2, 3], // Dubai
    [103.8, 1.3, 3], // Singapore
    [139.7, 35.7, 4], // Tokyo
    [121.5, 31.2, 3.5], // Shanghai
    [2.3, 48.8, 3.5], // Paris
    [-0.1, 51.5, 3.5], // London
    [-74.0, 40.7, 4], // NYC
  ];

  hubs.forEach(([lon, lat, r]) => {
    const x = ((lon + 180) / 360) * width;
    const y = ((90 - lat) / 180) * height;
    const g = ctx.createRadialGradient(x, y, 0.5, x, y, r * 3.5);
    g.addColorStop(0, 'rgba(251, 191, 36, 0.95)');
    g.addColorStop(0.35, 'rgba(245, 158, 11, 0.45)');
    g.addColorStop(1, 'rgba(245, 158, 11, 0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r * 3.5, 0, Math.PI * 2);
    ctx.fill();
  });

  // Subtle equirectangular graticule on texture
  ctx.strokeStyle = 'rgba(34, 211, 238, 0.12)';
  ctx.lineWidth = 0.8;
  for (let lon = -180; lon <= 180; lon += 30) {
    const x = ((lon + 180) / 360) * width;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let lat = -60; lat <= 60; lat += 30) {
    const y = ((90 - lat) / 180) * height;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  // Cloud layer texture
  const cloudCanvas = document.createElement('canvas');
  cloudCanvas.width = 1024;
  cloudCanvas.height = 512;
  const cCtx = cloudCanvas.getContext('2d')!;
  cCtx.clearRect(0, 0, 1024, 512);
  for (let i = 0; i < 190; i++) {
    const cx = (i * 173 + 41) % 1024;
    const cy = 50 + ((i * 97) % 412);
    const rx = 28 + (i % 60);
    const ry = 8 + (i % 20);
    const grad = cCtx.createRadialGradient(cx, cy, 2, cx, cy, rx);
    grad.addColorStop(0, 'rgba(210, 235, 255, 0.2)');
    grad.addColorStop(1, 'rgba(210, 235, 255, 0)');
    cCtx.save();
    cCtx.translate(cx, cy);
    cCtx.scale(1, ry / rx);
    cCtx.translate(-cx, -cy);
    cCtx.fillStyle = grad;
    cCtx.beginPath();
    cCtx.arc(cx, cy, rx, 0, Math.PI * 2);
    cCtx.fill();
    cCtx.restore();
  }

  const albedoTex = new THREE.CanvasTexture(albedoCanvas);
  albedoTex.colorSpace = THREE.SRGBColorSpace;
  const cloudTex = new THREE.CanvasTexture(cloudCanvas);
  cloudTex.colorSpace = THREE.SRGBColorSpace;

  return { albedoTex, cloudTex };
}

function buildCompositeSatellite(accentHex: number): THREE.Group {
  const sat = new THREE.Group();

  const goldFoil = new THREE.MeshStandardMaterial({
    color: 0xd9a038,
    metalness: 0.92,
    roughness: 0.24,
  });
  const chassisDark = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    metalness: 0.85,
    roughness: 0.35,
  });
  const solarMat = new THREE.MeshStandardMaterial({
    color: 0x0b3a66,
    emissive: new THREE.Color(accentHex),
    emissiveIntensity: 0.35,
    metalness: 0.7,
    roughness: 0.18,
  });
  const opticMat = new THREE.MeshStandardMaterial({
    color: 0x22d3ee,
    emissive: 0x06b6d4,
    emissiveIntensity: 1.2,
    roughness: 0.1,
    metalness: 0.5,
  });

  // Primary spacecraft bus
  const bus = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.085, 0.14), goldFoil);
  sat.add(bus);

  // Structural adapter collar
  const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.044, 0.04, 12), chassisDark);
  collar.position.set(0, -0.055, 0);
  sat.add(collar);

  // Nadir optical telescope lens
  const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.02, 16), opticMat);
  lens.position.set(0, -0.075, 0);
  sat.add(lens);

  // Twin deployable solar wings
  const boom = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 0.58, 8), chassisDark);
  boom.rotation.z = Math.PI / 2;
  sat.add(boom);

  const leftWing = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.008, 0.095), solarMat);
  leftWing.position.set(-0.2, 0, 0);
  sat.add(leftWing);

  const rightWing = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.008, 0.095), solarMat);
  rightWing.position.set(0.2, 0, 0);
  sat.add(rightWing);

  // High-gain S-band dish
  const dish = new THREE.Mesh(new THREE.ConeGeometry(0.032, 0.022, 12, 1, true), chassisDark);
  dish.position.set(0, 0.06, 0.02);
  dish.rotation.x = Math.PI * 0.2;
  sat.add(dish);

  return sat;
}

export function EarthGlobe3D({
  className = '',
  interactive = true,
  focusIndia = true,
  showControlsHint = true,
  height = '100%',
}: EarthGlobe3DProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [selectedAoi, setSelectedAoi] = useState(INDIA_AOIS[0]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareGl();
    const width = container.clientWidth || 640;
    const h = container.clientHeight || 520;

    const scene = new THREE.Scene();
    scene.background = null;

    const camera = new THREE.PerspectiveCamera(42, width / h, 0.1, 100);
    // Position camera looking directly at Indian subcontinent (lat ~20N, lon ~78E)
    if (focusIndia) {
      const targetDir = latLonToVec3(20, 78, 5.2);
      camera.position.copy(targetDir);
    } else {
      camera.position.set(0, 1.5, 5.2);
    }

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      alpha: true,
      powerPreference: 'high-performance',
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, h);
    container.appendChild(renderer.domElement);

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    scene.environment = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    pmremGenerator.dispose();

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.06;
    controls.enablePan = false;
    controls.enableZoom = interactive;
    controls.enableRotate = interactive;
    controls.minDistance = 2.9;
    controls.maxDistance = 8.2;

    // Warm/cool orbital lighting rig
    const keyLight = new THREE.DirectionalLight(0xfff4df, 2.6);
    keyLight.position.set(5, 3, 5);
    scene.add(keyLight);

    const hemiLight = new THREE.HemisphereLight(0x38bdf8, 0x050811, 1.1);
    scene.add(hemiLight);

    const rimLight = new THREE.DirectionalLight(0x22d3ee, 1.4);
    rimLight.position.set(-5, 2, -4);
    scene.add(rimLight);

    const earthGroup = new THREE.Group();
    scene.add(earthGroup);

    const EARTH_RADIUS = 1.85;
    const { albedoTex, cloudTex } = createEarthTextures();
    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    albedoTex.anisotropy = maxAniso;

    const earthGeo = new THREE.SphereGeometry(EARTH_RADIUS, 64, 48);
    const earthMat = new THREE.MeshStandardMaterial({
      map: albedoTex,
      roughness: 0.72,
      metalness: 0.14,
      emissive: new THREE.Color(0x062038),
      emissiveIntensity: 0.35,
    });
    const earthMesh = new THREE.Mesh(earthGeo, earthMat);
    earthGroup.add(earthMesh);

    // Subtle cloud layer
    const cloudGeo = new THREE.SphereGeometry(EARTH_RADIUS + 0.028, 48, 36);
    const cloudMat = new THREE.MeshStandardMaterial({
      map: cloudTex,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
      roughness: 0.9,
    });
    const cloudMesh = new THREE.Mesh(cloudGeo, cloudMat);
    earthGroup.add(cloudMesh);

    // Custom GLSL Fresnel Atmosphere Glow
    const atmosGeo = new THREE.SphereGeometry(EARTH_RADIUS + 0.16, 48, 36);
    const atmosMat = new THREE.ShaderMaterial({
      uniforms: {
        glowColor: { value: new THREE.Color(0x22d3ee) },
      },
      vertexShader: `
        varying vec3 vNormal;
        varying vec3 vViewPos;
        void main() {
          vNormal = normalize(normalMatrix * normal);
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vViewPos = -mv.xyz;
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: `
        uniform vec3 glowColor;
        varying vec3 vNormal;
        varying vec3 vViewPos;
        void main() {
          vec3 viewDir = normalize(vViewPos);
          float intensity = pow(0.66 - dot(vNormal, viewDir), 3.2);
          gl_FragColor = vec4(glowColor, clamp(intensity, 0.0, 0.85));
        }
      `,
      blending: THREE.AdditiveBlending,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
    });
    const atmosMesh = new THREE.Mesh(atmosGeo, atmosMat);
    scene.add(atmosMesh);

    // Wireframe lat/lon outer grid ring
    const gridGeo = new THREE.SphereGeometry(EARTH_RADIUS + 0.06, 24, 16);
    const gridMat = new THREE.MeshBasicMaterial({
      color: 0x3b82f6,
      wireframe: true,
      transparent: true,
      opacity: 0.06,
      depthWrite: false,
    });
    const gridMesh = new THREE.Mesh(gridGeo, gridMat);
    earthGroup.add(gridMesh);

    // Glowing observation points across India
    const pinGeo = new THREE.SphereGeometry(0.028, 12, 12);
    const pinMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
    const ringGeo = new THREE.RingGeometry(0.042, 0.058, 24);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
    });

    const aoiPositions: THREE.Vector3[] = [];
    INDIA_AOIS.forEach((aoi) => {
      const pos = latLonToVec3(aoi.lat, aoi.lon, EARTH_RADIUS + 0.015);
      aoiPositions.push(pos);
      const pin = new THREE.Mesh(pinGeo, pinMat);
      pin.position.copy(pos);
      earthGroup.add(pin);

      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.position.copy(pos).multiplyScalar(1.003);
      ring.lookAt(pos.clone().multiplyScalar(2));
      earthGroup.add(ring);
    });

    // Orbit paths & composite 3D satellites
    const orbits = [
      { radius: 2.38, tiltX: 0.42, tiltZ: 0.18, speed: 0.28, phase: 0.6, color: 0x22d3ee },
      { radius: 2.58, tiltX: -0.68, tiltZ: 0.35, speed: 0.22, phase: 2.4, color: 0x3b82f6 },
      { radius: 2.74, tiltX: 0.88, tiltZ: -0.22, speed: 0.17, phase: 4.1, color: 0x8b5cf6 },
    ];

    const satNodes: Array<{
      group: THREE.Group;
      sat: THREE.Group;
      beam: THREE.Mesh;
      speed: number;
      radius: number;
      phase: number;
    }> = [];

    const beamGeo = new THREE.CylinderGeometry(0.004, 0.06, 1, 12, 1, true);
    beamGeo.translate(0, -0.5, 0);

    orbits.forEach((o) => {
      const orbitGroup = new THREE.Group();
      orbitGroup.rotation.x = o.tiltX;
      orbitGroup.rotation.z = o.tiltZ;
      scene.add(orbitGroup);

      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= 128; i++) {
        const a = (i / 128) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * o.radius, 0, Math.sin(a) * o.radius));
      }
      const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
      const lineMat = new THREE.LineBasicMaterial({
        color: o.color,
        transparent: true,
        opacity: 0.35,
      });
      orbitGroup.add(new THREE.Line(lineGeo, lineMat));

      const sat = buildCompositeSatellite(o.color);
      orbitGroup.add(sat);

      const beamMat = new THREE.MeshBasicMaterial({
        color: o.color,
        transparent: true,
        opacity: 0.22,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const beam = new THREE.Mesh(beamGeo, beamMat);
      orbitGroup.add(beam);

      satNodes.push({ group: orbitGroup, sat, beam, speed: o.speed, radius: o.radius, phase: o.phase });
    });

    // Ambient orbital starfield
    const starCount = 650;
    const starPositions = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const r = 10 + (i % 15) * 0.9;
      const theta = ((i * 239) % 360) * (Math.PI / 180);
      const phi = Math.acos(1 - 2 * ((i * 0.6180339) % 1));
      starPositions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      starPositions[i * 3 + 1] = r * Math.cos(phi);
      starPositions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPositions, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0xbae6fd,
      size: 0.055,
      transparent: true,
      opacity: 0.65,
    });
    scene.add(new THREE.Points(starGeo, starMat));

    const clock = new THREE.Clock();
    let frameId = 0;
    let disposed = false;

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (!gl || typeof gl.fenceSync !== 'function') {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    function tick() {
      if (disposed) return;
      const delta = Math.min(clock.getDelta(), 0.05);
      const elapsed = clock.elapsedTime;

      earthGroup.rotation.y += delta * 0.045;
      cloudMesh.rotation.y += delta * 0.015;

      satNodes.forEach((node) => {
        const angle = elapsed * node.speed + node.phase;
        const sx = Math.cos(angle) * node.radius;
        const sz = Math.sin(angle) * node.radius;
        node.sat.position.set(sx, 0, sz);
        node.sat.lookAt(0, 0, 0);

        // Aim nadir beam directly toward Earth center
        _vecA.set(sx, 0, sz);
        const distToSurface = Math.max(0.1, _vecA.length() - EARTH_RADIUS);
        node.beam.position.copy(_vecA);
        _vecB.copy(_vecA).normalize().negate();
        node.beam.quaternion.setFromUnitVectors(_up, _vecB.negate());
        node.beam.scale.set(1, distToSurface, 1);
      });

      controls.update();
      renderer.render(scene, camera);

      if (isSoftwareGl) {
        afterDraw(tick);
      } else {
        frameId = requestAnimationFrame(tick);
      }
    }

    tick();

    const handleResize = () => {
      if (!container || disposed) return;
      const nw = container.clientWidth || 640;
      const nh = container.clientHeight || 520;
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    };

    window.addEventListener('resize', handleResize);

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      window.removeEventListener('resize', handleResize);
      controls.dispose();
      albedoTex.dispose();
      cloudTex.dispose();
      earthGeo.dispose();
      earthMat.dispose();
      cloudGeo.dispose();
      cloudMat.dispose();
      atmosGeo.dispose();
      atmosMat.dispose();
      gridGeo.dispose();
      gridMat.dispose();
      starGeo.dispose();
      starMat.dispose();
      pinGeo.dispose();
      pinMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      beamGeo.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [interactive, focusIndia]);

  return (
    <div className={`relative w-full overflow-hidden ${className}`} style={{ height }}>
      <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />
      {showControlsHint && (
        <div className="pointer-events-auto absolute bottom-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-slate-300/90">
          <div className="flex flex-wrap items-center gap-1.5 bg-[#050811]/85 border border-[#1e2d4d] px-2.5 py-1.5 rounded">
            <span className="text-amber-400">AOI</span>
            <select
              aria-label="Select India reference AOI"
              value={selectedAoi.name}
              onChange={(e) => {
                const found = INDIA_AOIS.find((a) => a.name === e.target.value);
                if (found) setSelectedAoi(found);
              }}
              className="bg-transparent text-slate-100 outline-none cursor-pointer pr-1"
            >
              {INDIA_AOIS.map((a) => (
                <option key={a.name} value={a.name} className="bg-[#0b1120] text-slate-100">
                  {a.name}
                </option>
              ))}
            </select>
            <span className="text-slate-500">·</span>
            <span className="tabular-nums text-cyan-300">
              {selectedAoi.lat.toFixed(2)}°N, {selectedAoi.lon.toFixed(2)}°E
            </span>
          </div>
          <span className="bg-[#050811]/80 border border-[#1e2d4d] px-2 py-1 rounded text-[11px] text-slate-400">
            Reference orbital visualization · Drag to orbit
          </span>
        </div>
      )}
    </div>
  );
}
