import { useEffect, useRef } from 'react';
import * as THREE from 'three';

const PIPELINE_NODES = [
  'Input',
  'Validation',
  'CRS Align',
  'Normalize',
  'Tiling',
  'Tensor Prep',
  'EDSR SR',
];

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

interface Pipeline3DProps {
  activeIndex?: number;
}

export function Pipeline3D({ activeIndex = 0 }: Pipeline3DProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const activeRef = useRef(activeIndex);
  activeRef.current = activeIndex;

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareGl();
    const width = container.clientWidth || 720;
    const height = container.clientHeight || 190;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, width / height, 0.1, 100);
    camera.position.set(0, 2.8, 9.2);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: !isSoftwareGl, alpha: true });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0x38bdf8, 0x050811, 1.4));
    const dir = new THREE.DirectionalLight(0xfff1d6, 2.0);
    dir.position.set(4, 6, 5);
    scene.add(dir);

    const nodeMeshes: THREE.Mesh[] = [];
    const spacing = 2.05;
    const startX = -((PIPELINE_NODES.length - 1) * spacing) / 2;

    const boxGeo = new THREE.BoxGeometry(0.95, 0.65, 0.95);
    const railGeo = new THREE.BoxGeometry((PIPELINE_NODES.length - 1) * spacing, 0.04, 0.04);
    const railMat = new THREE.MeshBasicMaterial({ color: 0x1e3a5f, transparent: true, opacity: 0.9 });
    scene.add(new THREE.Mesh(railGeo, railMat));

    PIPELINE_NODES.forEach((_, idx) => {
      const mat = new THREE.MeshStandardMaterial({
        color: idx <= activeRef.current ? 0x0e7490 : 0x131d35,
        emissive: idx === activeRef.current ? 0x06b6d4 : 0x05152a,
        emissiveIntensity: idx === activeRef.current ? 0.85 : 0.25,
        metalness: 0.65,
        roughness: 0.28,
      });
      const mesh = new THREE.Mesh(boxGeo, mat);
      mesh.position.set(startX + idx * spacing, 0, 0);
      scene.add(mesh);
      nodeMeshes.push(mesh);
    });

    const packetGeo = new THREE.SphereGeometry(0.11, 12, 12);
    const packetMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
    const packet = new THREE.Mesh(packetGeo, packetMat);
    scene.add(packet);

    const clock = new THREE.Clock();
    let frameId = 0;
    let disposed = false;

    const tick = () => {
      if (disposed) return;
      const t = clock.getElapsedTime();
      const span = (PIPELINE_NODES.length - 1) * spacing;
      packet.position.x = startX + ((t * 2.2) % span);
      packet.position.y = Math.sin(t * 4) * 0.14;

      nodeMeshes.forEach((m, idx) => {
        const mat = m.material as THREE.MeshStandardMaterial;
        const isCurrent = idx === activeRef.current;
        m.rotation.y = Math.sin(t * 0.9 + idx * 0.5) * 0.18;
        m.position.y = isCurrent ? 0.16 : 0;
        mat.color.setHex(idx <= activeRef.current ? 0x0891b2 : 0x131d35);
        mat.emissive.setHex(isCurrent ? 0x22d3ee : 0x082f49);
        mat.emissiveIntensity = isCurrent ? 0.9 : 0.25;
      });

      renderer.render(scene, camera);
      if (isSoftwareGl) {
        frameId = window.setTimeout(tick, 110);
      } else {
        frameId = requestAnimationFrame(tick);
      }
    };
    tick();

    const onResize = () => {
      if (!container || disposed) return;
      const nw = container.clientWidth || 720;
      const nh = container.clientHeight || 190;
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    };
    window.addEventListener('resize', onResize);

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      window.removeEventListener('resize', onResize);
      boxGeo.dispose();
      railGeo.dispose();
      railMat.dispose();
      packetGeo.dispose();
      packetMat.dispose();
      nodeMeshes.forEach((m) => (m.material as THREE.Material).dispose());
      renderer.dispose();
      if (renderer.domElement.parentNode === container) container.removeChild(renderer.domElement);
    };
  }, []);

  return (
    <div className="relative w-full h-48 rounded-lg border border-[#1e2d4d] bg-[#070b17] overflow-hidden">
      <div ref={mountRef} className="w-full h-full" />
      <div className="absolute bottom-2 inset-x-3 flex items-center justify-between text-[11px] font-mono text-slate-400">
        {PIPELINE_NODES.map((n, i) => (
          <span key={n} className={i === activeIndex ? 'text-cyan-300 font-medium' : 'text-slate-500'}>
            {n}
          </span>
        ))}
      </div>
    </div>
  );
}
