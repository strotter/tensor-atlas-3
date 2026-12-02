import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { useFrame, type ThreeEvent } from '@react-three/fiber';
import { Html } from '@react-three/drei';
import gsap from 'gsap';
import type { TensorCheckpointProvider, TensorComponentKind, TileSummary } from '../data';
import { computeLayout, tileElevation, type LayoutMode, type LayoutResult } from './layouts';
import { parseAtlasShaders, SHADE_MODE_INDEX, type ShadeMode } from './shader';

export interface AtlasMeshProps {
  provider: TensorCheckpointProvider;
  layout: LayoutMode;
  shadeMode: ShadeMode;
  contours: number;
  selectedTileIndex: number;
  hoveredTileIndex: number | null;
  focusedLayer: number | null;
  expandedLayer: number | null;
  showLandmarkPins: boolean;
  onSelectTile: (tileIndex: number) => void;
  onHoverTile: (tileIndex: number | null) => void;
  onLayoutComputed: (result: LayoutResult) => void;
  onMorphProgress: (progress: number) => void;
}

const GROUP_ID_MAP = {
  embedding: 0,
  layernorm: 1,
  attention: 2,
  mlp: 3,
} as const;

function formatTileCoords(tile: TileSummary): string {
  return `${tile.shortName}[${tile.rowStart}:${tile.rowEnd}, ${tile.colStart}:${tile.colEnd}]`;
}

function getTileWorldPos(layout: LayoutResult, idx: number): [number, number, number] {
  const i3 = idx * 3;
  return [
    layout.positions[i3] ?? 0,
    layout.positions[i3 + 1] ?? 0,
    layout.positions[i3 + 2] ?? 0,
  ];
}

function getTileTopPos(layout: LayoutResult, idx: number): [number, number, number] {
  const i3 = idx * 3;
  const x = layout.positions[i3] ?? 0;
  const y = layout.positions[i3 + 1] ?? 0;
  const z = layout.positions[i3 + 2] ?? 0;
  const sy = layout.scales[i3 + 1] ?? 0.4;
  return [x, y + sy * 0.52 + 0.15, z];
}

/** Builds wireframe bounding box line segments around the top outlier tiles */
function buildOutlierMarkerSegments(
  layout: LayoutResult,
  tiles: readonly TileSummary[],
  maxMarkers = 160
): Float32Array {
  // Rank outlier tiles by severity so markers stay crisp and uncluttered
  const indices = Array.from(layout.outlierIndices);
  indices.sort((a, b) => tiles[b].maxAbs - tiles[a].maxAbs);
  const chosen = indices.slice(0, maxMarkers);

  // 12 edges per wireframe box * 2 endpoints * 3 floats = 72 floats per box
  const verts = new Float32Array(chosen.length * 72);
  const q = new THREE.Quaternion();
  const pos = new THREE.Vector3();
  const scl = new THREE.Vector3();
  const corners = [
    new THREE.Vector3(-0.5, -0.5, -0.5),
    new THREE.Vector3(0.5, -0.5, -0.5),
    new THREE.Vector3(0.5, 0.5, -0.5),
    new THREE.Vector3(-0.5, 0.5, -0.5),
    new THREE.Vector3(-0.5, -0.5, 0.5),
    new THREE.Vector3(0.5, -0.5, 0.5),
    new THREE.Vector3(0.5, 0.5, 0.5),
    new THREE.Vector3(-0.5, 0.5, 0.5),
  ];
  const worldCorners = corners.map(() => new THREE.Vector3());
  const edges: readonly [number, number][] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
  ];

  let ptr = 0;
  for (let m = 0; m < chosen.length; m++) {
    const idx = chosen[m];
    const i3 = idx * 3;
    const i4 = idx * 4;
    pos.set(layout.positions[i3], layout.positions[i3 + 1], layout.positions[i3 + 2]);
    q.set(
      layout.quaternions[i4],
      layout.quaternions[i4 + 1],
      layout.quaternions[i4 + 2],
      layout.quaternions[i4 + 3]
    );
    // Slightly inflate bounding marker around the outlier tile
    const pad = 0.08;
    scl.set(
      layout.scales[i3] + pad,
      layout.scales[i3 + 1] + pad,
      layout.scales[i3 + 2] + pad
    );

    for (let c = 0; c < 8; c++) {
      worldCorners[c].copy(corners[c]).multiply(scl).applyQuaternion(q).add(pos);
    }
    for (let e = 0; e < 12; e++) {
      const a = worldCorners[edges[e][0]];
      const b = worldCorners[edges[e][1]];
      verts[ptr++] = a.x;
      verts[ptr++] = a.y;
      verts[ptr++] = a.z;
      verts[ptr++] = b.x;
      verts[ptr++] = b.y;
      verts[ptr++] = b.z;
    }
  }
  return verts;
}

const EXPANDED_SUBSHELL_LABELS: {
  comp: TensorComponentKind;
  label: string;
  angle: number;
  orbitR: number;
  yOff: number;
}[] = [
  { comp: 'input_layernorm', label: 'in_ln', angle: 0, orbitR: 2.5, yOff: 2.5 },
  { comp: 'post_attention_layernorm', label: 'post_ln', angle: Math.PI, orbitR: 2.5, yOff: -2.5 },
  { comp: 'q_proj', label: 'attn.q', angle: 0.35, orbitR: 4.5, yOff: 2.5 },
  { comp: 'k_proj', label: 'attn.k', angle: 1.65, orbitR: 4.5, yOff: 1.9 },
  { comp: 'v_proj', label: 'attn.v', angle: 2.95, orbitR: 4.5, yOff: -1.9 },
  { comp: 'o_proj', label: 'attn.o', angle: 4.35, orbitR: 4.5, yOff: -2.5 },
  { comp: 'gate_proj', label: 'mlp.gate', angle: 0.9, orbitR: 8.2, yOff: 2.4 },
  { comp: 'up_proj', label: 'mlp.up', angle: 3.0, orbitR: 8.2, yOff: 1.8 },
  { comp: 'down_proj', label: 'mlp.down', angle: 5.1, orbitR: 8.2, yOff: 1.6 },
];

export const AtlasMesh: React.FC<AtlasMeshProps> = ({
  provider,
  layout,
  shadeMode,
  contours,
  selectedTileIndex,
  hoveredTileIndex,
  focusedLayer,
  expandedLayer,
  showLandmarkPins,
  onSelectTile,
  onHoverTile,
  onLayoutComputed,
  onMorphProgress,
}) => {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const tiles = useMemo(() => provider.getAllTiles(), [provider]);
  const count = tiles.length;

  // Cache layout buffers so switching back is instant
  const layoutCacheRef = useRef<Map<string, LayoutResult>>(new Map());
  const getOrComputeLayout = (mode: LayoutMode, expLayer: number | null): LayoutResult => {
    const key = mode === 'spine' ? `${mode}:${expLayer ?? 'none'}` : mode;
    const cached = layoutCacheRef.current.get(key);
    if (cached) return cached;
    const built = computeLayout(mode, provider, expLayer);
    layoutCacheRef.current.set(key, built);
    return built;
  };

  // Initial layout (synchronous on mount)
  const initialLayout = useMemo(() => getOrComputeLayout(layout, expandedLayer), []);
  const [activeLayout, setActiveLayout] = useState<LayoutResult>(initialLayout);

  // Persistent GPU morph state
  const morphStateRef = useRef<{ value: number }>({ value: 1.0 });
  const tweenRef = useRef<gsap.core.Tween | null>(null);
  const currentFromRef = useRef<{
    pos: Float32Array;
    rot: Float32Array;
    scl: Float32Array;
  }>({
    pos: new Float32Array(initialLayout.positions),
    rot: new Float32Array(initialLayout.quaternions),
    scl: new Float32Array(initialLayout.scales),
  });
  const currentToRef = useRef<{
    pos: Float32Array;
    rot: Float32Array;
    scl: Float32Array;
  }>({
    pos: new Float32Array(initialLayout.positions),
    rot: new Float32Array(initialLayout.quaternions),
    scl: new Float32Array(initialLayout.scales),
  });

  // Geometry with all static + dynamic instanced buffer attributes
  const geometry = useMemo(() => {
    const base = new THREE.BoxGeometry(1, 1, 1);

    const aFromPos = new THREE.InstancedBufferAttribute(
      new Float32Array(initialLayout.positions),
      3
    );
    const aFromRot = new THREE.InstancedBufferAttribute(
      new Float32Array(initialLayout.quaternions),
      4
    );
    const aFromScale = new THREE.InstancedBufferAttribute(
      new Float32Array(initialLayout.scales),
      3
    );

    const aToPos = new THREE.InstancedBufferAttribute(
      new Float32Array(initialLayout.positions),
      3
    );
    const aToRot = new THREE.InstancedBufferAttribute(
      new Float32Array(initialLayout.quaternions),
      4
    );
    const aToScale = new THREE.InstancedBufferAttribute(
      new Float32Array(initialLayout.scales),
      3
    );

    const metricsArr = new Float32Array(count * 4);
    const extraArr = new Float32Array(count * 4);
    const metaArr = new Float32Array(count * 4);

    for (let i = 0; i < count; i++) {
      const t = tiles[i];
      const i4 = i * 4;
      metricsArr[i4] = t.signedPeak;
      metricsArr[i4 + 1] = t.maxAbs;
      metricsArr[i4 + 2] = t.rmsRatio;
      metricsArr[i4 + 3] = t.variance;

      extraArr[i4] = t.kurtosis;
      extraArr[i4 + 1] = t.sparsity;
      extraArr[i4 + 2] = t.isOutlier ? 1.0 : 0.0;
      extraArr[i4 + 3] = t.coherence;

      // layerIndex in [-1..28] -> normalized [0..1]
      metaArr[i4] = (t.layerIndex + 1) / 29.0;
      metaArr[i4 + 1] = GROUP_ID_MAP[t.group];
      metaArr[i4 + 2] = t.globalIndex;
      metaArr[i4 + 3] = tileElevation(t);
    }

    base.setAttribute('aFromPos', aFromPos);
    base.setAttribute('aFromRot', aFromRot);
    base.setAttribute('aFromScale', aFromScale);
    base.setAttribute('aToPos', aToPos);
    base.setAttribute('aToRot', aToRot);
    base.setAttribute('aToScale', aToScale);
    base.setAttribute('aMetrics', new THREE.InstancedBufferAttribute(metricsArr, 4));
    base.setAttribute('aExtra', new THREE.InstancedBufferAttribute(extraArr, 4));
    base.setAttribute('aMeta', new THREE.InstancedBufferAttribute(metaArr, 4));

    return base;
  }, [count, initialLayout, tiles]);

  // Custom GLSL ShaderMaterial built directly from atlas.glsl
  const material = useMemo(() => {
    const { vertexShader, fragmentShader } = parseAtlasShaders();
    return new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      transparent: true,
      depthWrite: true,
      side: THREE.DoubleSide,
      uniforms: {
        uMorph: { value: 1.0 },
        uTime: { value: 0.0 },
        uShadeMode: { value: SHADE_MODE_INDEX[shadeMode] },
        uContours: { value: contours },
        uSelectedId: { value: selectedTileIndex },
        uHoveredId: { value: hoveredTileIndex ?? -1 },
        uFocusedLayer: { value: focusedLayer ?? -99 },
        uCurtainShimmer: { value: layout === 'curtain' ? 1.0 : 0.0 },
      },
    });
  }, []);

  // Sync instanceMatrix so Three.js raycasting matches exact world tile poses
  const syncInstanceMatrices = (res: LayoutResult) => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const mat = new THREE.Matrix4();
    const pos = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    const scl = new THREE.Vector3();
    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      pos.set(res.positions[i3], res.positions[i3 + 1], res.positions[i3 + 2]);
      quat.set(
        res.quaternions[i4],
        res.quaternions[i4 + 1],
        res.quaternions[i4 + 2],
        res.quaternions[i4 + 3]
      );
      scl.set(res.scales[i3], res.scales[i3 + 1], res.scales[i3 + 2]);
      mat.compose(pos, quat, scl);
      mesh.setMatrixAt(i, mat);
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
  };

  // Sync initial matrices & notify parent on mount
  useEffect(() => {
    syncInstanceMatrices(initialLayout);
    onLayoutComputed(initialLayout);
  }, []);

  // Morph smoothly via GSAP whenever layout or expandedLayer changes
  const isFirstRenderRef = useRef(true);
  useEffect(() => {
    if (isFirstRenderRef.current) {
      isFirstRenderRef.current = false;
      return;
    }

    const nextLayout = getOrComputeLayout(layout, expandedLayer);

    // Snapshot current interpolated pose into aFrom* so mid-morph interruptions never snap
    const m = morphStateRef.current.value;
    const prevFrom = currentFromRef.current;
    const prevTo = currentToRef.current;
    const snapPos = new Float32Array(count * 3);
    const snapRot = new Float32Array(count * 4);
    const snapScl = new Float32Array(count * 3);

    const qA = new THREE.Quaternion();
    const qB = new THREE.Quaternion();
    const qOut = new THREE.Quaternion();

    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      snapPos[i3] = prevFrom.pos[i3] + (prevTo.pos[i3] - prevFrom.pos[i3]) * m;
      snapPos[i3 + 1] = prevFrom.pos[i3 + 1] + (prevTo.pos[i3 + 1] - prevFrom.pos[i3 + 1]) * m;
      snapPos[i3 + 2] = prevFrom.pos[i3 + 2] + (prevTo.pos[i3 + 2] - prevFrom.pos[i3 + 2]) * m;

      snapScl[i3] = prevFrom.scl[i3] + (prevTo.scl[i3] - prevFrom.scl[i3]) * m;
      snapScl[i3 + 1] = prevFrom.scl[i3 + 1] + (prevTo.scl[i3 + 1] - prevFrom.scl[i3 + 1]) * m;
      snapScl[i3 + 2] = prevFrom.scl[i3 + 2] + (prevTo.scl[i3 + 2] - prevFrom.scl[i3 + 2]) * m;

      qA.set(prevFrom.rot[i4], prevFrom.rot[i4 + 1], prevFrom.rot[i4 + 2], prevFrom.rot[i4 + 3]);
      qB.set(prevTo.rot[i4], prevTo.rot[i4 + 1], prevTo.rot[i4 + 2], prevTo.rot[i4 + 3]);
      qOut.copy(qA).slerp(qB, m);
      snapRot[i4] = qOut.x;
      snapRot[i4 + 1] = qOut.y;
      snapRot[i4 + 2] = qOut.z;
      snapRot[i4 + 3] = qOut.w;
    }

    currentFromRef.current = { pos: snapPos, rot: snapRot, scl: snapScl };
    currentToRef.current = {
      pos: nextLayout.positions,
      rot: nextLayout.quaternions,
      scl: nextLayout.scales,
    };

    const aFromPos = geometry.getAttribute('aFromPos') as THREE.InstancedBufferAttribute;
    const aFromRot = geometry.getAttribute('aFromRot') as THREE.InstancedBufferAttribute;
    const aFromScale = geometry.getAttribute('aFromScale') as THREE.InstancedBufferAttribute;
    const aToPos = geometry.getAttribute('aToPos') as THREE.InstancedBufferAttribute;
    const aToRot = geometry.getAttribute('aToRot') as THREE.InstancedBufferAttribute;
    const aToScale = geometry.getAttribute('aToScale') as THREE.InstancedBufferAttribute;

    aFromPos.copyArray(snapPos);
    aFromPos.needsUpdate = true;
    aFromRot.copyArray(snapRot);
    aFromRot.needsUpdate = true;
    aFromScale.copyArray(snapScl);
    aFromScale.needsUpdate = true;

    aToPos.copyArray(nextLayout.positions);
    aToPos.needsUpdate = true;
    aToRot.copyArray(nextLayout.quaternions);
    aToRot.needsUpdate = true;
    aToScale.copyArray(nextLayout.scales);
    aToScale.needsUpdate = true;

    // Update raycast matrices & overlay state
    syncInstanceMatrices(nextLayout);
    setActiveLayout(nextLayout);
    onLayoutComputed(nextLayout);

    if (tweenRef.current) tweenRef.current.kill();
    morphStateRef.current.value = 0.0;
    material.uniforms.uMorph.value = 0.0;
    onMorphProgress(0.0);

    tweenRef.current = gsap.to(morphStateRef.current, {
      value: 1.0,
      duration: 1.25,
      ease: 'power3.inOut',
      onUpdate: () => {
        material.uniforms.uMorph.value = morphStateRef.current.value;
        onMorphProgress(morphStateRef.current.value);
      },
      onComplete: () => {
        material.uniforms.uMorph.value = 1.0;
        onMorphProgress(1.0);
      },
    });
  }, [layout, expandedLayer]);

  // Keep lightweight shader uniforms in sync without rebuilding geometry
  useEffect(() => {
    material.uniforms.uShadeMode.value = SHADE_MODE_INDEX[shadeMode];
    // In outlier-xray mode, disable depthWrite on translucent normal glass? Keep true with alpha for clean overlap
    material.depthWrite = shadeMode !== 'outlier-xray';
  }, [shadeMode, material]);

  useEffect(() => {
    material.uniforms.uContours.value = contours;
  }, [contours, material]);

  useEffect(() => {
    material.uniforms.uSelectedId.value = selectedTileIndex;
  }, [selectedTileIndex, material]);

  useEffect(() => {
    material.uniforms.uHoveredId.value = hoveredTileIndex ?? -1;
  }, [hoveredTileIndex, material]);

  useEffect(() => {
    material.uniforms.uFocusedLayer.value = focusedLayer ?? -99;
  }, [focusedLayer, material]);

  useEffect(() => {
    material.uniforms.uCurtainShimmer.value = layout === 'curtain' ? 1.0 : 0.0;
  }, [layout, material]);

  useFrame((_, delta) => {
    material.uniforms.uTime.value += Math.min(delta, 0.05);
  });

  // Structural filament geometry (spine rails, board borders, curtain hangers, torus rings, scatter axes)
  const filamentGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(activeLayout.filamentPositions, 3));
    return g;
  }, [activeLayout]);

  // Glowing red/amber wireframe bounding markers over top outlier tiles
  const outlierMarkerGeo = useMemo(() => {
    const verts = buildOutlierMarkerSegments(activeLayout, tiles, 150);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    return g;
  }, [activeLayout, tiles]);

  // Landmark outlier pins (signature L27.post_ln 192.0 spike + L26/L27 MLP hotspots)
  const landmarkTiles = useMemo(() => {
    const top = provider.getTopOutlierTiles(16);
    const picks: TileSummary[] = [];
    const seenTensors = new Set<string>();
    for (const t of top) {
      if (t.globalIndex === selectedTileIndex) continue;
      if (seenTensors.has(t.tensorId)) continue;
      picks.push(t);
      seenTensors.add(t.tensorId);
      if (picks.length >= 2) break;
    }
    return picks;
  }, [provider, selectedTileIndex]);

  const selectedTile = tiles[selectedTileIndex];
  const hoveredTile = hoveredTileIndex !== null ? tiles[hoveredTileIndex] : null;

  const handlePointerMove = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    if (e.instanceId !== undefined && e.instanceId !== hoveredTileIndex) {
      onHoverTile(e.instanceId);
      document.body.style.cursor = 'pointer';
    }
  };

  const handlePointerOut = () => {
    onHoverTile(null);
    document.body.style.cursor = 'default';
  };

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (e.instanceId !== undefined) {
      onSelectTile(e.instanceId);
    }
  };

  const expandedCenterY =
    layout === 'spine' && expandedLayer !== null
      ? activeLayout.layerCenters.get(expandedLayer)?.[1] ?? 0
      : 0;

  return (
    <group>
      {/* Main High-Density Instanced Weight Atlas */}
      <instancedMesh
        ref={meshRef}
        args={[geometry, material, count]}
        frustumCulled={false}
        onPointerMove={handlePointerMove}
        onPointerOut={handlePointerOut}
        onClick={handleClick}
      />

      {/* Architectural Filaments / Guides / Axes */}
      <lineSegments geometry={filamentGeo} frustumCulled={false}>
        <lineBasicMaterial
          color={layout === 'scatter' ? '#365878' : '#243447'}
          transparent
          opacity={layout === 'spine' ? 0.55 : 0.42}
        />
      </lineSegments>

      {/* Glowing Red/Amber Bounding Markers over Outlier Tiles */}
      <lineSegments geometry={outlierMarkerGeo} frustumCulled={false}>
        <lineBasicMaterial
          color={shadeMode === 'outlier-xray' ? '#ff3355' : '#ff5533'}
          transparent
          opacity={layout === 'wall' || shadeMode === 'outlier-xray' ? 0.85 : 0.48}
        />
      </lineSegments>

      {/* Persistent 3D Callout Pin for Selected Tile */}
      {selectedTile && (
        <Html
          position={getTileTopPos(activeLayout, selectedTile.globalIndex)}
          center={false}
          zIndexRange={[40, 0]}
          style={{ pointerEvents: 'none' }}
        >
          <div className="callout-pin callout-pin--selected">
            <div className="callout-leader" />
            <div className="callout-box">
              <div className="callout-head">
                <span className="callout-dot" />
                <span className="callout-coord">{formatTileCoords(selectedTile)}</span>
              </div>
              <div className="callout-metrics">
                <span className={selectedTile.isOutlier ? 'metric-hot' : 'metric-val'}>
                  max|w| {selectedTile.maxAbs.toFixed(selectedTile.maxAbs >= 10 ? 1 : 2)}
                </span>
                <span className="metric-sep">·</span>
                <span className="metric-rms">rms {selectedTile.rmsRatio.toFixed(2)}x</span>
                {selectedTile.outlierCount > 0 && (
                  <>
                    <span className="metric-sep">·</span>
                    <span className="metric-hot">{selectedTile.outlierCount} out</span>
                  </>
                )}
              </div>
            </div>
          </div>
        </Html>
      )}

      {/* Live Hover Callout Pin */}
      {hoveredTile && hoveredTile.globalIndex !== selectedTileIndex && (
        <Html
          position={getTileTopPos(activeLayout, hoveredTile.globalIndex)}
          center={false}
          zIndexRange={[50, 0]}
          style={{ pointerEvents: 'none' }}
        >
          <div className="callout-pin callout-pin--hover">
            <div className="callout-leader callout-leader--hover" />
            <div className="callout-box callout-box--hover">
              <span className="callout-coord">{formatTileCoords(hoveredTile)}</span>
              <span className="metric-sep">·</span>
              <span className={hoveredTile.isOutlier ? 'metric-hot' : 'metric-val'}>
                max|w| {hoveredTile.maxAbs.toFixed(hoveredTile.maxAbs >= 10 ? 1 : 2)}
              </span>
              <span className="metric-sep">·</span>
              <span className="metric-rms">rms {hoveredTile.rmsRatio.toFixed(2)}x</span>
            </div>
          </div>
        </Html>
      )}

      {/* Landmark Outlier Callout Pins */}
      {showLandmarkPins &&
        landmarkTiles.map((tile) => (
          <Html
            key={tile.globalIndex}
            position={getTileTopPos(activeLayout, tile.globalIndex)}
            center={false}
            zIndexRange={[20, 0]}
            style={{ pointerEvents: 'none' }}
          >
            <div className="callout-pin callout-pin--landmark">
              <div className="callout-leader callout-leader--landmark" />
              <div className="callout-box callout-box--landmark">
                <span className="callout-coord">{tile.shortName}</span>
                <span className="metric-sep">·</span>
                <span className="metric-hot">
                  max|w| {tile.maxAbs.toFixed(tile.maxAbs >= 10 ? 1 : 2)}
                </span>
              </div>
            </div>
          </Html>
        ))}

      {/* Orbiting Sub-Shell Labels when a Spine Layer is Expanded (:zoom layer N) */}
      {layout === 'spine' &&
        expandedLayer !== null &&
        expandedLayer >= 0 &&
        expandedLayer < 28 &&
        EXPANDED_SUBSHELL_LABELS.map((item) => (
          <Html
            key={item.comp}
            position={[
              Math.cos(item.angle) * item.orbitR,
              expandedCenterY + item.yOff,
              Math.sin(item.angle) * item.orbitR,
            ]}
            center
            zIndexRange={[25, 0]}
            style={{ pointerEvents: 'none' }}
          >
            <div className="subshell-tag">
              L{String(expandedLayer).padStart(2, '0')}.{item.label}
            </div>
          </Html>
        ))}

      {/* Analytical Phase-Space Axis Labels in Scatter Layout */}
      {layout === 'scatter' && (
        <>
          <Html position={[28.5, -13.2, -20]} center style={{ pointerEvents: 'none' }}>
            <div className="axis-tag">X :: log10(RMS) →</div>
          </Html>
          <Html position={[-24, 25, -20]} center style={{ pointerEvents: 'none' }}>
            <div className="axis-tag axis-tag--hot">Y :: max|w| (log) ↑</div>
          </Html>
          <Html position={[-24, -13.2, 23]} center style={{ pointerEvents: 'none' }}>
            <div className="axis-tag">Z :: kurtosis (heavy-tail) →</div>
          </Html>
          <Html position={[26, 0.8, 22]} center style={{ pointerEvents: 'none' }}>
            <div className="axis-tag axis-tag--warn">3σ anomaly plane</div>
          </Html>
        </>
      )}

      {/* Wall Layout Row / Section Landmarks */}
      {layout === 'wall' && (
        <>
          <Html position={getTileWorldPos(activeLayout, 0)} center style={{ pointerEvents: 'none' }}>
            <div className="region-tag">embed_tokens [151936×1024]</div>
          </Html>
          <Html
            position={[
              (activeLayout.layerCenters.get(28)?.[0] ?? 32),
              2.6,
              (activeLayout.layerCenters.get(28)?.[2] ?? 20),
            ]}
            center
            style={{ pointerEvents: 'none' }}
          >
            <div className="region-tag">lm_head (tied == embed)</div>
          </Html>
        </>
      )}
    </group>
  );
};
