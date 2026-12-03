import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { useFrame, type ThreeEvent } from '@react-three/fiber';
import { Html } from '@react-three/drei';
import gsap from 'gsap';
import type { TemporalCheckpointPair, TileSummary } from '../data';
import { computeLayout, type LayoutMode, type LayoutResult } from './layouts';
import { TensorCompanion } from './TensorCompanion';
import {
  DEFORM_MODE_INDEX,
  parseAtlasShaders,
  SHADE_MODE_INDEX,
  type DeformMode,
  type ShadeMode,
} from './shader';

export type DeltaGainMode = 'auto' | '1x' | '3x';

export interface AtlasMeshProps {
  pair: TemporalCheckpointPair;
  layoutSourceKey: string;
  layout: LayoutMode;
  shadeMode: ShadeMode;
  deformMode: DeformMode;
  gainMode: DeltaGainMode;
  alpha: number;
  alphaRef: React.MutableRefObject<number>;
  direction: 1 | -1;
  contours: number;
  selectedTileIndex: number;
  hoveredTileIndex: number | null;
  focusedLayer: number | null;
  expandedLayer: number | null;
  showLandmarkPins: boolean;
  showDeltaVectors: boolean;
  showGlimmer: boolean;
  focusTarget: React.MutableRefObject<THREE.Vector3>;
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

function formatSigned(v: number): string {
  const s = v >= 0 ? '+' : '-';
  const a = Math.abs(v);
  if (a >= 10) return `${s}${a.toFixed(2)}`;
  if (a >= 1) return `${s}${a.toFixed(3)}`;
  return `${s}${a.toFixed(4)}`;
}

function computeDeltaScale(pair: TemporalCheckpointPair, gainMode: DeltaGainMode): number {
  if (pair.summary.isIdentical) return 0.0;
  if (gainMode === '1x') return 0.14;
  if (gainMode === '3x') return 0.045;
  // Auto: robust p95-driven scale with a gentle floor so tiny drift stays subtly lighter than giant spikes
  return Math.max(0.014, pair.summary.p95AbsDelta * 0.95);
}

function getTileTopPos(layout: LayoutResult, idx: number, extraY = 0.55): [number, number, number] {
  const i3 = idx * 3;
  return [
    layout.positions[i3] ?? 0,
    (layout.positions[i3 + 1] ?? 0) + extraY,
    layout.positions[i3 + 2] ?? 0,
  ];
}

/**
 * Builds vertex-colored 3D displacement vector stems for the top active elements,
 * illustrating signed delta trajectories (amber +Δ, cyan -Δ, magenta sign-reversal) in 3D space.
 */
function buildDeltaVectorGeometry(
  layout: LayoutResult,
  pair: TemporalCheckpointPair,
  deltaScale: number,
  isScatter: boolean,
  maxVectors = 380
): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  if (pair.summary.isIdentical || deltaScale <= 1e-7) {
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(0), 3));
    return g;
  }

  const count = pair.absDelta.length;
  const active: number[] = [];
  const floor = Math.max(1e-5, pair.summary.globalMaxAbsDelta * 0.08);
  for (let i = 0; i < count; i++) {
    if (pair.absDelta[i] >= floor) active.push(i);
  }
  active.sort((a, b) => pair.absDelta[b] - pair.absDelta[a]);
  const chosen = active.slice(0, maxVectors);

  const posArr = new Float32Array(chosen.length * 6);
  const colArr = new Float32Array(chosen.length * 6);
  const q = new THREE.Quaternion();
  const basePos = new THREE.Vector3();
  const normalDir = new THREE.Vector3();
  const tipPos = new THREE.Vector3();

  let pPtr = 0;
  let cPtr = 0;
  for (let m = 0; m < chosen.length; m++) {
    const idx = chosen[m];
    const i3 = idx * 3;
    const i4 = idx * 4;
    const d = pair.delta[idx];
    const ad = pair.absDelta[idx];
    const flip = pair.signFlip[idx] === 1;

    basePos.set(layout.positions[i3], layout.positions[i3 + 1], layout.positions[i3 + 2]);
    if (isScatter) {
      // Drop a vertical plumb line from the crystal down to the Y=0 null-change plane
      tipPos.set(basePos.x, 0, basePos.z);
    } else {
      q.set(
        layout.quaternions[i4],
        layout.quaternions[i4 + 1],
        layout.quaternions[i4 + 2],
        layout.quaternions[i4 + 3]
      );
      normalDir.set(0, 1, 0).applyQuaternion(q).normalize();
      const normD = Math.min(1.4, Math.log1p((ad / deltaScale) * 2.8) / Math.log(3.8));
      const stemLen = (0.35 + normD * 2.55) * (layout.scales[i3 + 1] ?? 1.4);
      const signDir = d >= 0 ? 1 : -1;
      tipPos.copy(basePos).addScaledVector(normalDir, signDir * stemLen);
    }

    posArr[pPtr++] = basePos.x;
    posArr[pPtr++] = basePos.y;
    posArr[pPtr++] = basePos.z;
    posArr[pPtr++] = tipPos.x;
    posArr[pPtr++] = tipPos.y;
    posArr[pPtr++] = tipPos.z;

    let r = 0.98,
      gr = 0.68,
      b = 0.22;
    if (flip) {
      r = 1.0;
      gr = 0.24;
      b = 0.82;
    } else if (d < 0) {
      r = 0.14;
      gr = 0.88;
      b = 1.0;
    }

    // Dimmer at base, bright at tip
    colArr[cPtr++] = r * 0.35;
    colArr[cPtr++] = gr * 0.35;
    colArr[cPtr++] = b * 0.35;
    colArr[cPtr++] = r;
    colArr[cPtr++] = gr;
    colArr[cPtr++] = b;
  }

  g.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  g.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
  return g;
}

export const AtlasMesh: React.FC<AtlasMeshProps> = ({
  pair,
  layoutSourceKey,
  layout,
  shadeMode,
  deformMode,
  gainMode,
  alpha,
  alphaRef,
  direction,
  contours,
  selectedTileIndex,
  hoveredTileIndex,
  focusedLayer,
  expandedLayer,
  showLandmarkPins,
  showDeltaVectors,
  showGlimmer,
  focusTarget,
  onSelectTile,
  onHoverTile,
  onLayoutComputed,
  onMorphProgress,
}) => {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const provider = pair.providerA;
  const tiles = useMemo(() => provider.getAllTiles(), [provider]);
  const count = tiles.length;
  const numLayers = provider.metadata.numLayers;

  const deltaScale = useMemo(() => computeDeltaScale(pair, gainMode), [pair, gainMode]);
  const valScale = useMemo(
    () => Math.max(0.12, Math.min(0.45, pair.summary.globalMaxAbsVal * 0.35)),
    [pair]
  );

  // Cache geometric layouts (non-scatter layouts depend only on architecture, not experiment values)
  const layoutCacheRef = useRef<Map<string, LayoutResult>>(new Map());
  const getOrComputeLayout = (
    mode: LayoutMode,
    expLayer: number | null,
    activePair: TemporalCheckpointPair
  ): LayoutResult => {
    const key =
      mode === 'scatter'
        ? `scatter:${layoutSourceKey}:${activePair.summary.experimentId}:${activePair.summary.stepA}:${activePair.summary.stepB}`
        : mode === 'spine'
          ? `${mode}:${expLayer ?? 'none'}`
          : mode;
    const cached = layoutCacheRef.current.get(key);
    if (cached) return cached;
    const built = computeLayout(mode, activePair.providerA, expLayer, activePair);
    if (layoutCacheRef.current.size > 16) layoutCacheRef.current.clear();
    layoutCacheRef.current.set(key, built);
    return built;
  };

  const initialLayout = useMemo(() => getOrComputeLayout(layout, expandedLayer, pair), []);
  const [activeLayout, setActiveLayout] = useState<LayoutResult>(initialLayout);

  // Persistent GPU morph state
  const morphStateRef = useRef<{ value: number }>({ value: 1.0 });
  const tweenRef = useRef<gsap.core.Tween | null>(null);
  const currentFromRef = useRef<{ pos: Float32Array; rot: Float32Array; scl: Float32Array }>({
    pos: new Float32Array(initialLayout.positions),
    rot: new Float32Array(initialLayout.quaternions),
    scl: new Float32Array(initialLayout.scales),
  });
  const currentToRef = useRef<{ pos: Float32Array; rot: Float32Array; scl: Float32Array }>({
    pos: new Float32Array(initialLayout.positions),
    rot: new Float32Array(initialLayout.quaternions),
    scl: new Float32Array(initialLayout.scales),
  });

  // Pack temporal + dynamics + metadata attributes into GPU buffers
  const fillTemporalAttributes = (
    targetPair: TemporalCheckpointPair,
    tempAttr: THREE.InstancedBufferAttribute,
    dynAttr: THREE.InstancedBufferAttribute,
    metaAttr: THREE.InstancedBufferAttribute
  ) => {
    const tempArr = tempAttr.array as Float32Array;
    const dynArr = dynAttr.array as Float32Array;
    const metaArr = metaAttr.array as Float32Array;
    const pTiles = targetPair.providerA.getAllTiles();

    for (let i = 0; i < pTiles.length; i++) {
      const i4 = i * 4;
      const t = pTiles[i];
      tempArr[i4] = targetPair.valA[i];
      tempArr[i4 + 1] = targetPair.valB[i];
      tempArr[i4 + 2] = targetPair.delta[i];
      tempArr[i4 + 3] = targetPair.absDelta[i];

      dynArr[i4] = targetPair.signFlip[i];
      dynArr[i4 + 1] = targetPair.crossingT[i];
      dynArr[i4 + 2] = targetPair.coherence[i];
      dynArr[i4 + 3] = targetPair.tensorRelDelta[i];

      metaArr[i4] = t.layerIndex;
      metaArr[i4 + 1] = GROUP_ID_MAP[t.group];
      metaArr[i4 + 2] = t.globalIndex;
      metaArr[i4 + 3] = targetPair.localConcentration[i];
    }
    tempAttr.needsUpdate = true;
    dynAttr.needsUpdate = true;
    metaAttr.needsUpdate = true;
  };

  // Base instanced geometry created once for this element count (19,712)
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

    const aTemporal = new THREE.InstancedBufferAttribute(new Float32Array(count * 4), 4);
    const aDynamics = new THREE.InstancedBufferAttribute(new Float32Array(count * 4), 4);
    const aMeta = new THREE.InstancedBufferAttribute(new Float32Array(count * 4), 4);

    fillTemporalAttributes(pair, aTemporal, aDynamics, aMeta);

    base.setAttribute('aFromPos', aFromPos);
    base.setAttribute('aFromRot', aFromRot);
    base.setAttribute('aFromScale', aFromScale);
    base.setAttribute('aToPos', aToPos);
    base.setAttribute('aToRot', aToRot);
    base.setAttribute('aToScale', aToScale);
    base.setAttribute('aTemporal', aTemporal);
    base.setAttribute('aDynamics', aDynamics);
    base.setAttribute('aMeta', aMeta);

    return base;
  }, [count]);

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
        uAlpha: { value: alphaRef.current },
        uDirection: { value: direction },
        uDeltaScale: { value: deltaScale },
        uValScale: { value: valScale },
        uIsIdentical: { value: pair.summary.isIdentical ? 1.0 : 0.0 },
        uNumLayers: { value: numLayers },
        uDeformMode: { value: DEFORM_MODE_INDEX[deformMode] },
        uShadeMode: { value: SHADE_MODE_INDEX[shadeMode] },
        uContours: { value: contours },
        uSelectedId: { value: selectedTileIndex },
        uHoveredId: { value: hoveredTileIndex ?? -1 },
        uFocusedLayer: { value: focusedLayer ?? -99 },
        uCurtainShimmer: { value: layout === 'curtain' ? 1.0 : 0.0 },
        uIsScatter: { value: layout === 'scatter' ? 1.0 : 0.0 },
      },
    });
  }, []);

  // Update GPU temporal buffers immediately whenever the checkpoint pair changes
  useEffect(() => {
    const aTemporal = geometry.getAttribute('aTemporal') as THREE.InstancedBufferAttribute;
    const aDynamics = geometry.getAttribute('aDynamics') as THREE.InstancedBufferAttribute;
    const aMeta = geometry.getAttribute('aMeta') as THREE.InstancedBufferAttribute;
    fillTemporalAttributes(pair, aTemporal, aDynamics, aMeta);
    material.uniforms.uIsIdentical.value = pair.summary.isIdentical ? 1.0 : 0.0;
    material.uniforms.uNumLayers.value = pair.providerA.metadata.numLayers;
  }, [pair, geometry, material]);

  // Sync instanceMatrix so Three.js raycasting matches exact world element poses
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
      // Use clickable vertical hit thickness so flat/datum tiles remain easy to click
      const hitY = layout === 'scatter' ? res.scales[i3 + 1] : Math.max(0.55, res.scales[i3 + 1] * 0.65);
      scl.set(res.scales[i3], hitY, res.scales[i3 + 2]);
      mat.compose(pos, quat, scl);
      mesh.setMatrixAt(i, mat);
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
  };

  useEffect(() => {
    syncInstanceMatrices(initialLayout);
    onLayoutComputed(initialLayout);
  }, []);

  // Morph smoothly whenever layout, expandedLayer, or (in scatter mode) the experiment pair changes
  const isFirstRenderRef = useRef(true);
  const scatterKey =
    layout === 'scatter'
      ? `${layoutSourceKey}:${pair.summary.experimentId}:${pair.summary.stepA}:${pair.summary.stepB}`
      : 'fixed';

  useEffect(() => {
    if (isFirstRenderRef.current) {
      isFirstRenderRef.current = false;
      return;
    }

    const nextLayout = getOrComputeLayout(layout, expandedLayer, pair);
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

    syncInstanceMatrices(nextLayout);
    setActiveLayout(nextLayout);
    onLayoutComputed(nextLayout);

    if (tweenRef.current) tweenRef.current.kill();
    morphStateRef.current.value = 0.0;
    material.uniforms.uMorph.value = 0.0;
    onMorphProgress(0.0);

    tweenRef.current = gsap.to(morphStateRef.current, {
      value: 1.0,
      duration: 1.05,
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
  }, [layout, expandedLayer, scatterKey]);

  // Keep lightweight shader uniforms in sync
  useEffect(() => {
    material.uniforms.uShadeMode.value = SHADE_MODE_INDEX[shadeMode];
    material.depthWrite = shadeMode !== 'sign-crossing' && shadeMode !== 'coherence-field';
  }, [shadeMode, material]);

  useEffect(() => {
    material.uniforms.uDeformMode.value = DEFORM_MODE_INDEX[deformMode];
  }, [deformMode, material]);

  useEffect(() => {
    material.uniforms.uDeltaScale.value = deltaScale;
    material.uniforms.uValScale.value = valScale;
  }, [deltaScale, valScale, material]);

  useEffect(() => {
    material.uniforms.uDirection.value = direction;
  }, [direction, material]);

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
    material.uniforms.uIsScatter.value = layout === 'scatter' ? 1.0 : 0.0;
  }, [layout, material]);

  // 60fps uniform loop: reads live alphaRef directly so scrubbing never stalls on React re-renders
  useFrame((_, delta) => {
    material.uniforms.uTime.value += Math.min(delta, 0.05);
    material.uniforms.uAlpha.value = alphaRef.current;
  });

  // Architectural frame & guide filaments
  const filamentGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(activeLayout.filamentPositions, 3));
    return g;
  }, [activeLayout]);

  // Vertex-colored A->B delta displacement stems
  const deltaVectorGeo = useMemo(
    () => buildDeltaVectorGeometry(activeLayout, pair, deltaScale, layout === 'scatter', 380),
    [activeLayout, pair, deltaScale, layout]
  );

  // Top landmark elements (highest-Δ tensors, skipping identical states)
  const landmarkElements = useMemo(() => {
    if (pair.summary.isIdentical) return [];
    const topTensors = pair.getTopChangedTensors(8);
    const picks: TileSummary[] = [];
    for (const ts of topTensors) {
      if (ts.maxAbsDelta < 1e-5) continue;
      if (ts.dominantElementIndex === selectedTileIndex) continue;
      const tile = tiles[ts.dominantElementIndex];
      if (tile) picks.push(tile);
      if (picks.length >= 2) break;
    }
    return picks;
  }, [pair, selectedTileIndex, tiles]);

  const selectedView = pair.getElementView(selectedTileIndex, alpha);
  const hoveredView =
    hoveredTileIndex !== null && hoveredTileIndex !== selectedTileIndex
      ? pair.getElementView(hoveredTileIndex, alpha)
      : null;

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

  return (
    <group>
      {/* Main 1:1 Per-Parameter Instanced Temporal Atlas (19,712 exact fp32 elements) */}
      <instancedMesh
        ref={meshRef}
        args={[geometry, material, count]}
        frustumCulled={false}
        onPointerMove={handlePointerMove}
        onPointerOut={handlePointerOut}
        onClick={handleClick}
      />

      {showGlimmer && (
        <TensorCompanion
          pair={pair}
          layout={activeLayout}
          morphProgress={morphStateRef}
          focusTarget={focusTarget}
          selected={selectedView}
          hovered={hoveredView}
        />
      )}

      {/* Architectural Blueprint Frames / Conduits / Phase-Space Axes */}
      <lineSegments geometry={filamentGeo} frustumCulled={false}>
        <lineBasicMaterial
          color={layout === 'scatter' ? '#365878' : '#26384d'}
          transparent
          opacity={layout === 'scatter' ? 0.52 : 0.45}
        />
      </lineSegments>

      {/* Optional 3D A -> B Delta Displacement Vector Stems */}
      {showDeltaVectors && !pair.summary.isIdentical && (
        <lineSegments geometry={deltaVectorGeo} frustumCulled={false}>
          <lineBasicMaterial vertexColors transparent opacity={0.78} />
        </lineSegments>
      )}

      {/* Persistent 3D Callout Pin for Selected Parameter Element */}
      {selectedView && (
        <Html
          position={getTileTopPos(activeLayout, selectedView.globalIndex, 1.35)}
          center={false}
          zIndexRange={[40, 0]}
          style={{ pointerEvents: 'none' }}
        >
          <div className="callout-pin callout-pin--selected">
            <div className="callout-leader" />
            <div className="callout-box">
              <div className="callout-head">
                <span className="callout-dot" />
                <span className="callout-coord">
                  {selectedView.shortName}[{selectedView.row},{selectedView.col}]
                </span>
                {selectedView.signFlip && <span className="callout-flip-badge">FLIP</span>}
              </div>
              <div className="callout-metrics">
                <span className={selectedView.delta >= 0 ? 'metric-pos' : 'metric-neg'}>
                  Δ {formatSigned(selectedView.delta)}
                </span>
                <span className="metric-sep">·</span>
                <span className="metric-val">w(α) {formatSigned(selectedView.interpolated)}</span>
                <span className="metric-sep">·</span>
                <span className="metric-rms">coh {selectedView.coherence.toFixed(2)}</span>
              </div>
            </div>
          </div>
        </Html>
      )}

      {/* Live Hover Callout Pin */}
      {hoveredView && (
        <Html
          position={getTileTopPos(activeLayout, hoveredView.globalIndex, 1.25)}
          center={false}
          zIndexRange={[50, 0]}
          style={{ pointerEvents: 'none' }}
        >
          <div className="callout-pin callout-pin--hover">
            <div className="callout-leader callout-leader--hover" />
            <div className="callout-box callout-box--hover">
              <span className="callout-coord">
                {hoveredView.shortName}[{hoveredView.row},{hoveredView.col}]
              </span>
              <span className="metric-sep">·</span>
              <span className={hoveredView.delta >= 0 ? 'metric-pos' : 'metric-neg'}>
                Δ {formatSigned(hoveredView.delta)}
              </span>
              <span className="metric-sep">·</span>
              <span className="metric-val">
                {formatSigned(hoveredView.valA)}→{formatSigned(hoveredView.valB)}
              </span>
              {hoveredView.signFlip && <span className="callout-flip-badge">⇄</span>}
            </div>
          </div>
        </Html>
      )}

      {/* Top Peak-Change Landmark Pins */}
      {showLandmarkPins &&
        landmarkElements.map((tile) => {
          const ev = pair.getElementView(tile.globalIndex, alpha);
          return (
            <Html
              key={tile.globalIndex}
              position={getTileTopPos(activeLayout, tile.globalIndex, 1.2)}
              center={false}
              zIndexRange={[20, 0]}
              style={{ pointerEvents: 'none' }}
            >
              <div className="callout-pin callout-pin--landmark">
                <div className="callout-leader callout-leader--landmark" />
                <div className="callout-box callout-box--landmark">
                  <span className="callout-coord">
                    {ev.shortName}[{ev.row},{ev.col}]
                  </span>
                  <span className="metric-sep">·</span>
                  <span className={ev.delta >= 0 ? 'metric-pos' : 'metric-neg'}>
                    Δ {formatSigned(ev.delta)}
                  </span>
                  {ev.signFlip && <span className="callout-flip-badge">⇄</span>}
                </div>
              </div>
            </Html>
          );
        })}

      {/* Metadata-Driven Stage & Tensor Landmarks */}
      {showLandmarkPins &&
        activeLayout.anchors.map((anchor) => (
          <Html
            key={anchor.id}
            position={anchor.position}
            center
            zIndexRange={[10, 0]}
            style={{ pointerEvents: 'none' }}
          >
            <div
              className={
                layout === 'scatter'
                  ? `axis-tag ${anchor.id === 'sc-y' ? 'axis-tag--hot' : anchor.id === 'sc-zero' ? 'axis-tag--warn' : ''}`
                  : anchor.kind === 'stage'
                    ? 'region-tag region-tag--stage'
                    : 'region-tag'
              }
            >
              <span>{anchor.label}</span>
              {anchor.sublabel && <span className="region-sub"> · {anchor.sublabel}</span>}
            </div>
          </Html>
        ))}
    </group>
  );
};
