import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { Html, OrbitControls } from '@react-three/drei';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import gsap from 'gsap';
import type { CameraFlightRequest, CameraTelemetry } from '../../scene';
import type {
  MlpComputationSnapshot,
  MlpSynapseEdge,
  SignalBasis,
  UniverseBodyData,
} from './mlpComputation';
import {
  ALTITUDE_STOPS,
  computeNodeLayoutPositions,
  distanceToApproach,
  evaluateTransitionState,
  PLANETARY_THEMES,
  type FilamentStyle,
  type PlanetaryVisualConfig,
  type TransitionBlendState,
} from './visualConfig';
import {
  ATMOSPHERE_HALO_FRAGMENT,
  ATMOSPHERE_HALO_VERTEX,
  CORE_SINGULARITY_FRAGMENT,
  CORE_SINGULARITY_VERTEX,
  COSMIC_BACKDROP_FRAGMENT,
  COSMIC_BACKDROP_VERTEX,
  NODE_CORE_FRAGMENT,
  NODE_CORE_VERTEX,
  PLANET_CRUST_FRAGMENT,
  PLANET_CRUST_VERTEX,
  SYNAPTIC_FILAMENT_FRAGMENT,
  SYNAPTIC_FILAMENT_VERTEX,
  WEIGHT_SHARD_FRAGMENT,
  WEIGHT_SHARD_VERTEX,
} from './planetaryShaders';
import {
  PlanetaryCaptureBridgeNode,
  type PlanetaryCaptureBridge,
} from './PlanetaryCaptureBridge';

export interface PlanetaryTelemetry extends CameraTelemetry {
  approach: number;
  regimeIndex: 0 | 1 | 2 | 3;
  regimeLabel: string;
}

export interface FocusedEntity {
  kind: 'input' | 'hidden' | 'output' | 'edge';
  index: number;
}

export interface MlpPlanetSceneProps {
  snapshot: MlpComputationSnapshot;
  config: PlanetaryVisualConfig;
  showLandmarkPins: boolean;
  showGlimmer?: boolean;
  hideTooltips?: boolean;
  animationRate?: number;
  cancelFlightToken?: number;
  cameraFlight: CameraFlightRequest | null;
  selectedTileIndex: number;
  onSelectElement: (globalIndex: number, statusText?: string) => void;
  onSwitchBlock: (blockIndex: number) => void;
  onTelemetry: (telemetry: PlanetaryTelemetry) => void;
  onCaptureBridgeReady?: (bridge: PlanetaryCaptureBridge) => void;
}

const FILAMENT_SEGMENTS = 8;

function getEdgeRelevance(edge: MlpSynapseEdge, basis: SignalBasis): number {
  if (basis === 'weight-coupling') return edge.weightRelevance;
  if (basis === 'temporal-delta') return edge.deltaRelevance;
  return edge.activationRelevance;
}

function getEdgeSigned(edge: MlpSynapseEdge, basis: SignalBasis): number {
  if (basis === 'temporal-delta') return edge.delta >= 0 ? 1 : -1;
  if (basis === 'weight-coupling') return edge.weight >= 0 ? 1 : -1;
  return edge.contribution >= 0 ? 1 : -1;
}

function filamentModeIndex(style: FilamentStyle): number {
  if (style === 'crystalline-chord') return 1;
  if (style === 'orbital-stream') return 2;
  return 0;
}

function signalModeIndex(basis: SignalBasis): number {
  if (basis === 'weight-coupling') return 1;
  if (basis === 'temporal-delta') return 2;
  return 0;
}

function fmtSigned(v: number, digits = 3): string {
  const s = v >= 0 ? '+' : '-';
  return `${s}${Math.abs(v).toFixed(digits)}`;
}

/** Deterministic cosmic coordinates for the surrounding Transformer tensor universe */
function getUniversePosition(body: UniverseBodyData, targetBlock: number): [number, number, number] {
  if (body.isTargetMlp) return [0, 0, 0];
  if (body.kind === 'embedding') return [-34, 9.5, -24];
  if (body.kind === 'output') return [36, -8.5, -18];
  if (body.kind === 'attention') {
    if (body.layerIndex === targetBlock) {
      return [-21, 5.2, -13];
    }
    return [19, -3.5, -28];
  }
  // Sibling MLP planet
  return [29, -4.5, -14];
}

// ============================================================================
// 1. COSMIC BACKDROP & STARFIELD
// ============================================================================
const CosmicBackdrop: React.FC<{
  config: PlanetaryVisualConfig;
  blendRef: React.MutableRefObject<TransitionBlendState>;
  animationRate: number;
}> = ({ config, blendRef, animationRate }) => {
  const theme = PLANETARY_THEMES[config.shaderTheme];

  const skyMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: COSMIC_BACKDROP_VERTEX,
        fragmentShader: COSMIC_BACKDROP_FRAGMENT,
        side: THREE.BackSide,
        depthWrite: false,
        uniforms: {
          uTime: { value: 0 },
          uHorizonColor: { value: new THREE.Color(...theme.bgHorizon) },
          uAccentColor: { value: new THREE.Color(...theme.atmosphereInner) },
          uApproach: { value: 0 },
        },
      }),
    []
  );

  useEffect(() => {
    skyMaterial.uniforms.uHorizonColor.value.setRGB(...theme.bgHorizon);
    skyMaterial.uniforms.uAccentColor.value.setRGB(...theme.atmosphereInner);
  }, [theme, skyMaterial]);

  const starGeo = useMemo(() => {
    const count = 1800;
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    let seed = 0x51a7f319;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < count; i++) {
      const r = 68 + rand() * 105;
      const theta = rand() * Math.PI * 2;
      const u = rand() * 2 - 1;
      const s = Math.sqrt(Math.max(0, 1 - u * u));
      pos[i * 3] = Math.cos(theta) * s * r;
      pos[i * 3 + 1] = u * r;
      pos[i * 3 + 2] = Math.sin(theta) * s * r;

      const tint = rand();
      const bright = 0.35 + rand() * 0.65;
      col[i * 3] = bright * (tint > 0.72 ? 1.0 : 0.76);
      col[i * 3 + 1] = bright * (tint > 0.72 ? 0.88 : 0.90);
      col[i * 3 + 2] = bright * (tint < 0.35 ? 1.0 : 0.96);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    return g;
  }, []);

  const starsRef = useRef<THREE.Points>(null);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    skyMaterial.uniforms.uTime.value += dt * animationRate;
    skyMaterial.uniforms.uApproach.value = blendRef.current.approach;
    if (starsRef.current) {
      starsRef.current.rotation.y += dt * 0.006 * config.motionScale * animationRate;
    }
  });

  return (
    <group>
      <mesh material={skyMaterial} renderOrder={-10}>
        <sphereGeometry args={[185, 32, 24]} />
      </mesh>
      <points ref={starsRef} geometry={starGeo}>
        <pointsMaterial
          size={0.52}
          vertexColors
          transparent
          opacity={0.72}
          sizeAttenuation
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </points>
    </group>
  );
};

// ============================================================================
// 2. SURROUNDING TENSOR UNIVERSE BODIES & RESIDUAL STREAM CONDUITS
// ============================================================================
const TensorUniverseSystem: React.FC<{
  snapshot: MlpComputationSnapshot;
  config: PlanetaryVisualConfig;
  showLandmarkPins: boolean;
  animationRate: number;
  blendRef: React.MutableRefObject<TransitionBlendState>;
  onSwitchBlock: (blockIndex: number) => void;
  onSelectElement: (globalIndex: number, statusText?: string) => void;
}> = ({ snapshot, config, showLandmarkPins, animationRate, blendRef, onSwitchBlock, onSelectElement }) => {
  const theme = PLANETARY_THEMES[config.shaderTheme];
  const groupRef = useRef<THREE.Group>(null);
  const conduitMatRef = useRef<THREE.LineBasicMaterial>(null);
  const packetRef = useRef<THREE.InstancedMesh>(null);
  const [showUniverseTags, setShowUniverseTags] = useState(true);

  const orderedBodies = useMemo(
    () =>
      snapshot.universeBodies.map((body) => ({
        body,
        position: getUniversePosition(body, snapshot.blockIndex),
      })),
    [snapshot.universeBodies, snapshot.blockIndex]
  );

  // Smooth residual-stream trajectory through Embed -> B0.Attn -> B0.MLP -> B1.Attn -> B1.MLP -> Output
  const { conduitGeo, conduitCurve } = useMemo(() => {
    const pts = orderedBodies.map((b) => new THREE.Vector3(...b.position));
    const curve = new THREE.CatmullRomCurve3(pts, false, 'catmullrom', 0.45);
    const sampled = curve.getPoints(160);
    const arr = new Float32Array((sampled.length - 1) * 6);
    for (let i = 0; i < sampled.length - 1; i++) {
      const a = sampled[i];
      const b = sampled[i + 1];
      arr[i * 6] = a.x;
      arr[i * 6 + 1] = a.y;
      arr[i * 6 + 2] = a.z;
      arr[i * 6 + 3] = b.x;
      arr[i * 6 + 4] = b.y;
      arr[i * 6 + 5] = b.z;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    return { conduitGeo: g, conduitCurve: curve };
  }, [orderedBodies]);

  const packetCount = 28;
  const packetDummy = useMemo(() => new THREE.Object3D(), []);
  const packetPos = useMemo(() => new THREE.Vector3(), []);
  const clockRef = useRef(0);
  const tagCheckRef = useRef(0);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    clockRef.current += dt * Math.max(0, config.motionScale) * animationRate;
    const uOp = blendRef.current.universeOpacity;

    if (conduitMatRef.current) {
      conduitMatRef.current.opacity = uOp * 0.36;
    }

    if (packetRef.current) {
      for (let i = 0; i < packetCount; i++) {
        const t = (clockRef.current * 0.055 + i / packetCount) % 1;
        conduitCurve.getPointAt(t, packetPos);
        packetDummy.position.copy(packetPos);
        const s = (0.16 + Math.sin(t * Math.PI) * 0.14) * (0.25 + uOp * 0.75);
        packetDummy.scale.setScalar(s);
        packetDummy.updateMatrix();
        packetRef.current.setMatrixAt(i, packetDummy.matrix);
      }
      packetRef.current.instanceMatrix.needsUpdate = true;
    }

    tagCheckRef.current += dt;
    if (tagCheckRef.current > 0.15) {
      tagCheckRef.current = 0;
      const shouldShow = blendRef.current.approach < 0.56;
      setShowUniverseTags((prev) => (prev === shouldShow ? prev : shouldShow));
    }
  });

  const posHex = useMemo(() => new THREE.Color(...theme.posColor).getStyle(), [theme]);
  const negHex = useMemo(() => new THREE.Color(...theme.negColor).getStyle(), [theme]);
  const atmoHex = useMemo(() => new THREE.Color(...theme.atmosphereInner).getStyle(), [theme]);

  return (
    <group ref={groupRef}>
      {/* Residual stream inter-planetary orbital conduit */}
      <lineSegments geometry={conduitGeo}>
        <lineBasicMaterial
          ref={conduitMatRef}
          color={atmoHex}
          transparent
          opacity={0.32}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
        />
      </lineSegments>

      {/* Traveling residual-stream photon packets */}
      <instancedMesh ref={packetRef} args={[undefined, undefined, packetCount]}>
        <sphereGeometry args={[1, 8, 8]} />
        <meshBasicMaterial
          color={posHex}
          transparent
          opacity={0.75}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
        />
      </instancedMesh>

      {/* Surrounding celestial tensor subsystems */}
      {orderedBodies
        .filter((entry) => !entry.body.isTargetMlp)
        .map(({ body, position }) => {
          const radius = body.isSiblingMlp ? 2.55 : body.kind === 'attention' ? 2.15 : 1.75;
          const bodyColor = body.isSiblingMlp
            ? posHex
            : body.kind === 'attention'
              ? negHex
              : atmoHex;

          return (
            <group key={body.id} position={position}>
              <mesh
                onClick={(e) => {
                  e.stopPropagation();
                  if (body.isSiblingMlp) {
                    onSwitchBlock(body.layerIndex);
                  } else {
                    onSelectElement(
                      body.dominantElementIndex,
                      `${body.label} · ${body.paramCount.toLocaleString()} params · rms|Δ|=${body.rmsDelta.toFixed(4)}`
                    );
                  }
                }}
                onPointerOver={() => {
                  document.body.style.cursor = 'pointer';
                }}
                onPointerOut={() => {
                  document.body.style.cursor = 'default';
                }}
              >
                <icosahedronGeometry args={[radius, body.isSiblingMlp ? 3 : 2]} />
                <meshStandardMaterial
                  color={bodyColor}
                  emissive={bodyColor}
                  emissiveIntensity={0.42 + body.normalizedEnergy * 0.55}
                  roughness={0.35}
                  metalness={0.45}
                  wireframe={body.kind === 'embedding' || body.kind === 'output'}
                />
              </mesh>

              {/* Soft planetary halo */}
              <mesh scale={1.38}>
                <sphereGeometry args={[radius, 20, 16]} />
                <meshBasicMaterial
                  color={bodyColor}
                  transparent
                  opacity={0.14 + body.normalizedEnergy * 0.14}
                  side={THREE.BackSide}
                  blending={THREE.AdditiveBlending}
                  depthWrite={false}
                />
              </mesh>

              {/* Attention twin-head orbital rings or sibling MLP ring */}
              {(body.kind === 'attention' || body.isSiblingMlp) && (
                <>
                  <mesh rotation={[Math.PI * 0.42, 0.25, 0]}>
                    <torusGeometry args={[radius * 1.65, 0.045, 8, 56]} />
                    <meshBasicMaterial
                      color={bodyColor}
                      transparent
                      opacity={0.42}
                      blending={THREE.AdditiveBlending}
                      depthWrite={false}
                    />
                  </mesh>
                  {body.kind === 'attention' && (
                    <mesh rotation={[Math.PI * 0.58, -0.35, 0.2]}>
                      <torusGeometry args={[radius * 2.05, 0.032, 8, 56]} />
                      <meshBasicMaterial
                        color={posHex}
                        transparent
                        opacity={0.28}
                        blending={THREE.AdditiveBlending}
                        depthWrite={false}
                      />
                    </mesh>
                  )}
                </>
              )}

              {showLandmarkPins && showUniverseTags && (
                <Html position={[0, radius + 1.35, 0]} center zIndexRange={[10, 0]} style={{ pointerEvents: 'none' }}>
                  <div className={`planet-universe-tag ${body.isSiblingMlp ? 'planet-universe-tag--mlp' : ''}`}>
                    <span className="put-name">{body.label}</span>
                    <span className="put-sub">
                      {body.isSiblingMlp ? 'click → fly to MLP' : body.sublabel}
                    </span>
                  </div>
                </Html>
              )}
            </group>
          );
        })}
    </group>
  );
};

// ============================================================================
// 3. DIMENSIONAL ASTROLABE TELEMETRY RINGS (32 · 64 · 32)
// ============================================================================
const DimensionalRings: React.FC<{
  config: PlanetaryVisualConfig;
  blendRef: React.MutableRefObject<TransitionBlendState>;
}> = ({ config, blendRef }) => {
  const theme = PLANETARY_THEMES[config.shaderTheme];
  const outerRingRef = useRef<THREE.Group>(null);
  const midRingRef = useRef<THREE.Group>(null);
  const innerRingRef = useRef<THREE.Group>(null);
  const matRefs = useRef<THREE.LineBasicMaterial[]>([]);

  const buildTickRing = (radius: number, ticks: number) => {
    const segs = 128;
    const verts: number[] = [];
    for (let s = 0; s < segs; s++) {
      const a0 = (s / segs) * Math.PI * 2;
      const a1 = ((s + 1) / segs) * Math.PI * 2;
      verts.push(Math.cos(a0) * radius, 0, Math.sin(a0) * radius, Math.cos(a1) * radius, 0, Math.sin(a1) * radius);
    }
    for (let t = 0; t < ticks; t++) {
      const a = (t / ticks) * Math.PI * 2;
      const len = t % 8 === 0 ? 0.34 : 0.16;
      verts.push(
        Math.cos(a) * radius,
        0,
        Math.sin(a) * radius,
        Math.cos(a) * (radius + len),
        0,
        Math.sin(a) * (radius + len)
      );
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(verts), 3));
    return g;
  };

  const ringInGeo = useMemo(() => buildTickRing(6.85, 32), []);
  const ringMidGeo = useMemo(() => buildTickRing(7.75, 64), []);
  const ringOutGeo = useMemo(() => buildTickRing(2.35, 32), []);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const blend = blendRef.current;
    const ms = config.motionScale;
    const sc = 0.85 + blend.radialScale * 0.25;

    if (outerRingRef.current) {
      outerRingRef.current.rotation.y += dt * 0.09 * ms;
      outerRingRef.current.scale.setScalar(sc);
    }
    if (midRingRef.current) {
      midRingRef.current.rotation.y -= dt * 0.06 * ms;
      midRingRef.current.scale.setScalar(sc);
    }
    if (innerRingRef.current) {
      innerRingRef.current.rotation.y += dt * 0.14 * ms;
      innerRingRef.current.scale.setScalar(blend.radialScale);
    }
    for (let i = 0; i < matRefs.current.length; i++) {
      const mat = matRefs.current[i];
      if (mat) {
        mat.opacity = blend.ringOpacity * (i === 1 ? 0.44 : 0.30);
      }
    }
  });

  return (
    <group>
      <group ref={outerRingRef} rotation={[0.24, 0, 0.12]}>
        <lineSegments geometry={ringInGeo}>
          <lineBasicMaterial
            ref={(el) => {
              if (el) matRefs.current[0] = el;
            }}
            color={theme.ringColor}
            transparent
            opacity={0.3}
            blending={THREE.AdditiveBlending}
            depthWrite={false}
          />
        </lineSegments>
      </group>
      <group ref={midRingRef} rotation={[-0.14, 0, -0.08]}>
        <lineSegments geometry={ringMidGeo}>
          <lineBasicMaterial
            ref={(el) => {
              if (el) matRefs.current[1] = el;
            }}
            color={theme.ringColor}
            transparent
            opacity={0.42}
            blending={THREE.AdditiveBlending}
            depthWrite={false}
          />
        </lineSegments>
      </group>
      <group ref={innerRingRef} rotation={[0.42, 0.2, 0]}>
        <lineSegments geometry={ringOutGeo}>
          <lineBasicMaterial
            ref={(el) => {
              if (el) matRefs.current[2] = el;
            }}
            color={theme.ringColor}
            transparent
            opacity={0.28}
            blending={THREE.AdditiveBlending}
            depthWrite={false}
          />
        </lineSegments>
      </group>
    </group>
  );
};

/** Small optional faceted guide that gives planetary reference frames a stable scale cue. */
const PlanetGlimmer: React.FC<{ animationRate: number }> = ({ animationRate }) => {
  const rootRef = useRef<THREE.Group>(null);
  const ringRef = useRef<THREE.Mesh>(null);
  const moteARef = useRef<THREE.Mesh>(null);
  const moteBRef = useRef<THREE.Mesh>(null);
  const animationTimeRef = useRef(0);

  useFrame((_, delta) => {
    animationTimeRef.current += Math.min(delta, 0.05) * animationRate;
    const t = animationTimeRef.current;
    if (rootRef.current) {
      rootRef.current.position.set(2.1, 7.1 + Math.sin(t * 0.8) * 0.12, 0.5);
      rootRef.current.rotation.y = Math.sin(t * 0.55) * 0.16;
    }
    if (ringRef.current) ringRef.current.rotation.z = -0.34 + Math.sin(t * 0.42) * 0.08;
    if (moteARef.current) {
      moteARef.current.position.set(Math.cos(t * 0.9) * 0.68, Math.sin(t * 0.9) * 0.18, 0.12);
    }
    if (moteBRef.current) {
      moteBRef.current.position.set(Math.cos(t * 0.9 + Math.PI) * 0.68, Math.sin(t * 0.9 + Math.PI) * 0.18, -0.12);
    }
  });

  return (
    <group ref={rootRef}>
      <mesh>
        <icosahedronGeometry args={[0.34, 1]} />
        <meshBasicMaterial color="#54e9ff" wireframe transparent opacity={0.72} />
      </mesh>
      <mesh scale={0.53}>
        <icosahedronGeometry args={[0.34, 1]} />
        <meshBasicMaterial color="#a6f8ff" transparent opacity={0.8} />
      </mesh>
      <mesh ref={ringRef} rotation={[Math.PI / 2.5, 0.25, -0.34]}>
        <torusGeometry args={[0.49, 0.012, 6, 48]} />
        <meshBasicMaterial color="#f5b342" transparent opacity={0.88} />
      </mesh>
      <mesh ref={moteARef}>
        <sphereGeometry args={[0.065, 10, 8]} />
        <meshBasicMaterial color="#38e2ff" />
      </mesh>
      <mesh ref={moteBRef}>
        <sphereGeometry args={[0.045, 10, 8]} />
        <meshBasicMaterial color="#f5b342" />
      </mesh>
    </group>
  );
};

// ============================================================================
// 4. TARGET MLP PLANET CORE SYSTEM (CRUST + ATMO + 3 SHELLS + 4096 FILAMENTS + 4096 WEIGHTS)
// ============================================================================
const MlpPlanetCoreSystem: React.FC<{
  snapshot: MlpComputationSnapshot;
  config: PlanetaryVisualConfig;
  showLandmarkPins: boolean;
  showGlimmer: boolean;
  hideTooltips: boolean;
  animationRate: number;
  selectedTileIndex: number;
  blendRef: React.MutableRefObject<TransitionBlendState>;
  onSelectElement: (globalIndex: number, statusText?: string) => void;
}> = ({ snapshot, config, showLandmarkPins, showGlimmer, hideTooltips, animationRate, selectedTileIndex, blendRef, onSelectElement }) => {
  const theme = PLANETARY_THEMES[config.shaderTheme];

  const [hoveredEntity, setHoveredEntity] = useState<FocusedEntity | null>(null);
  const [selectedEntity, setSelectedEntity] = useState<FocusedEntity | null>(null);
  const [hudApproachTier, setHudApproachTier] = useState<0 | 1 | 2 | 3>(0);

  // Sync external selection from HexDumpPane / OutliersHealthPane into 3D focus
  useEffect(() => {
    const inNode = snapshot.inputNodes.find((n) => n.globalIndex === selectedTileIndex);
    if (inNode) {
      setSelectedEntity({ kind: 'input', index: inNode.index });
      return;
    }
    const hidNode = snapshot.hiddenNodes.find((n) => n.globalIndex === selectedTileIndex);
    if (hidNode) {
      setSelectedEntity({ kind: 'hidden', index: hidNode.index });
      return;
    }
    const outNode = snapshot.outputNodes.find((n) => n.globalIndex === selectedTileIndex);
    if (outNode) {
      setSelectedEntity({ kind: 'output', index: outNode.index });
      return;
    }
    const edge = snapshot.edges.find((e) => e.globalIndex === selectedTileIndex);
    if (edge) {
      setSelectedEntity({ kind: 'edge', index: edge.edgeIndex });
    }
  }, [selectedTileIndex, snapshot]);

  const activeFocus = hoveredEntity ?? selectedEntity;

  const planetGroupRef = useRef<THREE.Group>(null);
  const strataCageGroupRef = useRef<THREE.Group>(null);
  const strataCageMatsRef = useRef<THREE.MeshBasicMaterial[]>([]);
  const inputMeshRef = useRef<THREE.InstancedMesh>(null);
  const hiddenMeshRef = useRef<THREE.InstancedMesh>(null);
  const outputMeshRef = useRef<THREE.InstancedMesh>(null);
  const shardMeshRef = useRef<THREE.InstancedMesh>(null);

  // Normalized unit-scale node positions (radialScale = 1.0); radial expansion happens in GPU/useFrame
  const unitLayout = useMemo(
    () =>
      computeNodeLayoutPositions(
        snapshot,
        config.spatialTopology,
        config.neuronArrangement,
        1.0
      ),
    [snapshot, config.spatialTopology, config.neuronArrangement]
  );

  // Persistent DataTexture updated in-place (zero GPU texture churn during live temporal scrubbing)
  const surfaceTex = useMemo(() => {
    const buf = new Uint8Array(snapshot.surfaceTextureWidth * snapshot.surfaceTextureHeight * 4);
    const tex = new THREE.DataTexture(
      buf,
      snapshot.surfaceTextureWidth,
      snapshot.surfaceTextureHeight,
      THREE.RGBAFormat
    );
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    return tex;
  }, [snapshot.surfaceTextureWidth, snapshot.surfaceTextureHeight]);

  useEffect(() => {
    const dest = surfaceTex.image.data as Uint8Array;
    if (dest.length === snapshot.surfacePixels.length) {
      dest.set(snapshot.surfacePixels);
      surfaceTex.needsUpdate = true;
    }
  }, [surfaceTex, snapshot.surfacePixels]);

  useEffect(() => {
    return () => {
      surfaceTex.dispose();
    };
  }, [surfaceTex]);

  // --- Shader Material 1: Planetary Crust Photosphere ---
  const crustMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: PLANET_CRUST_VERTEX,
        fragmentShader: PLANET_CRUST_FRAGMENT,
        transparent: true,
        depthWrite: true,
        side: THREE.DoubleSide,
        uniforms: {
          uTime: { value: 0 },
          uMotionScale: { value: config.motionScale },
          uDissolve: { value: 0 },
          uOpacity: { value: 1 },
          uSignalMode: { value: signalModeIndex(config.signalBasis) },
          uSurfaceTex: { value: surfaceTex },
          uCrustDark: { value: new THREE.Color(...theme.crustDark) },
          uCrustMid: { value: new THREE.Color(...theme.crustMid) },
          uCrustHot: { value: new THREE.Color(...theme.crustHot) },
          uDissolveEdge: { value: new THREE.Color(...theme.crustDissolveEdge) },
          uPosColor: { value: new THREE.Color(...theme.posColor) },
          uNegColor: { value: new THREE.Color(...theme.negColor) },
          uFlipColor: { value: new THREE.Color(...theme.flipColor) },
        },
      }),
    []
  );

  // --- Shader Material 2: Volumetric Atmosphere Halo ---
  const atmoMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: ATMOSPHERE_HALO_VERTEX,
        fragmentShader: ATMOSPHERE_HALO_FRAGMENT,
        transparent: true,
        depthWrite: false,
        side: THREE.BackSide,
        blending: THREE.AdditiveBlending,
        uniforms: {
          uTime: { value: 0 },
          uMotionScale: { value: config.motionScale },
          uIntensity: { value: 1 },
          uActivity: { value: 0.65 },
          uInnerColor: { value: new THREE.Color(...theme.atmosphereInner) },
          uOuterColor: { value: new THREE.Color(...theme.atmosphereOuter) },
        },
      }),
    []
  );

  // --- Shader Material 3: Instanced Node Core Material (shared by Input 32, Hidden 64, Output 32) ---
  const nodeMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: NODE_CORE_VERTEX,
        fragmentShader: NODE_CORE_FRAGMENT,
        transparent: true,
        depthWrite: true,
        uniforms: {
          uTime: { value: 0 },
          uMotionScale: { value: config.motionScale },
          uReveal: { value: 0 },
          uPosColor: { value: new THREE.Color(...theme.posColor) },
          uNegColor: { value: new THREE.Color(...theme.negColor) },
          uFlipColor: { value: new THREE.Color(...theme.flipColor) },
          uDormantColor: { value: new THREE.Color(...theme.dormantColor) },
        },
      }),
    []
  );

  // --- Shader Material 4: GPU-Curved Synaptic Filaments ---
  const filamentMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: SYNAPTIC_FILAMENT_VERTEX,
        fragmentShader: SYNAPTIC_FILAMENT_FRAGMENT,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        uniforms: {
          uTime: { value: 0 },
          uMotionScale: { value: config.motionScale },
          uRadialScale: { value: 1.0 },
          uFilamentMode: { value: filamentModeIndex(config.filamentStyle) },
          uFilamentReveal: { value: 0 },
          uRelevanceCutoff: { value: 0.65 },
          uHasFocus: { value: 0 },
          uFocusStage: { value: -1 },
          uFocusIndex: { value: -1 },
          uPosColor: { value: new THREE.Color(...theme.posColor) },
          uNegColor: { value: new THREE.Color(...theme.negColor) },
          uFlipColor: { value: new THREE.Color(...theme.flipColor) },
        },
      }),
    []
  );

  // --- Shader Material 5: Central Residual Singularity Core ---
  const coreMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: CORE_SINGULARITY_VERTEX,
        fragmentShader: CORE_SINGULARITY_FRAGMENT,
        transparent: true,
        depthWrite: true,
        uniforms: {
          uTime: { value: 0 },
          uMotionScale: { value: config.motionScale },
          uIntensity: { value: 0.8 },
          uEnergy: { value: 0.6 },
          uColorA: { value: new THREE.Color(...theme.coreColorA) },
          uColorB: { value: new THREE.Color(...theme.coreColorB) },
        },
      }),
    []
  );

  // --- Shader Material 6: Scalar Weight Crystal Shards (4,096 individual MLP weights) ---
  const shardMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: WEIGHT_SHARD_VERTEX,
        fragmentShader: WEIGHT_SHARD_FRAGMENT,
        transparent: true,
        depthWrite: true,
        uniforms: {
          uReveal: { value: 0 },
          uRelevanceCutoff: { value: 0.4 },
          uRadialScale: { value: 1.0 },
          uTime: { value: 0 },
          uMotionScale: { value: config.motionScale },
          uPosColor: { value: new THREE.Color(...theme.posColor) },
          uNegColor: { value: new THREE.Color(...theme.negColor) },
          uFlipColor: { value: new THREE.Color(...theme.flipColor) },
        },
      }),
    []
  );

  // Sync palette & discrete config uniforms whenever theme/config/texture changes
  useEffect(() => {
    crustMaterial.uniforms.uSurfaceTex.value = surfaceTex;
    crustMaterial.uniforms.uSignalMode.value = signalModeIndex(config.signalBasis);
    crustMaterial.uniforms.uMotionScale.value = config.motionScale;
    crustMaterial.uniforms.uCrustDark.value.setRGB(...theme.crustDark);
    crustMaterial.uniforms.uCrustMid.value.setRGB(...theme.crustMid);
    crustMaterial.uniforms.uCrustHot.value.setRGB(...theme.crustHot);
    crustMaterial.uniforms.uDissolveEdge.value.setRGB(...theme.crustDissolveEdge);
    crustMaterial.uniforms.uPosColor.value.setRGB(...theme.posColor);
    crustMaterial.uniforms.uNegColor.value.setRGB(...theme.negColor);
    crustMaterial.uniforms.uFlipColor.value.setRGB(...theme.flipColor);

    atmoMaterial.uniforms.uMotionScale.value = config.motionScale;
    atmoMaterial.uniforms.uActivity.value = Math.min(1, snapshot.metrics.activeNeuronFraction * 1.1);
    atmoMaterial.uniforms.uInnerColor.value.setRGB(...theme.atmosphereInner);
    atmoMaterial.uniforms.uOuterColor.value.setRGB(...theme.atmosphereOuter);

    nodeMaterial.uniforms.uMotionScale.value = config.motionScale;
    nodeMaterial.uniforms.uPosColor.value.setRGB(...theme.posColor);
    nodeMaterial.uniforms.uNegColor.value.setRGB(...theme.negColor);
    nodeMaterial.uniforms.uFlipColor.value.setRGB(...theme.flipColor);
    nodeMaterial.uniforms.uDormantColor.value.setRGB(...theme.dormantColor);

    filamentMaterial.uniforms.uMotionScale.value = config.motionScale;
    filamentMaterial.uniforms.uFilamentMode.value = filamentModeIndex(config.filamentStyle);
    filamentMaterial.uniforms.uPosColor.value.setRGB(...theme.posColor);
    filamentMaterial.uniforms.uNegColor.value.setRGB(...theme.negColor);
    filamentMaterial.uniforms.uFlipColor.value.setRGB(...theme.flipColor);

    coreMaterial.uniforms.uMotionScale.value = config.motionScale;
    coreMaterial.uniforms.uEnergy.value = Math.min(1.4, snapshot.metrics.outputRms * 2.4 + 0.25);
    coreMaterial.uniforms.uColorA.value.setRGB(...theme.coreColorA);
    coreMaterial.uniforms.uColorB.value.setRGB(...theme.coreColorB);

    shardMaterial.uniforms.uMotionScale.value = config.motionScale;
    shardMaterial.uniforms.uPosColor.value.setRGB(...theme.posColor);
    shardMaterial.uniforms.uNegColor.value.setRGB(...theme.negColor);
    shardMaterial.uniforms.uFlipColor.value.setRGB(...theme.flipColor);
  }, [
    theme,
    surfaceTex,
    config.signalBasis,
    config.motionScale,
    config.filamentStyle,
    snapshot.metrics.activeNeuronFraction,
    snapshot.metrics.outputRms,
    crustMaterial,
    atmoMaterial,
    nodeMaterial,
    filamentMaterial,
    coreMaterial,
    shardMaterial,
  ]);

  // --- Node Geometries with Instanced Energy/Meta Attributes ---
  const inputNodeGeo = useMemo(() => {
    const g = new THREE.OctahedronGeometry(0.24, 0);
    g.setAttribute('aNodeEnergy', new THREE.InstancedBufferAttribute(new Float32Array(snapshot.inputDim * 4), 4));
    g.setAttribute('aNodeMeta', new THREE.InstancedBufferAttribute(new Float32Array(snapshot.inputDim * 4), 4));
    return g;
  }, [snapshot.inputDim]);

  const hiddenNodeGeo = useMemo(() => {
    const g = new THREE.IcosahedronGeometry(0.27, 1);
    g.setAttribute('aNodeEnergy', new THREE.InstancedBufferAttribute(new Float32Array(snapshot.hiddenDim * 4), 4));
    g.setAttribute('aNodeMeta', new THREE.InstancedBufferAttribute(new Float32Array(snapshot.hiddenDim * 4), 4));
    return g;
  }, [snapshot.hiddenDim]);

  const outputNodeGeo = useMemo(() => {
    const g = new THREE.OctahedronGeometry(0.21, 1);
    g.setAttribute('aNodeEnergy', new THREE.InstancedBufferAttribute(new Float32Array(snapshot.outputDim * 4), 4));
    g.setAttribute('aNodeMeta', new THREE.InstancedBufferAttribute(new Float32Array(snapshot.outputDim * 4), 4));
    return g;
  }, [snapshot.outputDim]);

  // Fill node energy & focus highlight attributes
  useEffect(() => {
    const basis = config.signalBasis;

    const focusKind = activeFocus?.kind ?? null;
    const focusIdx = activeFocus?.index ?? -1;

    // Input nodes (32)
    const inE = inputNodeGeo.getAttribute('aNodeEnergy') as THREE.InstancedBufferAttribute;
    const inM = inputNodeGeo.getAttribute('aNodeMeta') as THREE.InstancedBufferAttribute;
    const inEA = inE.array as Float32Array;
    const inMA = inM.array as Float32Array;

    for (let i = 0; i < snapshot.inputDim; i++) {
      const n = snapshot.inputNodes[i];
      const mag =
        basis === 'temporal-delta'
          ? n.deltaEnergy
          : basis === 'weight-coupling'
            ? n.weightNorm01
            : n.activationNorm;
      const sgn = basis === 'temporal-delta' ? (n.paramDelta >= 0 ? 1 : -1) : n.activation >= 0 ? 1 : -1;
      inEA[i * 4] = mag;
      inEA[i * 4 + 1] = sgn;
      inEA[i * 4 + 2] = n.deltaEnergy;
      inEA[i * 4 + 3] = Math.min(1, n.signFlipCount / 8);

      let hi = 1;
      if (focusKind === 'input') hi = focusIdx === i ? 2 : 0;
      else if (focusKind === 'edge') {
        const e = snapshot.edges[focusIdx];
        hi = e && e.stage === 0 && e.srcIndex === i ? 2 : 0;
      }
      inMA[i * 4] = i;
      inMA[i * 4 + 1] = 0;
      inMA[i * 4 + 2] = hi;
      inMA[i * 4 + 3] = (i * 0.6180339) % 1;
    }
    inE.needsUpdate = true;
    inM.needsUpdate = true;

    // Hidden GELU neurons (64)
    const hidE = hiddenNodeGeo.getAttribute('aNodeEnergy') as THREE.InstancedBufferAttribute;
    const hidM = hiddenNodeGeo.getAttribute('aNodeMeta') as THREE.InstancedBufferAttribute;
    const hidEA = hidE.array as Float32Array;
    const hidMA = hidM.array as Float32Array;

    for (let k = 0; k < snapshot.hiddenDim; k++) {
      const n = snapshot.hiddenNodes[k];
      const mag =
        basis === 'temporal-delta'
          ? n.deltaEnergy
          : basis === 'weight-coupling'
            ? n.structuralEnergy
            : n.saliency;
      const sgn = basis === 'temporal-delta' ? (n.biasDelta >= 0 ? 1 : -1) : n.activation >= 0 ? 1 : -1;
      hidEA[k * 4] = mag;
      hidEA[k * 4 + 1] = sgn;
      hidEA[k * 4 + 2] = Math.min(1, n.geluGate);
      hidEA[k * 4 + 3] = Math.min(1, n.signFlipFraction * 4.0);

      let hi = 1;
      if (focusKind === 'hidden') hi = focusIdx === k ? 2 : 0;
      else if (focusKind === 'edge') {
        const e = snapshot.edges[focusIdx];
        const touches = e && ((e.stage === 0 && e.dstIndex === k) || (e.stage === 1 && e.srcIndex === k));
        hi = touches ? 2 : 0;
      }
      hidMA[k * 4] = k;
      hidMA[k * 4 + 1] = 1;
      hidMA[k * 4 + 2] = hi;
      hidMA[k * 4 + 3] = (k * 0.381966) % 1;
    }
    hidE.needsUpdate = true;
    hidM.needsUpdate = true;

    // Output nodes (32)
    const outE = outputNodeGeo.getAttribute('aNodeEnergy') as THREE.InstancedBufferAttribute;
    const outM = outputNodeGeo.getAttribute('aNodeMeta') as THREE.InstancedBufferAttribute;
    const outEA = outE.array as Float32Array;
    const outMA = outM.array as Float32Array;

    for (let j = 0; j < snapshot.outputDim; j++) {
      const n = snapshot.outputNodes[j];
      const mag =
        basis === 'temporal-delta'
          ? n.deltaEnergy
          : basis === 'weight-coupling'
            ? n.weightNorm01
            : n.activationNorm;
      const sgn = basis === 'temporal-delta' ? (n.paramDelta >= 0 ? 1 : -1) : n.activation >= 0 ? 1 : -1;
      outEA[j * 4] = mag;
      outEA[j * 4 + 1] = sgn;
      outEA[j * 4 + 2] = n.deltaEnergy;
      outEA[j * 4 + 3] = Math.min(1, n.signFlipCount / 8);

      let hi = 1;
      if (focusKind === 'output') hi = focusIdx === j ? 2 : 0;
      else if (focusKind === 'edge') {
        const e = snapshot.edges[focusIdx];
        hi = e && e.stage === 1 && e.dstIndex === j ? 2 : 0;
      }
      outMA[j * 4] = j;
      outMA[j * 4 + 1] = 2;
      outMA[j * 4 + 2] = hi;
      outMA[j * 4 + 3] = (j * 0.754877) % 1;
    }
    outE.needsUpdate = true;
    outM.needsUpdate = true;

    // Sync GPU filament focus uniforms
    if (focusKind === 'input') {
      filamentMaterial.uniforms.uHasFocus.value = 1;
      filamentMaterial.uniforms.uFocusStage.value = 0;
      filamentMaterial.uniforms.uFocusIndex.value = focusIdx;
    } else if (focusKind === 'hidden') {
      filamentMaterial.uniforms.uHasFocus.value = 1;
      filamentMaterial.uniforms.uFocusStage.value = 1;
      filamentMaterial.uniforms.uFocusIndex.value = focusIdx;
    } else if (focusKind === 'output') {
      filamentMaterial.uniforms.uHasFocus.value = 1;
      filamentMaterial.uniforms.uFocusStage.value = 2;
      filamentMaterial.uniforms.uFocusIndex.value = focusIdx;
    } else {
      filamentMaterial.uniforms.uHasFocus.value = 0;
      filamentMaterial.uniforms.uFocusStage.value = -1;
      filamentMaterial.uniforms.uFocusIndex.value = -1;
    }
  }, [snapshot, config.signalBasis, activeFocus, inputNodeGeo, hiddenNodeGeo, outputNodeGeo, filamentMaterial]);

  // --- Persistent GPU Synaptic Filament Geometry (updated in-place, zero GC churn) ---
  const edgeCount = snapshot.edges.length;
  const { filamentGeo, shardBasePositions } = useMemo(() => {
    const vertsPerEdge = FILAMENT_SEGMENTS * 2;
    const totalVerts = edgeCount * vertsPerEdge;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(totalVerts * 3), 3));
    g.setAttribute('aStart', new THREE.BufferAttribute(new Float32Array(totalVerts * 3), 3));
    g.setAttribute('aControl', new THREE.BufferAttribute(new Float32Array(totalVerts * 3), 3));
    g.setAttribute('aEnd', new THREE.BufferAttribute(new Float32Array(totalVerts * 3), 3));
    g.setAttribute('aT', new THREE.BufferAttribute(new Float32Array(totalVerts), 1));
    g.setAttribute('aEdgeData', new THREE.BufferAttribute(new Float32Array(totalVerts * 4), 4));
    g.setAttribute('aEdgeIds', new THREE.BufferAttribute(new Float32Array(totalVerts * 3), 3));
    return { filamentGeo: g, shardBasePositions: new Float32Array(edgeCount * 3) };
  }, [edgeCount]);

  useEffect(() => {
    return () => {
      filamentGeo.dispose();
    };
  }, [filamentGeo]);

  // --- Scalar Weight Crystal Geometry (4,096 micro-octahedra) ---
  const shardGeo = useMemo(() => {
    const g = new THREE.OctahedronGeometry(0.082, 0);
    g.setAttribute('aBasePos', new THREE.InstancedBufferAttribute(new Float32Array(edgeCount * 3), 3));
    g.setAttribute('aShardData', new THREE.InstancedBufferAttribute(new Float32Array(edgeCount * 4), 4));
    return g;
  }, [edgeCount]);

  // Populate filament Bezier endpoints, relevances, and shard collar positions in-place
  useEffect(() => {
    const vertsPerEdge = FILAMENT_SEGMENTS * 2;
    const posAttr = filamentGeo.getAttribute('position') as THREE.BufferAttribute;
    const startAttr = filamentGeo.getAttribute('aStart') as THREE.BufferAttribute;
    const ctrlAttr = filamentGeo.getAttribute('aControl') as THREE.BufferAttribute;
    const endAttr = filamentGeo.getAttribute('aEnd') as THREE.BufferAttribute;
    const tAttr = filamentGeo.getAttribute('aT') as THREE.BufferAttribute;
    const dataAttr = filamentGeo.getAttribute('aEdgeData') as THREE.BufferAttribute;
    const idsAttr = filamentGeo.getAttribute('aEdgeIds') as THREE.BufferAttribute;

    const dummyPos = posAttr.array as Float32Array;
    const aStart = startAttr.array as Float32Array;
    const aControl = ctrlAttr.array as Float32Array;
    const aEnd = endAttr.array as Float32Array;
    const aT = tAttr.array as Float32Array;
    const aEdgeData = dataAttr.array as Float32Array;
    const aEdgeIds = idsAttr.array as Float32Array;

    const vStart = new THREE.Vector3();
    const vEnd = new THREE.Vector3();
    const vMid = new THREE.Vector3();
    const vCtrl = new THREE.Vector3();
    const vCross = new THREE.Vector3();
    const vUp = new THREE.Vector3(0, 1, 0);

    for (let eIdx = 0; eIdx < snapshot.edges.length; eIdx++) {
      const edge = snapshot.edges[eIdx];
      const srcArr = edge.stage === 0 ? unitLayout.inputPos : unitLayout.hiddenPos;
      const dstArr = edge.stage === 0 ? unitLayout.hiddenPos : unitLayout.outputPos;
      const sOff = edge.srcIndex * 3;
      const dOff = edge.dstIndex * 3;

      vStart.set(srcArr[sOff], srcArr[sOff + 1], srcArr[sOff + 2]);
      vEnd.set(dstArr[dOff], dstArr[dOff + 1], dstArr[dOff + 2]);
      vMid.addVectors(vStart, vEnd).multiplyScalar(0.5);

      vCross.crossVectors(vStart, vEnd);
      const crossLen = vCross.length();
      if (crossLen > 1e-4) {
        vCross.divideScalar(crossLen);
      } else {
        vCross.copy(vUp);
      }

      const radialMidLen = vMid.length();
      const targetMidR = edge.stage === 0 ? 4.35 : 2.55;
      if (radialMidLen > 1e-4) {
        vCtrl.copy(vMid).multiplyScalar(targetMidR / radialMidLen);
      } else {
        vCtrl.copy(vCross).multiplyScalar(targetMidR * 0.5);
      }
      const swirlSign = ((edge.srcIndex + edge.dstIndex) % 2 === 0 ? 1 : -1) * 0.34;
      vCtrl.addScaledVector(vCross, swirlSign);

      const tShard = edge.stage === 0 ? 0.74 : 0.26;
      const omt = 1 - tShard;
      shardBasePositions[eIdx * 3] =
        omt * omt * vStart.x + 2 * omt * tShard * vCtrl.x + tShard * tShard * vEnd.x;
      shardBasePositions[eIdx * 3 + 1] =
        omt * omt * vStart.y + 2 * omt * tShard * vCtrl.y + tShard * tShard * vEnd.y;
      shardBasePositions[eIdx * 3 + 2] =
        omt * omt * vStart.z + 2 * omt * tShard * vCtrl.z + tShard * tShard * vEnd.z;

      const rel = getEdgeRelevance(edge, config.signalBasis);
      const sgn = getEdgeSigned(edge, config.signalBasis);
      const flip = edge.signFlip ? 1 : 0;
      const phase = ((edge.edgeIndex * 2654435761) >>> 0) / 4294967296;

      let vBase = eIdx * vertsPerEdge;
      for (let s = 0; s < FILAMENT_SEGMENTS; s++) {
        const t0 = s / FILAMENT_SEGMENTS;
        const t1 = (s + 1) / FILAMENT_SEGMENTS;
        for (let endPt = 0; endPt < 2; endPt++) {
          const vi = vBase++;
          const vi3 = vi * 3;
          const vi4 = vi * 4;
          const tVal = endPt === 0 ? t0 : t1;

          dummyPos[vi3] = vStart.x + (vEnd.x - vStart.x) * tVal;
          dummyPos[vi3 + 1] = vStart.y + (vEnd.y - vStart.y) * tVal;
          dummyPos[vi3 + 2] = vStart.z + (vEnd.z - vStart.z) * tVal;

          aStart[vi3] = vStart.x;
          aStart[vi3 + 1] = vStart.y;
          aStart[vi3 + 2] = vStart.z;
          aControl[vi3] = vCtrl.x;
          aControl[vi3 + 1] = vCtrl.y;
          aControl[vi3 + 2] = vCtrl.z;
          aEnd[vi3] = vEnd.x;
          aEnd[vi3 + 1] = vEnd.y;
          aEnd[vi3 + 2] = vEnd.z;
          aT[vi] = tVal;

          aEdgeData[vi4] = rel;
          aEdgeData[vi4 + 1] = sgn;
          aEdgeData[vi4 + 2] = flip;
          aEdgeData[vi4 + 3] = phase;

          aEdgeIds[vi3] = edge.stage;
          aEdgeIds[vi3 + 1] = edge.srcIndex;
          aEdgeIds[vi3 + 2] = edge.dstIndex;
        }
      }
    }

    posAttr.needsUpdate = true;
    startAttr.needsUpdate = true;
    ctrlAttr.needsUpdate = true;
    endAttr.needsUpdate = true;
    tAttr.needsUpdate = true;
    dataAttr.needsUpdate = true;
    idsAttr.needsUpdate = true;

    const shardBaseAttr = shardGeo.getAttribute('aBasePos') as THREE.InstancedBufferAttribute;
    shardBaseAttr.copyArray(shardBasePositions);
    shardBaseAttr.needsUpdate = true;
    lastShardSyncRadialRef.current = -1;
  }, [filamentGeo, shardGeo, shardBasePositions, snapshot, unitLayout, config.signalBasis]);

  useEffect(() => {
    const dataAttr = shardGeo.getAttribute('aShardData') as THREE.InstancedBufferAttribute;
    const dArr = dataAttr.array as Float32Array;
    const focusKind = activeFocus?.kind ?? null;
    const focusIdx = activeFocus?.index ?? -1;

    for (let i = 0; i < snapshot.edges.length; i++) {
      const edge = snapshot.edges[i];
      const rel = getEdgeRelevance(edge, config.signalBasis);
      const sgn = getEdgeSigned(edge, config.signalBasis);
      let hi = 1;
      if (focusKind === 'input') hi = edge.stage === 0 && edge.srcIndex === focusIdx ? 2 : 0;
      else if (focusKind === 'hidden') {
        hi =
          (edge.stage === 0 && edge.dstIndex === focusIdx) ||
          (edge.stage === 1 && edge.srcIndex === focusIdx)
            ? 2
            : 0;
      } else if (focusKind === 'output') hi = edge.stage === 1 && edge.dstIndex === focusIdx ? 2 : 0;
      else if (focusKind === 'edge') hi = focusIdx === i ? 2 : 0;

      dArr[i * 4] = rel;
      dArr[i * 4 + 1] = sgn;
      dArr[i * 4 + 2] = edge.signFlip ? 1 : 0;
      dArr[i * 4 + 3] = hi;
    }
    dataAttr.needsUpdate = true;
  }, [shardGeo, snapshot.edges, config.signalBasis, activeFocus]);

  // --- Per-frame 60fps smooth uniform & instanced matrix sync ---
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const liveInPosRef = useRef<Float32Array>(new Float32Array(unitLayout.inputPos));
  const liveHidPosRef = useRef<Float32Array>(new Float32Array(unitLayout.hiddenPos));
  const liveOutPosRef = useRef<Float32Array>(new Float32Array(unitLayout.outputPos));
  const lastShardSyncRadialRef = useRef<number>(-1);
  const hudTierCheckRef = useRef(0);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const blend = blendRef.current;
    const ms = config.motionScale;
    const animationDt = dt * animationRate;

    // Update all GPU shader uniforms directly (zero React re-renders!)
    crustMaterial.uniforms.uTime.value += animationDt;
    crustMaterial.uniforms.uDissolve.value = blend.crustDissolve;
    crustMaterial.uniforms.uOpacity.value = blend.crustOpacity;
    crustMaterial.depthWrite = blend.crustDissolve < 0.05 && blend.crustOpacity > 0.98;

    atmoMaterial.uniforms.uTime.value += animationDt;
    atmoMaterial.uniforms.uIntensity.value = blend.atmosphereIntensity;

    nodeMaterial.uniforms.uTime.value += animationDt;
    nodeMaterial.uniforms.uReveal.value = blend.shellReveal;
    nodeMaterial.depthWrite = blend.shellReveal > 0.72;

    if (strataCageGroupRef.current) {
      strataCageGroupRef.current.scale.setScalar(blend.radialScale);
      const cageVis =
        config.spatialTopology === 'concentric-shells'
          ? blend.shellReveal * (1.0 - blend.weightCrystalReveal * 0.55)
          : 0;
      for (let i = 0; i < strataCageMatsRef.current.length; i++) {
        const m = strataCageMatsRef.current[i];
        if (m) m.opacity = cageVis * (i === 1 ? 0.11 : 0.075);
      }
    }

    filamentMaterial.uniforms.uTime.value += animationDt;
    filamentMaterial.uniforms.uRadialScale.value = blend.radialScale;
    filamentMaterial.uniforms.uFilamentReveal.value = blend.filamentReveal;
    filamentMaterial.uniforms.uRelevanceCutoff.value = blend.effectiveRelevanceCutoff;

    coreMaterial.uniforms.uTime.value += animationDt;
    coreMaterial.uniforms.uIntensity.value = blend.coreIntensity;

    shardMaterial.uniforms.uTime.value += animationDt;
    shardMaterial.uniforms.uReveal.value = blend.weightCrystalReveal;
    shardMaterial.uniforms.uRelevanceCutoff.value = blend.effectiveRelevanceCutoff;
    shardMaterial.uniforms.uRadialScale.value = blend.radialScale;

    // Gentle planetary precession (slows down smoothly as observer approaches closely for effortless clicking)
    if (planetGroupRef.current) {
      const rotRate = 0.065 * ms * (1.0 - blend.approach * 0.78);
      planetGroupRef.current.rotation.y += animationDt * rotRate;
    }

    // Smoothly morph node coordinates when switching topologies & scale by radialScale
    const lerpK = 1 - Math.exp(-dt * 8.0);
    const rScale = blend.radialScale;

    const lerpAndSync = (
      mesh: THREE.InstancedMesh | null,
      live: Float32Array,
      target: Float32Array,
      count: number,
      baseSizes: (idx: number) => number
    ) => {
      if (!mesh) return;
      for (let i = 0; i < count; i++) {
        const i3 = i * 3;
        live[i3] += (target[i3] - live[i3]) * lerpK;
        live[i3 + 1] += (target[i3 + 1] - live[i3 + 1]) * lerpK;
        live[i3 + 2] += (target[i3 + 2] - live[i3 + 2]) * lerpK;

        dummy.position.set(live[i3] * rScale, live[i3 + 1] * rScale, live[i3 + 2] * rScale);
        dummy.rotation.set(i * 0.27, i * 0.41, 0);
        dummy.scale.setScalar(baseSizes(i));
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
      }
      mesh.instanceMatrix.needsUpdate = true;
    };

    lerpAndSync(inputMeshRef.current, liveInPosRef.current, unitLayout.inputPos, snapshot.inputDim, (i) => {
      const n = snapshot.inputNodes[i];
      return 0.72 + n.activationNorm * 0.65;
    });
    lerpAndSync(hiddenMeshRef.current, liveHidPosRef.current, unitLayout.hiddenPos, snapshot.hiddenDim, (k) => {
      const n = snapshot.hiddenNodes[k];
      return 0.64 + n.saliency * 0.78 + n.geluGate * 0.22;
    });
    lerpAndSync(outputMeshRef.current, liveOutPosRef.current, unitLayout.outputPos, snapshot.outputDim, (j) => {
      const n = snapshot.outputNodes[j];
      return 0.70 + n.activationNorm * 0.65;
    });

    // Keep scalar weight shard raycast matrices synced whenever weight crystals are visible
    if (
      shardMeshRef.current &&
      blend.weightCrystalReveal > 0.25 &&
      Math.abs(lastShardSyncRadialRef.current - rScale) > 0.035
    ) {
      lastShardSyncRadialRef.current = rScale;
      const nEdges = snapshot.edges.length;
      for (let i = 0; i < nEdges; i++) {
        const i3 = i * 3;
        dummy.position.set(
          shardBasePositions[i3] * rScale,
          shardBasePositions[i3 + 1] * rScale,
          shardBasePositions[i3 + 2] * rScale
        );
        dummy.rotation.set(0, 0, 0);
        dummy.scale.setScalar(1.1);
        dummy.updateMatrix();
        shardMeshRef.current.setMatrixAt(i, dummy.matrix);
      }
      shardMeshRef.current.instanceMatrix.needsUpdate = true;
    }

    hudTierCheckRef.current += dt;
    if (hudTierCheckRef.current > 0.14) {
      hudTierCheckRef.current = 0;
      const tier = blend.regimeIndex;
      setHudApproachTier((prev) => (prev === tier ? prev : tier));
    }
  });

  // Reset shard raycast cache when topology changes
  useEffect(() => {
    lastShardSyncRadialRef.current = -1;
  }, [shardBasePositions]);

  // --- Pointer Interactions ---
  const handleNodeMove = (kind: 'input' | 'hidden' | 'output') => (e: ThreeEvent<PointerEvent>) => {
    if (blendRef.current.shellReveal < 0.25) return;
    e.stopPropagation();
    if (e.instanceId !== undefined) {
      setHoveredEntity({ kind, index: e.instanceId });
      document.body.style.cursor = 'pointer';
    }
  };

  const handleNodeOut = () => {
    setHoveredEntity(null);
    document.body.style.cursor = 'default';
  };

  const handleNodeClick = (kind: 'input' | 'hidden' | 'output') => (e: ThreeEvent<MouseEvent>) => {
    if (blendRef.current.shellReveal < 0.25) return;
    e.stopPropagation();
    if (e.instanceId === undefined) return;
    const idx = e.instanceId;
    setSelectedEntity({ kind, index: idx });
    if (kind === 'input') {
      const n = snapshot.inputNodes[idx];
      onSelectElement(
        n.globalIndex,
        `B${snapshot.blockIndex} Input ch#${idx} (${n.shortName}) · x̂=${fmtSigned(n.activation)} · γ=${n.paramVal.toFixed(3)} · ‖W0[:,${idx}]‖=${n.weightNorm.toFixed(3)}`
      );
    } else if (kind === 'hidden') {
      const n = snapshot.hiddenNodes[idx];
      onSelectElement(
        n.globalIndex,
        `B${snapshot.blockIndex} GELU Neuron #${idx} · z=${fmtSigned(n.preActivation)} → h=${fmtSigned(n.activation)} · gate=${n.geluGate.toFixed(2)} · in#${n.dominantInput}→out#${n.dominantOutput}`
      );
    } else {
      const n = snapshot.outputNodes[idx];
      onSelectElement(
        n.globalIndex,
        `B${snapshot.blockIndex} Output ch#${idx} (${n.shortName}) · y=${fmtSigned(n.activation)} · b2=${fmtSigned(n.paramVal)} · ‖W2[${idx},:]‖=${n.weightNorm.toFixed(3)}`
      );
    }
  };

  const handleShardMove = (e: ThreeEvent<PointerEvent>) => {
    if (blendRef.current.weightCrystalReveal < 0.35) return;
    e.stopPropagation();
    if (e.instanceId !== undefined) {
      const edge = snapshot.edges[e.instanceId];
      if (!edge) return;
      const rel = getEdgeRelevance(edge, config.signalBasis);
      if (rel < blendRef.current.effectiveRelevanceCutoff * 0.78) return;
      setHoveredEntity({ kind: 'edge', index: e.instanceId });
      document.body.style.cursor = 'pointer';
    }
  };

  const handleShardClick = (e: ThreeEvent<MouseEvent>) => {
    if (blendRef.current.weightCrystalReveal < 0.35) return;
    e.stopPropagation();
    if (e.instanceId === undefined) return;
    const edge = snapshot.edges[e.instanceId];
    if (!edge) return;
    setSelectedEntity({ kind: 'edge', index: e.instanceId });
    onSelectElement(
      edge.globalIndex,
      `${edge.shortName}[${edge.row},${edge.col}] · w=${fmtSigned(edge.weight, 4)} · Δ=${fmtSigned(edge.delta, 4)} · contrib=${fmtSigned(edge.contribution, 4)}`
    );
  };

  // Compute callout position & readout for hovered/selected entity
  const focusCallout = useMemo(() => {
    if (!activeFocus) return null;
    const rScale = blendRef.current.radialScale;
    if (activeFocus.kind === 'input') {
      const n = snapshot.inputNodes[activeFocus.index];
      if (!n) return null;
      const i3 = n.index * 3;
      return {
        pos: [
          unitLayout.inputPos[i3] * rScale,
          unitLayout.inputPos[i3 + 1] * rScale + 0.55,
          unitLayout.inputPos[i3 + 2] * rScale,
        ] as [number, number, number],
        title: `INPUT RESIDUAL #${n.index} · ${n.shortName}`,
        line1: `x̂=${fmtSigned(n.activation)} · γ=${n.paramVal.toFixed(3)} · ‖W0‖=${n.weightNorm.toFixed(2)}`,
        line2: `fan-out → 64 GELU units · flips:${n.signFlipCount}`,
      };
    }
    if (activeFocus.kind === 'hidden') {
      const n = snapshot.hiddenNodes[activeFocus.index];
      if (!n) return null;
      const i3 = n.index * 3;
      return {
        pos: [
          unitLayout.hiddenPos[i3] * rScale,
          unitLayout.hiddenPos[i3 + 1] * rScale + 0.58,
          unitLayout.hiddenPos[i3 + 2] * rScale,
        ] as [number, number, number],
        title: `GELU NEURON #${n.index} · B${snapshot.blockIndex}.mlp`,
        line1: `z=${fmtSigned(n.preActivation)} → h=${fmtSigned(n.activation)} · gate g'=${n.geluGate.toFixed(2)}`,
        line2: `sal ${(n.saliency * 100).toFixed(0)}% · pathway in#${n.dominantInput} → out#${n.dominantOutput}`,
      };
    }
    if (activeFocus.kind === 'output') {
      const n = snapshot.outputNodes[activeFocus.index];
      if (!n) return null;
      const i3 = n.index * 3;
      return {
        pos: [
          unitLayout.outputPos[i3] * rScale,
          unitLayout.outputPos[i3 + 1] * rScale + 0.52,
          unitLayout.outputPos[i3 + 2] * rScale,
        ] as [number, number, number],
        title: `OUTPUT RESIDUAL #${n.index} · ${n.shortName}`,
        line1: `y=${fmtSigned(n.activation)} · b2=${fmtSigned(n.paramVal)} · ‖W2‖=${n.weightNorm.toFixed(2)}`,
        line2: `fan-in ← 64 GELU units · flips:${n.signFlipCount}`,
      };
    }
    const e = snapshot.edges[activeFocus.index];
    if (!e) return null;
    const i3 = e.edgeIndex * 3;
    return {
      pos: [
        shardBasePositions[i3] * rScale,
        shardBasePositions[i3 + 1] * rScale + 0.42,
        shardBasePositions[i3 + 2] * rScale,
      ] as [number, number, number],
      title: `${e.shortName}[${e.row}, ${e.col}]${e.signFlip ? ' ⇄ FLIP' : ''}`,
      line1: `w(α)=${fmtSigned(e.weight, 4)} · Δ=${fmtSigned(e.delta, 4)}`,
      line2:
        e.stage === 0
          ? `in#${e.srcIndex} → gelu#${e.dstIndex} · flow=${fmtSigned(e.contribution, 3)}`
          : `gelu#${e.srcIndex} → out#${e.dstIndex} · flow=${fmtSigned(e.contribution, 3)}`,
    };
  }, [activeFocus, snapshot, unitLayout, shardBasePositions, hudApproachTier]);

  return (
    <group ref={planetGroupRef}>
      {/* Regime I/II: Data-driven planetary photosphere crust with continuous energy dissolve */}
      <mesh material={crustMaterial} renderOrder={4}>
        <icosahedronGeometry args={[5.68, 5]} />
      </mesh>

      {/* Volumetric Fresnel Atmosphere Halo */}
      <mesh material={atmoMaterial} renderOrder={5}>
        <sphereGeometry args={[7.05, 48, 32]} />
      </mesh>

      {showGlimmer && <PlanetGlimmer animationRate={animationRate} />}

      {/* Dimensional Astrolabe Telemetry Rings */}
      <DimensionalRings config={config} blendRef={blendRef} />

      {/* Central Residual Singularity Core */}
      <mesh material={coreMaterial}>
        <icosahedronGeometry args={[0.72, 4]} />
      </mesh>

      {/* Delicate Translucent Geodesic Stratum Cages (32 · 64 · 32 shells) */}
      <group ref={strataCageGroupRef}>
        {[
          { r: 5.15, detail: 1, col: theme.ringColor },
          { r: 3.35, detail: 2, col: '#f5b342' },
          { r: 1.72, detail: 1, col: '#2fd68a' },
        ].map((cage, idx) => (
          <mesh key={idx} renderOrder={1}>
            <icosahedronGeometry args={[cage.r, cage.detail]} />
            <meshBasicMaterial
              ref={(el) => {
                if (el) strataCageMatsRef.current[idx] = el;
              }}
              color={cage.col}
              wireframe
              transparent
              opacity={0.0}
              blending={THREE.AdditiveBlending}
              depthWrite={false}
            />
          </mesh>
        ))}
      </group>

      {/* Regime II+: Input Residual Shell (d = 32) */}
      <instancedMesh
        ref={inputMeshRef}
        args={[inputNodeGeo, nodeMaterial, snapshot.inputDim]}
        frustumCulled={false}
        onPointerMove={handleNodeMove('input')}
        onPointerOut={handleNodeOut}
        onClick={handleNodeClick('input')}
      />

      {/* Regime II+: Hidden GELU Mantle (d = 64) */}
      <instancedMesh
        ref={hiddenMeshRef}
        args={[hiddenNodeGeo, nodeMaterial, snapshot.hiddenDim]}
        frustumCulled={false}
        onPointerMove={handleNodeMove('hidden')}
        onPointerOut={handleNodeOut}
        onClick={handleNodeClick('hidden')}
      />

      {/* Regime II+: Output Residual Emitter Core (d = 32) */}
      <instancedMesh
        ref={outputMeshRef}
        args={[outputNodeGeo, nodeMaterial, snapshot.outputDim]}
        frustumCulled={false}
        onPointerMove={handleNodeMove('output')}
        onPointerOut={handleNodeOut}
        onClick={handleNodeClick('output')}
      />

      {/* Regime III+: All 4,096 GPU-Curved Synaptic Filaments (relevance-gated LOD + signal flow) */}
      <lineSegments geometry={filamentGeo} material={filamentMaterial} frustumCulled={false} renderOrder={2} />

      {/* Regime IV: All 4,096 Individual Scalar Weight Crystals */}
      <instancedMesh
        ref={shardMeshRef}
        args={[shardGeo, shardMaterial, snapshot.edges.length]}
        frustumCulled={false}
        onPointerMove={handleShardMove}
        onPointerOut={handleNodeOut}
        onClick={handleShardClick}
      />

      {/* Planet Identity Pin from Orbital/Universe Distance */}
      {showLandmarkPins && hudApproachTier <= 1 && (
        <Html position={[0, 7.6, 0]} center zIndexRange={[18, 0]} style={{ pointerEvents: 'none' }}>
          <div className="planet-beacon-tag">
            <span className="pb-title">BLOCK {snapshot.blockIndex} · MLP PLANET</span>
            <span className="pb-dims">
              ln2 [32] → W0 [64×32] → GELU [64] → W2 [32×64]
            </span>
          </div>
        </Html>
      )}

      {/* Subtle Stratum Guide Pins inside Mantle/Core */}
      {showLandmarkPins && hudApproachTier >= 2 && !focusCallout && (
        <>
          <Html
            position={[0, (config.spatialTopology === 'bipolar-axis' ? 5.1 : 5.75) * blendRef.current.radialScale, 0]}
            center
            zIndexRange={[12, 0]}
            style={{ pointerEvents: 'none' }}
          >
            <div className="planet-stratum-tag">INPUT RESIDUAL · d={snapshot.inputDim}</div>
          </Html>
          <Html
            position={[
              (config.spatialTopology === 'bipolar-axis' ? 4.9 : 3.85) * blendRef.current.radialScale,
              0.3,
              0,
            ]}
            center
            zIndexRange={[12, 0]}
            style={{ pointerEvents: 'none' }}
          >
            <div className="planet-stratum-tag planet-stratum-tag--hidden">
              GELU MANTLE · d={snapshot.hiddenDim} ({Math.round(snapshot.metrics.activeNeuronFraction * 100)}% open)
            </div>
          </Html>
          <Html
            position={[
              0,
              config.spatialTopology === 'bipolar-axis'
                ? -5.1 * blendRef.current.radialScale
                : -2.05 * blendRef.current.radialScale,
              0,
            ]}
            center
            zIndexRange={[12, 0]}
            style={{ pointerEvents: 'none' }}
          >
            <div className="planet-stratum-tag planet-stratum-tag--out">
              OUTPUT RESIDUAL · d={snapshot.outputDim}
            </div>
          </Html>
        </>
      )}

      {/* Live Hovered / Selected Computational Callout */}
      {focusCallout && !hideTooltips && (
        <Html position={focusCallout.pos} center={false} zIndexRange={[45, 0]} style={{ pointerEvents: 'none' }}>
          <div className="callout-pin callout-pin--selected">
            <div className="callout-leader" />
            <div className="callout-box">
              <div className="callout-head">
                <span className="callout-dot" />
                <span className="callout-coord">{focusCallout.title}</span>
              </div>
              <div className="callout-metrics">
                <span className="metric-val">{focusCallout.line1}</span>
              </div>
              <div className="callout-metrics">
                <span className="metric-rms">{focusCallout.line2}</span>
              </div>
            </div>
          </div>
        </Html>
      )}
    </group>
  );
};

// ============================================================================
// 5. CAMERA RIG & CONTINUOUS APPROACH ENGINE
// ============================================================================
const PlanetCameraRig: React.FC<{
  config: PlanetaryVisualConfig;
  flight: CameraFlightRequest | null;
  cancelFlightToken: number;
  blendRef: React.MutableRefObject<TransitionBlendState>;
  onTelemetry: (t: PlanetaryTelemetry) => void;
}> = ({ config, flight, cancelFlightToken, blendRef, onTelemetry }) => {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const flightTweenRef = useRef<gsap.core.Timeline | null>(null);
  const lastCancelTokenRef = useRef(cancelFlightToken);
  const smoothApproachRef = useRef(0.18);
  const lastTelemetryRef = useRef(0);
  const fpsAccumRef = useRef({ frames: 0, time: 0, fps: 60 });

  useEffect(() => {
    // Establish dramatic approach angle from the tensor universe
    camera.position.set(11.5, 11.5, 36.5);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }, [camera]);

  useEffect(() => {
    if (!flight || !controlsRef.current) return;
    const ctrl = controlsRef.current;
    if (flightTweenRef.current) flightTweenRef.current.kill();

    const dur = flight.duration ?? 1.25;
    const tl = gsap.timeline();
    tl.to(
      camera.position,
      {
        x: flight.position[0],
        y: flight.position[1],
        z: flight.position[2],
        duration: dur,
        ease: 'power3.inOut',
      },
      0
    );
    tl.to(
      ctrl.target,
      {
        x: flight.target[0],
        y: flight.target[1],
        z: flight.target[2],
        duration: dur,
        ease: 'power3.inOut',
        onUpdate: () => ctrl.update(),
      },
      0
    );
    flightTweenRef.current = tl;
  }, [flight, camera]);

  useEffect(() => {
    if (lastCancelTokenRef.current === cancelFlightToken) return;
    lastCancelTokenRef.current = cancelFlightToken;
    flightTweenRef.current?.kill();
    flightTweenRef.current = null;
  }, [cancelFlightToken]);

  useEffect(
    () => () => {
      flightTweenRef.current?.kill();
    },
    []
  );

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.05);
    const f = fpsAccumRef.current;
    f.frames += 1;
    f.time += dt;
    if (f.time >= 0.45) {
      f.fps = Math.round(f.frames / f.time);
      f.frames = 0;
      f.time = 0;
    }

    const distToCenter = camera.position.length();
    const targetApproach =
      config.approachMode === 'manual' ? config.manualApproach : distanceToApproach(distToCenter);

    smoothApproachRef.current += (targetApproach - smoothApproachRef.current) * (1 - Math.exp(-dt * 8.5));
    const nextBlend = evaluateTransitionState(smoothApproachRef.current, config);
    blendRef.current = nextBlend;

    const now = state.clock.elapsedTime;
    if (now - lastTelemetryRef.current < 0.1) return;
    lastTelemetryRef.current = now;

    const ctrl = controlsRef.current;
    const tgt = ctrl ? ctrl.target : new THREE.Vector3(0, 0, 0);
    const offset = camera.position.clone().sub(tgt);
    const distance = offset.length();
    const yawDeg = ((Math.atan2(offset.x, offset.z) * 180) / Math.PI + 360) % 360;
    const horiz = Math.sqrt(offset.x * offset.x + offset.z * offset.z);
    const pitchDeg = (Math.atan2(offset.y, horiz) * 180) / Math.PI;

    onTelemetry({
      distance,
      yawDeg,
      pitchDeg,
      fps: f.fps,
      approach: nextBlend.approach,
      regimeIndex: nextBlend.regimeIndex,
      regimeLabel: nextBlend.regimeLabel,
    });
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.07}
      rotateSpeed={0.68}
      zoomSpeed={0.9}
      panSpeed={0.75}
      minDistance={4.8}
      maxDistance={86}
    />
  );
};

// ============================================================================
// 6. MAIN EXPORTED PLANETARY CANVAS SCENE
// ============================================================================
export const MlpPlanetScene: React.FC<MlpPlanetSceneProps> = ({
  snapshot,
  config,
  showLandmarkPins,
  showGlimmer = false,
  hideTooltips = false,
  animationRate = 1,
  cancelFlightToken = 0,
  cameraFlight,
  selectedTileIndex,
  onSelectElement,
  onSwitchBlock,
  onTelemetry,
  onCaptureBridgeReady,
}) => {
  const theme = PLANETARY_THEMES[config.shaderTheme];
  const blendRef = useRef<TransitionBlendState>(
    evaluateTransitionState(ALTITUDE_STOPS[0].targetApproach, config)
  );

  const handleCreated = useCallback(
    ({ gl }: { gl: THREE.WebGLRenderer }) => {
      gl.setClearColor(new THREE.Color(theme.bgDeep), 1);
      gl.toneMapping = THREE.ACESFilmicToneMapping;
      gl.toneMappingExposure = 1.08;
    },
    [theme.bgDeep]
  );

  return (
    <div className="atlas-canvas-wrap">
      <Canvas
        dpr={[1, 2]}
        camera={{ fov: 44, near: 0.15, far: 380, position: [11.5, 11.5, 36.5] }}
        gl={{
          antialias: true,
          powerPreference: 'high-performance',
          alpha: false,
          preserveDrawingBuffer: true,
        }}
        onCreated={handleCreated}
      >
        <color attach="background" args={[theme.bgDeep]} />
        <ambientLight intensity={0.42} />
        <directionalLight position={[20, 26, 18]} intensity={1.35} color="#eef6ff" />
        <pointLight position={[-18, -10, -16]} intensity={0.7} color="#58b8ff" />

        <CosmicBackdrop config={config} blendRef={blendRef} animationRate={animationRate} />

        <TensorUniverseSystem
          snapshot={snapshot}
          config={config}
          showLandmarkPins={showLandmarkPins}
          animationRate={animationRate}
          blendRef={blendRef}
          onSwitchBlock={onSwitchBlock}
          onSelectElement={onSelectElement}
        />

        <MlpPlanetCoreSystem
          snapshot={snapshot}
          config={config}
          showLandmarkPins={showLandmarkPins}
          showGlimmer={showGlimmer}
          hideTooltips={hideTooltips}
          animationRate={animationRate}
          selectedTileIndex={selectedTileIndex}
          blendRef={blendRef}
          onSelectElement={onSelectElement}
        />

        <PlanetCameraRig
          config={config}
          flight={cameraFlight}
          cancelFlightToken={cancelFlightToken}
          blendRef={blendRef}
          onTelemetry={onTelemetry}
        />
        {onCaptureBridgeReady && <PlanetaryCaptureBridgeNode onReady={onCaptureBridgeReady} />}
      </Canvas>
    </div>
  );
};
