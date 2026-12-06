import type { MlpComputationSnapshot, SignalBasis } from './mlpComputation';

export type SpatialTopology = 'concentric-shells' | 'bipolar-axis' | 'helical-astrolabe';
export type NeuronArrangement = 'functional-affinity' | 'index-canonical';
export type FilamentStyle = 'geodesic-arc' | 'crystalline-chord' | 'orbital-stream';
export type PlanetaryShaderTheme = 'celestial-plasma' | 'thermal-forge' | 'spectral-glass';
export type TransitionCurve = 'smooth-organic' | 'staged-orbital' | 'elastic-bloom';
export type AltitudeStopId = 'universe' | 'orbit' | 'mantle' | 'core';

export interface PlanetaryVisualConfig {
  presetId: string;
  spatialTopology: SpatialTopology;
  neuronArrangement: NeuronArrangement;
  filamentStyle: FilamentStyle;
  shaderTheme: PlanetaryShaderTheme;
  transitionCurve: TransitionCurve;
  signalBasis: SignalBasis;
  shellExpansion: number;
  relevanceThreshold: number;
  motionScale: number;
  approachMode: 'camera' | 'manual';
  manualApproach: number;
}

export interface PlanetaryVisualPreset {
  id: string;
  label: string;
  tagline: string;
  config: Omit<PlanetaryVisualConfig, 'approachMode' | 'manualApproach'>;
}

export const PLANETARY_VISUAL_PRESETS: readonly PlanetaryVisualPreset[] = [
  {
    id: 'celestial-atlas',
    label: 'Celestial Atlas',
    tagline: 'Concentric planetary shells · functional continents · glowing geodesic arcs',
    config: {
      presetId: 'celestial-atlas',
      spatialTopology: 'concentric-shells',
      neuronArrangement: 'functional-affinity',
      filamentStyle: 'geodesic-arc',
      shaderTheme: 'celestial-plasma',
      transitionCurve: 'smooth-organic',
      signalBasis: 'activation-flow',
      shellExpansion: 1.12,
      relevanceThreshold: 0.32,
      motionScale: 1.0,
    },
  },
  {
    id: 'bipolar-conduit',
    label: 'Bipolar Conduit',
    tagline: 'Polar intake → equatorial 64-GELU belt → south exhaust · helical orbital streams',
    config: {
      presetId: 'bipolar-conduit',
      spatialTopology: 'bipolar-axis',
      neuronArrangement: 'functional-affinity',
      filamentStyle: 'orbital-stream',
      shaderTheme: 'celestial-plasma',
      transitionCurve: 'staged-orbital',
      signalBasis: 'activation-flow',
      shellExpansion: 1.24,
      relevanceThreshold: 0.28,
      motionScale: 1.2,
    },
  },
  {
    id: 'thermal-forge',
    label: 'Thermal Forge',
    tagline: 'Obsidian crust cracking open into molten amber & crimson GELU magma pathways',
    config: {
      presetId: 'thermal-forge',
      spatialTopology: 'concentric-shells',
      neuronArrangement: 'functional-affinity',
      filamentStyle: 'geodesic-arc',
      shaderTheme: 'thermal-forge',
      transitionCurve: 'elastic-bloom',
      signalBasis: 'temporal-delta',
      shellExpansion: 1.18,
      relevanceThreshold: 0.26,
      motionScale: 0.95,
    },
  },
  {
    id: 'spectral-astrolabe',
    label: 'Spectral Astrolabe',
    tagline: 'Nested Fibonacci helices · index-canonical order · crystalline optical chords',
    config: {
      presetId: 'spectral-astrolabe',
      spatialTopology: 'helical-astrolabe',
      neuronArrangement: 'index-canonical',
      filamentStyle: 'crystalline-chord',
      shaderTheme: 'spectral-glass',
      transitionCurve: 'staged-orbital',
      signalBasis: 'weight-coupling',
      shellExpansion: 1.15,
      relevanceThreshold: 0.34,
      motionScale: 0.8,
    },
  },
];

export const DEFAULT_PLANETARY_CONFIG: PlanetaryVisualConfig = {
  ...PLANETARY_VISUAL_PRESETS[0].config,
  approachMode: 'camera',
  manualApproach: 0.32,
};

export interface AltitudeStop {
  id: AltitudeStopId;
  label: string;
  shortDesc: string;
  targetApproach: number;
  cameraPosition: [number, number, number];
  cameraTarget: [number, number, number];
}

export type PlanetaryCaptureShotId = AltitudeStopId | 'highways' | 'weight-crystal' | 'glimmer';

export interface PlanetaryCaptureShot {
  id: PlanetaryCaptureShotId;
  label: string;
  shortDesc: string;
  cameraPosition: [number, number, number];
  cameraTarget: [number, number, number];
}

export const ALTITUDE_STOPS: readonly AltitudeStop[] = [
  {
    id: 'universe',
    label: 'Universe',
    shortDesc: 'Surrounding tensor cosmos & planetary silhouette',
    targetApproach: 0.04,
    cameraPosition: [14, 15, 48],
    cameraTarget: [0, 0, 0],
  },
  {
    id: 'orbit',
    label: 'Atmosphere',
    shortDesc: 'Atmospheric entry & tectonic crust dissolution',
    targetApproach: 0.38,
    cameraPosition: [9.5, 8.5, 25.5],
    cameraTarget: [0, 0, 0],
  },
  {
    id: 'mantle',
    label: 'Mantle',
    shortDesc: 'Dimensional shells (32→64→32) & synaptic highways',
    targetApproach: 0.72,
    cameraPosition: [6.4, 5.0, 13.8],
    cameraTarget: [0, 0, 0],
  },
  {
    id: 'core',
    label: 'Core',
    shortDesc: 'Scalar weight crystals & deep GELU interior',
    targetApproach: 0.96,
    cameraPosition: [3.6, 2.4, 7.6],
    cameraTarget: [0, 0, 0],
  },
];

/** Repeatable reference compositions, reusing the same coordinates as the altitude flight rig. */
export const PLANETARY_CAPTURE_SHOTS: readonly PlanetaryCaptureShot[] = [
  ...ALTITUDE_STOPS,
  {
    id: 'highways',
    label: 'Synaptic highways',
    shortDesc: 'Mantle-scale view of the existing 4,096 synaptic filaments',
    cameraPosition: [10.2, 7.4, 16.0],
    cameraTarget: [0, 0, 0],
  },
  {
    id: 'weight-crystal',
    label: 'Weight crystal',
    shortDesc: 'Core view with one existing scalar connection highlighted',
    cameraPosition: [4.0, 2.8, 7.8],
    cameraTarget: [0, 0, 0],
  },
  {
    id: 'glimmer',
    label: 'Glimmer',
    shortDesc: 'Close planetary portrait of the faceted companion',
    cameraPosition: [4.2, 9.2, 17.0],
    cameraTarget: [2.1, 7.1, 0.5],
  },
];

export interface PlanetaryThemePalette {
  bgDeep: string;
  bgHorizon: [number, number, number];
  crustDark: [number, number, number];
  crustMid: [number, number, number];
  crustHot: [number, number, number];
  crustDissolveEdge: [number, number, number];
  atmosphereInner: [number, number, number];
  atmosphereOuter: [number, number, number];
  posColor: [number, number, number];
  negColor: [number, number, number];
  flipColor: [number, number, number];
  dormantColor: [number, number, number];
  ringColor: string;
  coreColorA: [number, number, number];
  coreColorB: [number, number, number];
}

export const PLANETARY_THEMES: Record<PlanetaryShaderTheme, PlanetaryThemePalette> = {
  'celestial-plasma': {
    bgDeep: '#04070f',
    bgHorizon: [0.05, 0.11, 0.22],
    crustDark: [0.035, 0.068, 0.14],
    crustMid: [0.08, 0.27, 0.44],
    crustHot: [0.98, 0.76, 0.26],
    crustDissolveEdge: [0.28, 0.94, 1.0],
    atmosphereInner: [0.16, 0.72, 1.0],
    atmosphereOuter: [0.24, 0.34, 0.96],
    posColor: [1.0, 0.78, 0.26],
    negColor: [0.14, 0.88, 1.0],
    flipColor: [1.0, 0.24, 0.82],
    dormantColor: [0.12, 0.18, 0.32],
    ringColor: '#3a7cb8',
    coreColorA: [0.22, 0.88, 1.0],
    coreColorB: [1.0, 0.76, 0.28],
  },
  'thermal-forge': {
    bgDeep: '#070507',
    bgHorizon: [0.16, 0.06, 0.08],
    crustDark: [0.06, 0.05, 0.065],
    crustMid: [0.28, 0.11, 0.12],
    crustHot: [1.0, 0.56, 0.14],
    crustDissolveEdge: [1.0, 0.74, 0.24],
    atmosphereInner: [1.0, 0.44, 0.16],
    atmosphereOuter: [0.72, 0.14, 0.28],
    posColor: [1.0, 0.72, 0.20],
    negColor: [0.98, 0.26, 0.38],
    flipColor: [1.0, 0.92, 0.52],
    dormantColor: [0.20, 0.12, 0.14],
    ringColor: '#a85a32',
    coreColorA: [1.0, 0.34, 0.12],
    coreColorB: [1.0, 0.90, 0.45],
  },
  'spectral-glass': {
    bgDeep: '#04090c',
    bgHorizon: [0.04, 0.14, 0.15],
    crustDark: [0.04, 0.10, 0.12],
    crustMid: [0.08, 0.34, 0.36],
    crustHot: [0.46, 1.0, 0.74],
    crustDissolveEdge: [0.58, 1.0, 0.86],
    atmosphereInner: [0.24, 0.94, 0.78],
    atmosphereOuter: [0.14, 0.46, 0.74],
    posColor: [0.36, 1.0, 0.68],
    negColor: [0.34, 0.78, 1.0],
    flipColor: [0.84, 0.42, 1.0],
    dormantColor: [0.12, 0.22, 0.26],
    ringColor: '#2e8f7c',
    coreColorA: [0.26, 0.98, 0.76],
    coreColorB: [0.48, 0.78, 1.0],
  },
};

export interface TransitionBlendState {
  /** Normalized approach progress [0..1]: 0 = tensor universe, 1 = deep core */
  approach: number;
  regimeIndex: 0 | 1 | 2 | 3;
  regimeLabel: string;
  /** Photosphere dissolve amount [0..1]: 0 = intact planet, 1 = fully opened */
  crustDissolve: number;
  /** Photosphere opacity multiplier [0..1] */
  crustOpacity: number;
  /** Volumetric atmosphere glow [0..1.4] */
  atmosphereIntensity: number;
  /** Distant tensor universe visibility [0.15..1] */
  universeOpacity: number;
  /** Dimensional astrolabe ring opacity */
  ringOpacity: number;
  /** Internal dimensional shell reveal [0..1] */
  shellReveal: number;
  /** Effective radial shell expansion factor */
  radialScale: number;
  /** Synaptic filament reveal opacity [0..1] */
  filamentReveal: number;
  /** Active relevance cutoff [0..1] (starts strict, opens continuously toward config.relevanceThreshold) */
  effectiveRelevanceCutoff: number;
  /** Micro-scale scalar weight crystal reveal [0..1] */
  weightCrystalReveal: number;
  /** Central residual singularity brightness */
  coreIntensity: number;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-5, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/** Map camera distance from origin to continuous approach progress [0..1] */
export function distanceToApproach(distance: number): number {
  const farDist = 52.0;
  const nearDist = 7.4;
  // Logarithmic mapping feels perceptually uniform during orbital zoom-in
  const logFar = Math.log(farDist);
  const logNear = Math.log(nearDist);
  const logCur = Math.log(Math.max(nearDist, Math.min(farDist, distance)));
  return clamp01((logFar - logCur) / (logFar - logNear));
}

function shapeCurve(t: number, curve: TransitionCurve): number {
  const x = clamp01(t);
  if (curve === 'staged-orbital') {
    // Steeper S-curve plateaus around each stratum while remaining C1 continuous
    const s = x * x * (3 - 2 * x);
    return s * s * (3 - 2 * s);
  }
  if (curve === 'elastic-bloom') {
    // Expressive gentle overshoot in radial bloom
    return x < 0.5
      ? 2 * x * x
      : 1 - Math.pow(-2 * x + 2, 2.2) * 0.5;
  }
  return x * x * (3 - 2 * x);
}

/**
 * Pure transfer function mapping approach depth p in [0..1] and independent visual config
 * into continuous, overlapping visual transition weights across all four LOD strata.
 */
export function evaluateTransitionState(
  rawApproach: number,
  config: PlanetaryVisualConfig
): TransitionBlendState {
  const p = clamp01(rawApproach);
  const c = config.transitionCurve;

  const crustDissolve = shapeCurve(smoothstep(0.14, 0.62, p), c);
  const crustOpacity = 1.0 - smoothstep(0.46, 0.70, p);

  // Atmosphere surges softly during entry (p ~ 0.30) then subsides into an ambient rim
  const entrySurge = Math.exp(-Math.pow((p - 0.30) / 0.18, 2)) * 0.45;
  const atmosphereIntensity = (1.0 - smoothstep(0.48, 0.86, p) * 0.72) + entrySurge;

  const universeOpacity = 1.0 - smoothstep(0.18, 0.78, p) * 0.78;
  const ringOpacity = 0.25 + smoothstep(0.08, 0.38, p) * 0.55 - smoothstep(0.75, 1.0, p) * 0.35;

  const shellReveal = shapeCurve(smoothstep(0.16, 0.54, p), c);
  const bloomFactor =
    c === 'elastic-bloom'
      ? Math.sin(smoothstep(0.20, 0.80, p) * Math.PI) * 0.14
      : 0;
  const radialScale =
    (0.76 + shapeCurve(smoothstep(0.12, 0.85, p), c) * 0.34 + bloomFactor) *
    config.shellExpansion;

  const filamentReveal = shapeCurve(smoothstep(0.32, 0.72, p), c);

  // Progressive computational-relevance disclosure:
  // Top superhighways ignite first; deeper approach continuously lowers cutoff to user threshold
  const progressiveOpen = shapeCurve(smoothstep(0.34, 0.90, p), c);
  const startCutoff = Math.max(config.relevanceThreshold + 0.34, 0.74);
  const effectiveRelevanceCutoff =
    startCutoff + (config.relevanceThreshold - startCutoff) * progressiveOpen;

  const weightCrystalReveal = shapeCurve(smoothstep(0.64, 0.96, p), c);
  const coreIntensity = 0.35 + smoothstep(0.22, 0.88, p) * 0.85;

  let regimeIndex: 0 | 1 | 2 | 3 = 0;
  let regimeLabel = 'I · TENSOR UNIVERSE';
  if (p >= 0.74) {
    regimeIndex = 3;
    regimeLabel = 'IV · SCALAR SYNAPSE CORE';
  } else if (p >= 0.46) {
    regimeIndex = 2;
    regimeLabel = 'III · COMPUTATIONAL TOPOLOGY';
  } else if (p >= 0.20) {
    regimeIndex = 1;
    regimeLabel = 'II · DIMENSIONAL STRATA';
  }

  return {
    approach: p,
    regimeIndex,
    regimeLabel,
    crustDissolve,
    crustOpacity,
    atmosphereIntensity,
    universeOpacity,
    ringOpacity,
    shellReveal,
    radialScale,
    filamentReveal,
    effectiveRelevanceCutoff,
    weightCrystalReveal,
    coreIntensity,
  };
}

export interface MlpNodeSpatialLayout {
  /** 32 * 3 positions */
  inputPos: Float32Array;
  /** 64 * 3 positions */
  hiddenPos: Float32Array;
  /** 32 * 3 positions */
  outputPos: Float32Array;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

function fibonacciSpherePoint(
  rank: number,
  total: number,
  radius: number,
  angleOffset = 0
): [number, number, number] {
  const y = 1 - ((rank + 0.5) / total) * 2; // +1 to -1
  const rAtY = Math.sqrt(Math.max(0, 1 - y * y));
  const theta = GOLDEN_ANGLE * rank + angleOffset;
  return [Math.cos(theta) * rAtY * radius, y * radius, Math.sin(theta) * rAtY * radius];
}

/**
 * Pure spatial geometry generator: maps the 32 input channels, 64 hidden neurons, and 32 output
 * channels into 3D space according to the user's independently chosen topology and ordering.
 */
export function computeNodeLayoutPositions(
  snapshot: MlpComputationSnapshot,
  topology: SpatialTopology,
  arrangement: NeuronArrangement,
  radialScale: number
): MlpNodeSpatialLayout {
  const nIn = snapshot.inputDim;
  const nHid = snapshot.hiddenDim;
  const nOut = snapshot.outputDim;

  const inputPos = new Float32Array(nIn * 3);
  const hiddenPos = new Float32Array(nHid * 3);
  const outputPos = new Float32Array(nOut * 3);

  const rIn = 5.15 * radialScale;
  const rHid = 3.35 * radialScale;
  const rOut = 1.72 * radialScale;

  if (topology === 'concentric-shells') {
    for (let i = 0; i < nIn; i++) {
      const node = snapshot.inputNodes[i];
      let px: number, py: number, pz: number;
      if (arrangement === 'functional-affinity') {
        const phi = node.affinityAngle;
        const elev = Math.max(-1.12, Math.min(1.12, node.affinityElevation * 1.15));
        const cr = Math.cos(elev) * rIn;
        px = Math.cos(phi) * cr;
        py = Math.sin(elev) * rIn;
        pz = Math.sin(phi) * cr;
      } else {
        [px, py, pz] = fibonacciSpherePoint(i, nIn, rIn, 0.2);
      }
      inputPos[i * 3] = px;
      inputPos[i * 3 + 1] = py;
      inputPos[i * 3 + 2] = pz;
    }

    for (let k = 0; k < nHid; k++) {
      const node = snapshot.hiddenNodes[k];
      let px: number, py: number, pz: number;
      if (arrangement === 'functional-affinity') {
        // Blend affinity angle with gentle latitude bands by firing/elevation so continents stay well-spaced
        const rank = node.affinityOrder;
        const latT = ((rank % 5) - 2) * 0.24 + node.affinityElevation * 0.55;
        const elev = Math.max(-1.18, Math.min(1.18, latT));
        const phi = node.affinityAngle;
        const cr = Math.cos(elev) * rHid;
        px = Math.cos(phi) * cr;
        py = Math.sin(elev) * rHid;
        pz = Math.sin(phi) * cr;
      } else {
        [px, py, pz] = fibonacciSpherePoint(k, nHid, rHid, 0.8);
      }
      hiddenPos[k * 3] = px;
      hiddenPos[k * 3 + 1] = py;
      hiddenPos[k * 3 + 2] = pz;
    }

    for (let j = 0; j < nOut; j++) {
      const node = snapshot.outputNodes[j];
      let px: number, py: number, pz: number;
      if (arrangement === 'functional-affinity') {
        const phi = node.affinityAngle;
        const elev = Math.max(-1.12, Math.min(1.12, node.affinityElevation * 1.1));
        const cr = Math.cos(elev) * rOut;
        px = Math.cos(phi) * cr;
        py = Math.sin(elev) * rOut;
        pz = Math.sin(phi) * cr;
      } else {
        [px, py, pz] = fibonacciSpherePoint(j, nOut, rOut, 1.5);
      }
      outputPos[j * 3] = px;
      outputPos[j * 3 + 1] = py;
      outputPos[j * 3 + 2] = pz;
    }
  } else if (topology === 'bipolar-axis') {
    // North intake dome (Input 32) -> Equatorial toroidal belt (Hidden 64) -> South exhaust dome (Output 32)
    for (let i = 0; i < nIn; i++) {
      const node = snapshot.inputNodes[i];
      const rank = arrangement === 'functional-affinity' ? node.affinityOrder : i;
      const ring = rank < 12 ? 0 : 1;
      const ringCount = ring === 0 ? 12 : nIn - 12;
      const idxInRing = ring === 0 ? rank : rank - 12;
      const angle =
        arrangement === 'functional-affinity'
          ? node.affinityAngle
          : (idxInRing / ringCount) * Math.PI * 2;
      const rRing = (ring === 0 ? 1.85 : 3.25) * radialScale;
      const y = (ring === 0 ? 4.45 : 3.45) * radialScale;
      inputPos[i * 3] = Math.cos(angle) * rRing;
      inputPos[i * 3 + 1] = y;
      inputPos[i * 3 + 2] = Math.sin(angle) * rRing;
    }

    for (let k = 0; k < nHid; k++) {
      const node = snapshot.hiddenNodes[k];
      const rank = arrangement === 'functional-affinity' ? node.affinityOrder : k;
      const tier = rank % 2; // staggered double equatorial belt
      const angle =
        arrangement === 'functional-affinity'
          ? node.affinityAngle
          : (rank / nHid) * Math.PI * 2;
      const rMajor = (tier === 0 ? 4.45 : 3.70) * radialScale;
      const y = (tier === 0 ? 0.58 : -0.58) * radialScale + node.affinityElevation * 0.35 * radialScale;
      hiddenPos[k * 3] = Math.cos(angle) * rMajor;
      hiddenPos[k * 3 + 1] = y;
      hiddenPos[k * 3 + 2] = Math.sin(angle) * rMajor;
    }

    for (let j = 0; j < nOut; j++) {
      const node = snapshot.outputNodes[j];
      const rank = arrangement === 'functional-affinity' ? node.affinityOrder : j;
      const ring = rank < 12 ? 0 : 1;
      const ringCount = ring === 0 ? 12 : nOut - 12;
      const idxInRing = ring === 0 ? rank : rank - 12;
      const angle =
        arrangement === 'functional-affinity'
          ? node.affinityAngle
          : (idxInRing / ringCount) * Math.PI * 2;
      const rRing = (ring === 0 ? 1.85 : 3.25) * radialScale;
      const y = (ring === 0 ? -4.45 : -3.45) * radialScale;
      outputPos[j * 3] = Math.cos(angle) * rRing;
      outputPos[j * 3 + 1] = y;
      outputPos[j * 3 + 2] = Math.sin(angle) * rRing;
    }
  } else {
    // 'helical-astrolabe': Three nested counter-turning astronomical helices
    for (let i = 0; i < nIn; i++) {
      const rank = arrangement === 'functional-affinity' ? snapshot.inputNodes[i].affinityOrder : i;
      const t = (rank + 0.5) / nIn;
      const theta = t * Math.PI * 4.0;
      const y = (t - 0.5) * 7.4 * radialScale;
      const rad = (4.65 - Math.abs(t - 0.5) * 1.6) * radialScale;
      inputPos[i * 3] = Math.cos(theta) * rad;
      inputPos[i * 3 + 1] = y;
      inputPos[i * 3 + 2] = Math.sin(theta) * rad;
    }

    for (let k = 0; k < nHid; k++) {
      const rank = arrangement === 'functional-affinity' ? snapshot.hiddenNodes[k].affinityOrder : k;
      const strand = rank % 2;
      const t = (Math.floor(rank / 2) + 0.5) / (nHid / 2);
      const theta = -t * Math.PI * 6.0 + strand * Math.PI;
      const y = (t - 0.5) * 6.4 * radialScale;
      const rad = (3.15 - Math.abs(t - 0.5) * 0.85) * radialScale;
      hiddenPos[k * 3] = Math.cos(theta) * rad;
      hiddenPos[k * 3 + 1] = y;
      hiddenPos[k * 3 + 2] = Math.sin(theta) * rad;
    }

    for (let j = 0; j < nOut; j++) {
      const rank = arrangement === 'functional-affinity' ? snapshot.outputNodes[j].affinityOrder : j;
      const t = (rank + 0.5) / nOut;
      const theta = t * Math.PI * 4.0 + Math.PI * 0.5;
      const y = (0.5 - t) * 5.2 * radialScale;
      const rad = (1.65 - Math.abs(t - 0.5) * 0.45) * radialScale;
      outputPos[j * 3] = Math.cos(theta) * rad;
      outputPos[j * 3 + 1] = y;
      outputPos[j * 3 + 2] = Math.sin(theta) * rad;
    }
  }

  return { inputPos, hiddenPos, outputPos };
}
