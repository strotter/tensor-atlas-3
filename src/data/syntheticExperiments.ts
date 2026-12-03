import { boundedNormal, fnv1a32, hash4, hashSign, mix32, u32ToOpen01 } from './prng';
import {
  ARITHMETIC_MODEL_CONFIG,
  MaterializedCheckpointProvider,
  TWO_BLOCK_CATALOG,
} from './materializedProvider';
import { analyzeTemporalPair } from './temporalAnalysis';
import type {
  ExperimentId,
  SyntheticExperimentSpec,
  TemporalCheckpointPair,
} from './types';

const BASE_SEED = 0x2026a71a;

export interface TrainingPhasePreset {
  id: string;
  label: string;
  stepA: number;
  stepB: number;
  summary: string;
}

export const TRAINING_PHASE_PRESETS: readonly TrainingPhasePreset[] = [
  {
    id: 'warmup',
    label: '0→400 Warmup',
    stepA: 0,
    stepB: 400,
    summary: 'Embedding & position crystallization + early distributed warmup',
  },
  {
    id: 'attn',
    label: '400→1200 Attn',
    stepA: 400,
    stepB: 1200,
    summary: 'Attention head specialization, diagonal motifs & sign-flipping reorganization',
  },
  {
    id: 'grok',
    label: '1200→2200 Grok',
    stepA: 1200,
    stepB: 2200,
    summary: 'Coherent MLP neuron clusters, sparse large consolidations & LN gain growth',
  },
  {
    id: 'anneal',
    label: '2200→3000 Anneal',
    stepA: 2200,
    stepB: 3000,
    summary: 'Fine-grained late annealing with small distributed refinements',
  },
  {
    id: 'full',
    label: '0→3000 Full Run',
    stepA: 0,
    stepB: 3000,
    summary: 'Total accumulated evolution from initialization to converged checkpoint',
  },
];

export const SYNTHETIC_EXPERIMENTS: readonly SyntheticExperimentSpec[] = [
  {
    id: 'training-sequence',
    name: '301-Step Training Trajectory',
    shortLabel: 'trajectory',
    tagline: 'Synthetic 301-checkpoint run (steps 0..3000) · pick any A → B pair',
    description:
      'Representative arithmetic-motif transformer evolution across 301 checkpoints (stride 10): warmup, attention circuit formation, MLP grokking, and late annealing.',
    expectedSignature:
      'Mixed coherent motifs, head specialization, cross-tensor energy shifts & phase transitions',
    recommendedShade: 'delta-flow',
    supportsStepSelection: true,
    defaultStepA: 400,
    defaultStepB: 1600,
    labelA: 'step 400',
    labelB: 'step 1600',
  },
  {
    id: 'uniform-shift',
    name: 'Uniform Positive & Negative Shift',
    shortLabel: 'uniform ±',
    tagline: 'Block 0 rises uniformly (+Δ) · Block 1 falls uniformly (−Δ)',
    description:
      'Pure constant shifts per tensor: Block 0 attention (+0.11) & MLP (+0.055), Block 1 attention (−0.11) & MLP (−0.055), embeddings (+0.03), norms unchanged.',
    expectedSignature:
      'Clean bipolar separation (amber +Δ vs cyan −Δ), coherence ≈ 1.0, clear cross-tensor step heights',
    recommendedShade: 'delta-flow',
    defaultStepA: 0,
    defaultStepB: 100,
    labelA: 'A (base)',
    labelB: 'B (uniform ±)',
  },
  {
    id: 'localized-patch',
    name: 'Localized Perturbations',
    shortLabel: 'localized',
    tagline: 'Isolated head quadrants, MLP neuron island & token band against quiet background',
    description:
      'Compact spatial regions update sharply (B0.q Head 0 +, B0.k Head 1 −, B1.mlp0 16×12 patch +, B1.mlp2 matching cols −, token rows 8..13 +) while >85% remains Δ=0.',
    expectedSignature:
      'Crisp rectangular/Gaussian islands rising sharply from calm unchanged regions',
    recommendedShade: 'delta-flow',
    defaultStepA: 100,
    defaultStepB: 200,
    labelA: 'A (base)',
    labelB: 'B (patched)',
  },
  {
    id: 'sign-reversals',
    name: 'Sign Reversals & Zero-Crossings',
    shortLabel: 'sign-flip',
    tagline: 'Polarity inversions (+ → − and − → +) contrasted against same-sign scaling',
    description:
      'Head 1 of B0.v & B0.o and banded regions of B1.mlp0 invert polarity across zero, while B0.mlp0 scales in magnitude without flipping sign.',
    expectedSignature:
      'Magenta/violet zero-crossing beacons & mid-scrub flash waves at α = t₀ vs steady same-sign scaling',
    recommendedShade: 'sign-crossing',
    defaultStepA: 200,
    defaultStepB: 400,
    labelA: 'A (pre-flip)',
    labelB: 'B (inverted)',
  },
  {
    id: 'sparse-spikes',
    name: 'Sparse Large-Magnitude Updates',
    shortLabel: 'sparse',
    tagline: '~1% needle spikes (|Δ| 0.32–0.92) scattered over 99% unchanged weights',
    description:
      'Rare, dramatic single-element updates in B0.o, B1.mlp0, B1.mlp2, and 3 LayerNorm channels while almost every neighboring element stays completely static.',
    expectedSignature:
      'Isolated towering spikes, near-zero local coherence, stark contrast against quiet matrix bed',
    recommendedShade: 'coherence-field',
    defaultStepA: 500,
    defaultStepB: 510,
    labelA: 'A (calm)',
    labelB: 'B (+spikes)',
  },
  {
    id: 'distributed-drift',
    name: 'Distributed Small-Magnitude Updates',
    shortLabel: 'distributed',
    tagline: 'All 19.7k elements drift softly (σ ≈ 0.004–0.011) with low spatial coherence',
    description:
      'Dense, low-amplitude isotropic updates everywhere: Block 1 drifts 2.3× stronger than Block 0, MLP slightly stronger than attention, embeddings gentlest.',
    expectedSignature:
      'Soft fine-grained shimmer everywhere, low coherence (<0.25), clear Block 1 > Block 0 energy gradient',
    recommendedShade: 'tensor-energy',
    defaultStepA: 2400,
    defaultStepB: 2500,
    labelA: 'A (t)',
    labelB: 'B (t+drift)',
  },
  {
    id: 'coherent-patterns',
    name: 'Spatially Coherent Patterns vs. Noise',
    shortLabel: 'coherent',
    tagline: 'Diagonal head waves, neuron strips & radial ripples vs. incoherent control noise',
    description:
      'Structured collective changes: diagonal sinusoidal wave in B0.q/k, row strips in B0.mlp0, col strips in B0.mlp2, radial ripple in token, ramp in pos — vs incoherent equal-RMS noise in B1.v.',
    expectedSignature:
      'High-coherence jade/gold flowing ribbons in B0 & embeddings vs granular red/matte noise in B1.v',
    recommendedShade: 'coherence-field',
    defaultStepA: 800,
    defaultStepB: 1000,
    labelA: 'A (base)',
    labelB: 'B (patterned)',
  },
  {
    id: 'identical-null',
    name: 'Identical Checkpoint States (Δ = 0)',
    shortLabel: 'identical',
    tagline: 'Exact null-change control: State B === State A bit-for-bit',
    description:
      'Zero difference across all 37 tensors. Evaluates visual honesty: temporal encodings must settle completely silent without false color or hallucinated motion.',
    expectedSignature:
      'Complete temporal stillness, flat zero-change plane in bipolar-Δ, zero sign flips & max|Δ| = 0',
    recommendedShade: 'delta-flow',
    defaultStepA: 1000,
    defaultStepB: 1000,
    labelA: 'A (step 1000)',
    labelB: 'B (identical)',
  },
];

export function getExperimentSpec(id: ExperimentId): SyntheticExperimentSpec {
  return SYNTHETIC_EXPERIMENTS.find((e) => e.id === id) ?? SYNTHETIC_EXPERIMENTS[0];
}

/**
 * Generates realistic synthetic validation/training loss for the 301-step trajectory (steps 0..3000)
 * matching an arithmetic grokking curve (plateau -> sharp drop around step 1200-1900 -> anneal).
 */
export function syntheticLossAtStep(step: number): number {
  const s = Math.max(0, Math.min(ARITHMETIC_MODEL_CONFIG.maxStep, step));
  const initialDrop = 1.65 * Math.exp(-s / 240);
  const grokDrop = 1.55 / (1 + Math.exp((s - 1420) / 185));
  const floor = 0.045 + 0.015 * Math.sin(s * 0.017) * Math.exp(-s / 1800);
  return Math.max(0.02, initialDrop + grokDrop + floor);
}

/**
 * Generates a realistic baseline parameter dictionary (like an early-to-mid trained 2-block transformer)
 * where weights have meaningful organic structure, attention head bands, and realistic LayerNorm gammas ~1.0.
 */
function buildBaseTensorMap(seed = BASE_SEED): Map<string, Float32Array> {
  const map = new Map<string, Float32Array>();

  for (const entry of TWO_BLOCK_CATALOG) {
    if (entry.tiedTo) continue;
    const [rows, cols] = entry.shape;
    const arr = new Float32Array(rows * cols);
    const tHash = fnv1a32(entry.id);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const z = boundedNormal(seed, tHash, r, c);
        const rn = rows > 1 ? r / (rows - 1) : 0;
        const cn = cols > 1 ? c / (cols - 1) : 0;
        let val = 0;

        if (entry.group === 'layernorm') {
          if (entry.isBias) {
            val = 0.025 * Math.sin(cn * Math.PI * 3 + entry.layerIndex) + z * 0.025;
          } else {
            val = 1.0 + 0.09 * Math.cos(cn * Math.PI * 2 + entry.layerIndex * 0.8) + z * 0.055;
          }
        } else if (entry.isBias) {
          val = 0.015 * Math.sin(cn * Math.PI * 4 + (tHash & 7)) + z * 0.02;
        } else if (entry.group === 'attention') {
          const headIdx = entry.component === 'o_proj' ? (c < 16 ? 0 : 1) : r < 16 ? 0 : 1;
          const phase = headIdx * 1.4 + entry.layerIndex * 0.7;
          const motif = Math.sin((rn * 6.5 + cn * 4.2) + phase) * 0.032;
          val = motif + z * entry.nominalStd * 0.85;
        } else if (entry.group === 'mlp') {
          const motif =
            Math.sin(rn * 7.5 + entry.layerIndex) * Math.cos(cn * 5.2 - entry.layerIndex) * 0.035;
          val = motif + z * entry.nominalStd * 0.85;
        } else {
          // token / position embeddings
          const freq =
            entry.component === 'position_embedding'
              ? Math.sin(rn * Math.PI * 2.5 + cn * Math.PI * 2) * 0.05
              : Math.cos(rn * Math.PI * 3 - cn * Math.PI * 2) * 0.04;
          val = freq + z * entry.nominalStd * 0.8;
        }

        arr[r * cols + c] = val;
      }
    }

    map.set(entry.id, arr);
  }

  // Tie output.weight directly to token.weight
  map.set('output.weight', map.get('token.weight')!);
  return map;
}

function cloneTensorMap(src: ReadonlyMap<string, Float32Array>): Map<string, Float32Array> {
  const dst = new Map<string, Float32Array>();
  for (const entry of TWO_BLOCK_CATALOG) {
    if (entry.tiedTo) continue;
    dst.set(entry.id, new Float32Array(src.get(entry.id)!));
  }
  dst.set('output.weight', dst.get('token.weight')!);
  return dst;
}

/**
 * Generates deterministic parameter state for any step ∈ {0, 10, 20, ..., 3000} of the 301-step run.
 * Evolves smoothly across four training regimes so any pair (stepA, stepB) exhibits rich, continuous
 * mathematical structure (attention motifs, sign flips during circuit reorganization, MLP grokking, annealing).
 */
function buildTrainingStepMap(step: number): Map<string, Float32Array> {
  const s = Math.max(0, Math.min(ARITHMETIC_MODEL_CONFIG.maxStep, Math.round(step / 10) * 10));
  const tau = s / ARITHMETIC_MODEL_CONFIG.maxStep; // [0..1]

  // Smooth phase activation envelopes across 0..3000
  const warmup = 1 - Math.exp(-s / 280); // rapid 0..500
  const attnPhase = 1 / (1 + Math.exp(-(s - 760) / 190)); // S-curve peaking 400..1200
  const grokPhase = 1 / (1 + Math.exp(-(s - 1580) / 210)); // S-curve peaking 1200..2200
  const annealPhase = 1 / (1 + Math.exp(-(s - 2450) / 180)); // gentle 2200..3000

  const map = new Map<string, Float32Array>();

  for (const entry of TWO_BLOCK_CATALOG) {
    if (entry.tiedTo) continue;
    const [rows, cols] = entry.shape;
    const arr = new Float32Array(rows * cols);
    const tHash = fnv1a32(entry.id);
    const l = entry.layerIndex;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        // Initial step-0 weight ~ N(0, 0.02) (matching lab/model.py _init)
        const zInit = boundedNormal(BASE_SEED ^ 0x1111, tHash, r, c);
        const zLate = boundedNormal(BASE_SEED ^ 0x9999, tHash, r, c);
        const zAnneal = boundedNormal(BASE_SEED ^ 0x5555, tHash, r, c);
        const rn = rows > 1 ? r / (rows - 1) : 0;
        const cn = cols > 1 ? c / (cols - 1) : 0;

        let w = 0;

        if (entry.group === 'layernorm') {
          if (entry.isBias) {
            w =
              warmup * 0.03 * Math.sin(cn * Math.PI * 3 + l) +
              grokPhase * 0.045 * Math.cos(cn * Math.PI * 5 - l * 1.2) +
              tau * zLate * 0.015;
          } else {
            // LayerNorm weight starts strictly at 1.0, grows selective channel gains during grokking
            const isKeyChannel = c === 5 || c === 14 || c === 23 || c === 29;
            const channelGain = isKeyChannel ? (l === 1 ? 0.42 : 0.24) * grokPhase : 0;
            w =
              1.0 +
              warmup * 0.06 * Math.sin(cn * Math.PI * 2 + l) +
              channelGain +
              tau * zLate * 0.035;
          }
        } else if (entry.id === 'token.weight') {
          // Periodic modular arithmetic Fourier motif crystallizing during warmup + grok
          const init = zInit * 0.022;
          const fourier =
            Math.cos(2 * Math.PI * (r * 3) / 32 + cn * Math.PI * 2) * 0.11 * warmup +
            Math.sin(2 * Math.PI * (r * 5) / 32 - cn * Math.PI * 3) * 0.085 * grokPhase;
          w = init + fourier + zLate * 0.035 * tau + zAnneal * 0.008 * annealPhase;
        } else if (entry.id === 'position.weight') {
          const init = zInit * 0.022;
          const posWave =
            Math.sin((r / 16) * Math.PI * 2 + cn * Math.PI * 1.5) * 0.12 * warmup +
            Math.cos((r / 16) * Math.PI * 4 - cn * Math.PI) * 0.06 * attnPhase;
          w = init + posWave + zLate * 0.025 * tau;
        } else if (entry.group === 'attention') {
          const init = entry.isBias ? 0 : zInit * 0.022;
          const isHead0 = entry.component === 'o_proj' ? c < 16 : r < 16;

          if (entry.isBias) {
            w =
              init +
              (isHead0 ? 0.04 : -0.035) * attnPhase * Math.sin(cn * Math.PI * 2 + l) +
              zAnneal * 0.008 * annealPhase;
          } else {
            // Head 0 develops sharp diagonal / low-rank wave during attnPhase
            const diagDist = Math.abs((r % 16) / 15 - (c % 16) / 15);
            const diagBand = Math.exp(-diagDist * diagDist * 14.0);
            const head0Signal =
              (diagBand - 0.35) * 0.19 * attnPhase * (entry.component === 'k_proj' ? -1 : 1);

            // Head 1 undergoes sign-reversing reorganization between warmup (pos) and attn/grok (neg/flipped)
            const head1Early = Math.sin(rn * 5.0 + cn * 4.0 + l) * 0.095 * warmup;
            const head1Reorg =
              -Math.sin(rn * 5.0 + cn * 4.0 + l) * 0.21 * attnPhase +
              Math.cos(rn * 8.0 - cn * 6.0) * 0.07 * grokPhase;

            const blockScale = l === 0 ? 1.0 : 1.12;
            const structured = (isHead0 ? head0Signal : head1Early + head1Reorg) * blockScale;

            w =
              init +
              structured +
              zLate * 0.03 * Math.sqrt(tau) +
              zAnneal * 0.01 * annealPhase;
          }
        } else {
          // MLP weights & biases: coherent neuron clusters emerge during grokPhase + sparse consolidations
          const init = entry.isBias ? 0 : zInit * 0.022;
          if (entry.isBias) {
            w =
              init +
              Math.sin(cn * Math.PI * 6 + l * 1.5) * 0.055 * grokPhase +
              zAnneal * 0.008 * annealPhase;
          } else {
            const neuronIdx = entry.component === 'mlp_in' ? r : c;
            const featIdx = entry.component === 'mlp_in' ? c : r;
            const inClusterA = neuronIdx >= 8 && neuronIdx < 24;
            const inClusterB = neuronIdx >= 38 && neuronIdx < 54;

            const clusterWaveA = inClusterA
              ? Math.sin((featIdx / 31) * Math.PI * 2 + l * 0.9) * 0.21 * grokPhase
              : 0;
            const clusterWaveB = inClusterB
              ? -Math.cos((featIdx / 31) * Math.PI * 3 - l * 0.7) * 0.18 * grokPhase
              : 0;

            // Early warmup drift that partially reverses when grokking consolidates
            const earlyDrift =
              Math.sin(rn * 4.5 - cn * 3.5 + l) * 0.075 * warmup * (1 - 0.65 * grokPhase);

            // Sparse high-magnitude feature consolidations in Block 1 MLP
            const h = hash4(BASE_SEED ^ 0xbeef, tHash, r, c);
            const isSparse = l === 1 && u32ToOpen01(h) < 0.012;
            const sparseBoost = isSparse ? hashSign(h) * 0.34 * grokPhase : 0;

            w =
              init +
              earlyDrift +
              clusterWaveA +
              clusterWaveB +
              sparseBoost +
              zLate * 0.032 * Math.sqrt(tau) +
              zAnneal * 0.011 * annealPhase;
          }
        }

        arr[r * cols + c] = w;
      }
    }

    map.set(entry.id, arr);
  }

  map.set('output.weight', map.get('token.weight')!);
  return map;
}

/**
 * Builds a complete TemporalCheckpointPair for any synthetic experiment ID (and optional step pair).
 */
export function buildSyntheticExperimentPair(
  experimentId: ExperimentId,
  options?: { stepA?: number; stepB?: number }
): TemporalCheckpointPair {
  const spec = getExperimentSpec(experimentId);
  const stepA = options?.stepA ?? spec.defaultStepA;
  const stepB = options?.stepB ?? spec.defaultStepB;

  if (experimentId === 'training-sequence') {
    const mapA = buildTrainingStepMap(stepA);
    const mapB = buildTrainingStepMap(stepB);
    const labelA = `step ${stepA}`;
    const labelB = `step ${stepB}`;
    const providerA = new MaterializedCheckpointProvider(mapA, { step: stepA, label: labelA });
    const providerB = new MaterializedCheckpointProvider(mapB, { step: stepB, label: labelB });
    return analyzeTemporalPair(providerA, providerB, {
      experimentId,
      experimentName: spec.name,
      stepA,
      stepB,
      labelA,
      labelB,
      expectedSignature: spec.expectedSignature,
    });
  }

  const mapA = buildBaseTensorMap(BASE_SEED);
  const mapB = cloneTensorMap(mapA);

  switch (experimentId) {
    case 'uniform-shift': {
      // Block 0 shifts uniformly POSITIVE; Block 1 shifts uniformly NEGATIVE; different magnitudes by group
      for (const entry of TWO_BLOCK_CATALOG) {
        if (entry.tiedTo) continue;
        const arrB = mapB.get(entry.id)!;
        let shift = 0;
        if (entry.layerIndex === -1) {
          shift = entry.id === 'token.weight' ? 0.03 : 0.045;
        } else if (entry.layerIndex === 0) {
          shift =
            entry.group === 'attention'
              ? entry.isBias
                ? 0.06
                : 0.115
              : entry.group === 'mlp'
                ? entry.isBias
                  ? 0.035
                  : 0.06
                : 0.025;
        } else if (entry.layerIndex === 1) {
          shift =
            entry.group === 'attention'
              ? entry.isBias
                ? -0.06
                : -0.115
              : entry.group === 'mlp'
                ? entry.isBias
                  ? -0.035
                  : -0.06
                : -0.025;
        } else {
          shift = 0;
        }
        for (let i = 0; i < arrB.length; i++) {
          arrB[i] += shift;
        }
      }
      break;
    }

    case 'localized-patch': {
      // 1) Head 0 quadrant of blocks.0.attn.q.weight (rows 0..15, cols 0..31) surges +
      const b0q = mapB.get('blocks.0.attn.q.weight')!;
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 32; c++) {
          const dr = (r - 7.5) / 6.2;
          const dc = (c - 15.5) / 12.0;
          const env = Math.exp(-0.5 * (dr * dr + dc * dc));
          b0q[r * 32 + c] += 0.28 * (0.28 + 0.72 * env);
        }
      }

      // 2) Head 1 quadrant of blocks.0.attn.k.weight (rows 16..31) drops −
      const b0k = mapB.get('blocks.0.attn.k.weight')!;
      for (let r = 16; r < 32; r++) {
        for (let c = 0; c < 32; c++) {
          const dr = (r - 23.5) / 6.0;
          const dc = (c - 15.5) / 11.5;
          const env = Math.exp(-0.5 * (dr * dr + dc * dc));
          b0k[r * 32 + c] -= 0.25 * (0.3 + 0.7 * env);
        }
      }

      // 3) Compact 16x14 neuron island in blocks.1.mlp.0.weight (+0.32)
      const b1m0 = mapB.get('blocks.1.mlp.0.weight')!;
      for (let r = 20; r < 36; r++) {
        for (let c = 8; c < 22; c++) {
          const dr = (r - 27.5) / 6.5;
          const dc = (c - 14.5) / 5.5;
          const env = Math.exp(-0.4 * (dr * dr + dc * dc));
          b1m0[r * 32 + c] += 0.32 * env;
        }
      }

      // 4) Matching outgoing neuron columns in blocks.1.mlp.2.weight (−0.24)
      const b1m2 = mapB.get('blocks.1.mlp.2.weight')!;
      for (let r = 6; r < 24; r++) {
        for (let c = 20; c < 36; c++) {
          const dr = (r - 14.5) / 7.5;
          const dc = (c - 27.5) / 6.5;
          const env = Math.exp(-0.4 * (dr * dr + dc * dc));
          b1m2[r * 64 + c] -= 0.24 * env;
        }
      }

      // 5) Token band rows 8..13 in token.weight (also updates tied output.weight!)
      const tok = mapB.get('token.weight')!;
      for (let r = 8; r < 14; r++) {
        for (let c = 0; c < 32; c++) {
          tok[r * 32 + c] += 0.19 * (0.55 + 0.45 * Math.sin((c / 31) * Math.PI));
        }
      }
      break;
    }

    case 'sign-reversals': {
      // Ensure clean non-zero values in A, then invert polarity cleanly across zero in targeted zones
      const invertRegion = (
        id: string,
        r0: number,
        r1: number,
        c0: number,
        c1: number,
        cols: number,
        gain = 1.35
      ) => {
        const a = mapA.get(id)!;
        const b = mapB.get(id)!;
        for (let r = r0; r < r1; r++) {
          for (let c = c0; c < c1; c++) {
            const idx = r * cols + c;
            // Push near-zero elements slightly away from 0 in A so polarity reversal is unambiguous
            let va = a[idx];
            if (Math.abs(va) < 0.045) {
              va = (va >= 0 ? 1 : -1) * (0.055 + ((r * 7 + c * 3) % 10) * 0.005);
              a[idx] = va;
            }
            b[idx] = -va * gain;
          }
        }
      };

      // Head 1 polarity inversion in blocks.0.attn.v & blocks.0.attn.o
      invertRegion('blocks.0.attn.v.weight', 16, 32, 0, 32, 32, 1.35);
      invertRegion('blocks.0.attn.o.weight', 0, 32, 16, 32, 32, 1.25);

      // Dual banded sign flips in blocks.1.mlp.0.weight:
      // Upper band [4..22]: positive -> negative; Lower band [38..56]: negative -> positive
      const m0A = mapA.get('blocks.1.mlp.0.weight')!;
      const m0B = mapB.get('blocks.1.mlp.0.weight')!;
      for (let r = 4; r < 22; r++) {
        for (let c = 0; c < 32; c++) {
          const idx = r * 32 + c;
          const mag = 0.075 + Math.abs(m0A[idx]) * 0.9;
          m0A[idx] = mag;
          m0B[idx] = -mag * 1.25;
        }
      }
      for (let r = 38; r < 56; r++) {
        for (let c = 0; c < 32; c++) {
          const idx = r * 32 + c;
          const mag = 0.075 + Math.abs(m0A[idx]) * 0.9;
          m0A[idx] = -mag;
          m0B[idx] = mag * 1.3;
        }
      }

      // Control group: blocks.0.mlp.0.weight scales WITHOUT flipping sign (growth on rows 0..31, decay on 32..63)
      const cA = mapA.get('blocks.0.mlp.0.weight')!;
      const cB = mapB.get('blocks.0.mlp.0.weight')!;
      for (let r = 0; r < 64; r++) {
        for (let c = 0; c < 32; c++) {
          const idx = r * 32 + c;
          cB[idx] = r < 32 ? cA[idx] * 2.15 : cA[idx] * 0.35;
        }
      }
      break;
    }

    case 'sparse-spikes': {
      // Sparse, large-magnitude updates (~1.6% of elements) against a completely quiet background
      const targetSpecs: { id: string; prob: number; minMag: number; maxMag: number }[] = [
        { id: 'blocks.0.attn.o.weight', prob: 0.024, minMag: 0.36, maxMag: 0.72 },
        { id: 'blocks.1.attn.q.weight', prob: 0.02, minMag: 0.32, maxMag: 0.68 },
        { id: 'blocks.1.mlp.0.weight', prob: 0.028, minMag: 0.42, maxMag: 0.92 },
        { id: 'blocks.1.mlp.2.weight', prob: 0.025, minMag: 0.38, maxMag: 0.84 },
        { id: 'token.weight', prob: 0.018, minMag: 0.34, maxMag: 0.65 },
      ];

      for (const ts of targetSpecs) {
        const arrB = mapB.get(ts.id)!;
        const tHash = fnv1a32(ts.id);
        for (let i = 0; i < arrB.length; i++) {
          const h = hash4(BASE_SEED ^ 0x59a1ce, tHash, i, 7);
          const u = u32ToOpen01(h);
          if (u < ts.prob) {
            const magU = u32ToOpen01(mix32(h ^ 0x13579bdf));
            const mag = ts.minMag + Math.pow(magU, 1.3) * (ts.maxMag - ts.minMag);
            arrB[i] += hashSign(h >>> 2) * mag;
          }
        }
      }

      // 3 crisp LayerNorm channel spikes
      const ln2 = mapB.get('blocks.1.ln2.weight')!;
      ln2[6] += 0.88;
      ln2[19] -= 0.62;
      ln2[27] += 0.74;
      break;
    }

    case 'distributed-drift': {
      // Small-magnitude, widespread isotropic updates across ALL 37 tensors with clear cross-tensor scaling
      for (const entry of TWO_BLOCK_CATALOG) {
        if (entry.tiedTo) continue;
        const arrB = mapB.get(entry.id)!;
        const tHash = fnv1a32(entry.id);
        let sigma = 0.004;
        if (entry.layerIndex === -1) sigma = 0.0025;
        else if (entry.layerIndex === 0) {
          sigma = entry.group === 'mlp' ? 0.0055 : entry.group === 'attention' ? 0.0042 : 0.003;
        } else if (entry.layerIndex === 1) {
          sigma = entry.group === 'mlp' ? 0.0125 : entry.group === 'attention' ? 0.0095 : 0.006;
        } else {
          sigma = 0.0045;
        }

        for (let i = 0; i < arrB.length; i++) {
          const z = boundedNormal(BASE_SEED ^ 0xd157, tHash, i, 3);
          arrB[i] += z * sigma;
        }
      }
      break;
    }

    case 'coherent-patterns': {
      // 1) Diagonal sinusoidal phase wave across blocks.0.attn.q & blocks.0.attn.k
      for (const [id, sign] of [
        ['blocks.0.attn.q.weight', 1],
        ['blocks.0.attn.k.weight', -1],
      ] as const) {
        const arr = mapB.get(id)!;
        for (let r = 0; r < 32; r++) {
          for (let c = 0; c < 32; c++) {
            const wave = Math.sin((r * 0.26 + c * 0.26) * sign) * 0.22;
            arr[r * 32 + c] += wave;
          }
        }
      }

      // 2) Row-coherent neuron strips in blocks.0.mlp.0.weight
      const m0 = mapB.get('blocks.0.mlp.0.weight')!;
      for (let r = 0; r < 64; r++) {
        const strip = Math.sin((r / 63) * Math.PI * 5.0) * 0.21;
        for (let c = 0; c < 32; c++) {
          m0[r * 32 + c] += strip * (0.8 + 0.2 * Math.cos((c / 31) * Math.PI));
        }
      }

      // 3) Column-coherent strips in blocks.0.mlp.2.weight
      const m2 = mapB.get('blocks.0.mlp.2.weight')!;
      for (let r = 0; r < 32; r++) {
        for (let c = 0; c < 64; c++) {
          const strip = Math.cos((c / 63) * Math.PI * 5.0) * 0.19;
          m2[r * 64 + c] += strip * (0.82 + 0.18 * Math.sin((r / 31) * Math.PI));
        }
      }

      // 4) Smooth radial concentric ripple in token.weight (also mirrors to tied output.weight)
      const tok = mapB.get('token.weight')!;
      for (let r = 0; r < 32; r++) {
        for (let c = 0; c < 32; c++) {
          const dist = Math.hypot((r - 15.5) / 10, (c - 15.5) / 10);
          tok[r * 32 + c] += Math.cos(dist * 3.8) * Math.exp(-dist * 0.35) * 0.22;
        }
      }

      // 5) Smooth positional gradient ramp across position.weight
      const pos = mapB.get('position.weight')!;
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 32; c++) {
          pos[r * 32 + c] += ((r / 15) * 2 - 1) * 0.16;
        }
      }

      // 6) Incoherent control: equal-RMS uncorrelated noise in blocks.1.attn.v.weight
      const b1v = mapB.get('blocks.1.attn.v.weight')!;
      const tHash = fnv1a32('blocks.1.attn.v.weight');
      for (let r = 0; r < 32; r++) {
        for (let c = 0; c < 32; c++) {
          b1v[r * 32 + c] += boundedNormal(BASE_SEED ^ 0x4015e, tHash, r, c) * 0.15;
        }
      }

      // 7) Smooth diagonal twin-lobe wave in blocks.1.mlp.0.weight
      const b1m0 = mapB.get('blocks.1.mlp.0.weight')!;
      for (let r = 0; r < 64; r++) {
        for (let c = 0; c < 32; c++) {
          b1m0[r * 32 + c] +=
            Math.sin((r / 63) * Math.PI * 3.0) * Math.sin((c / 31) * Math.PI * 2.0) * 0.2;
        }
      }
      break;
    }

    case 'identical-null':
      // Leave mapB strictly identical to mapA!
      break;
  }

  // Ensure tied output.weight always points to the exact token.weight buffer
  mapA.set('output.weight', mapA.get('token.weight')!);
  mapB.set('output.weight', mapB.get('token.weight')!);

  const providerA = new MaterializedCheckpointProvider(mapA, {
    step: stepA,
    label: spec.labelA,
  });
  const providerB = new MaterializedCheckpointProvider(mapB, {
    step: stepB,
    label: spec.labelB,
  });

  return analyzeTemporalPair(providerA, providerB, {
    experimentId,
    experimentName: spec.name,
    stepA,
    stepB,
    labelA: spec.labelA,
    labelB: spec.labelB,
    expectedSignature: spec.expectedSignature,
  });
}
