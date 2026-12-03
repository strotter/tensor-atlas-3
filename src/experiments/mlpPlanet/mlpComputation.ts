import type { TemporalCheckpointPair, TemporalSliceData, TemporalTensorStats } from '../../data';

export type SignalBasis = 'activation-flow' | 'weight-coupling' | 'temporal-delta';

export interface MlpProbeSelection {
  mode: 'ensemble' | 'token';
  tokenIndex: number;
}

export interface MlpChannelNode {
  index: number;
  stage: 'input' | 'output';
  /** Tensor coordinate globalIndex in the TemporalCheckpointPair (ln2.w for input, mlp2.b for output) */
  globalIndex: number;
  tensorId: string;
  shortName: string;
  /** LayerNorm gamma (input) or output bias (output) */
  paramVal: number;
  paramDelta: number;
  /** Secondary param (ln2.b for input, 0 for output) */
  biasVal: number;
  /** Signed activation value (mean in ensemble mode, exact in token mode) */
  activation: number;
  /** RMS activation magnitude */
  activationMag: number;
  /** Normalized activation intensity [0..1] */
  activationNorm: number;
  /** L2 norm of connected MLP weight vector (column of W0 or row of W2) */
  weightNorm: number;
  /** Normalized structural weight norm [0..1] */
  weightNorm01: number;
  /** RMS |delta| across connected weights [0..1] normalized */
  deltaEnergy: number;
  /** Number of sign flips across connected weights */
  signFlipCount: number;
  /** Intrinsic 2D functional coordinates from PCA of weight columns/rows */
  affinityAngle: number;
  affinityElevation: number;
  affinityOrder: number;
}

export interface MlpHiddenNeuron {
  index: number;
  /** Tensor coordinate globalIndex of blocks.{l}.mlp.0.bias[k] */
  globalIndex: number;
  tensorId: string;
  shortName: string;
  bias: number;
  biasDelta: number;
  /** Pre-activation z_k (mean in ensemble, exact in token mode) */
  preActivation: number;
  /** Post-GELU activation h_k */
  activation: number;
  /** RMS |h_k| magnitude */
  activationMag: number;
  /** GELU local derivative / gate openness g'(z_k) in [0..1.1] */
  geluGate: number;
  /** Fraction of ensemble tokens where z_k > 0 (or 0/1 in single-token mode) */
  firingRate: number;
  /** Input receptive field L2 norm ||W0[k, :]|| */
  inNorm: number;
  /** Output projective field L2 norm ||W2[:, k]|| */
  outNorm: number;
  /** End-to-end throughput saliency |h_k| * ||W2[:, k]|| normalized [0..1] */
  saliency: number;
  /** Combined structural norm ||W0[k,:]|| * ||W2[:,k]|| normalized [0..1] */
  structuralEnergy: number;
  /** Temporal delta energy across incoming + outgoing weights normalized [0..1] */
  deltaEnergy: number;
  /** Fraction of incoming + outgoing weights undergoing sign reversal */
  signFlipFraction: number;
  /** Strongest input channel index and output channel index */
  dominantInput: number;
  dominantOutput: number;
  /** Intrinsic 2D functional coordinates from PCA of [W0[k,:], W2[:,k]] */
  affinityAngle: number;
  affinityElevation: number;
  affinityOrder: number;
}

export interface MlpSynapseEdge {
  edgeIndex: number;
  stage: 0 | 1; // 0: input -> hidden (W0), 1: hidden -> output (W2)
  srcIndex: number; // input i (stage 0) or hidden k (stage 1)
  dstIndex: number; // hidden k (stage 0) or output j (stage 1)
  /** Exact globalIndex of this scalar parameter in TemporalCheckpointPair */
  globalIndex: number;
  tensorId: string;
  shortName: string;
  row: number;
  col: number;
  valA: number;
  valB: number;
  weight: number; // interpolated w(alpha)
  delta: number;
  absDelta: number;
  signFlip: boolean;
  coherence: number;
  /** Signed computational contribution: W0[k,i]*x_i or W2[j,k]*h_k */
  contribution: number;
  /** Normalized relevance under each computational basis [0..1] */
  activationRelevance: number;
  weightRelevance: number;
  deltaRelevance: number;
}

export interface UniverseBodyData {
  id: string;
  label: string;
  sublabel: string;
  kind: 'embedding' | 'attention' | 'mlp' | 'output';
  layerIndex: number;
  isTargetMlp: boolean;
  isSiblingMlp: boolean;
  paramCount: number;
  rmsVal: number;
  rmsDelta: number;
  normalizedEnergy: number;
  signFlipCount: number;
  dominantElementIndex: number;
  tensorIds: string[];
}

export interface MlpComputationSnapshot {
  blockIndex: number;
  numLayers: number;
  inputDim: number; // 32
  hiddenDim: number; // 64
  outputDim: number; // 32
  alpha: number;
  probe: MlpProbeSelection;
  isIdentical: boolean;
  inputNodes: readonly MlpChannelNode[];
  hiddenNodes: readonly MlpHiddenNeuron[];
  outputNodes: readonly MlpChannelNode[];
  /** All 4096 edges: first 2048 are stage 0 (W0), next 2048 are stage 1 (W2) */
  edges: readonly MlpSynapseEdge[];
  /** Global metrics for HUD / shader uniforms */
  metrics: {
    activeNeuronFraction: number;
    meanGeluGate: number;
    outputRms: number;
    inputRms: number;
    totalDeltaEnergy: number;
    totalSignFlips: number;
    topNeuronIndex: number;
    topInputIndex: number;
    topOutputIndex: number;
    maxEdgeContribution: number;
    maxEdgeWeight: number;
    maxEdgeDelta: number;
  };
  /** 64 x 32 RGBA planetary surface field derived from W0, W2, activations & deltas */
  surfaceTextureWidth: number;
  surfaceTextureHeight: number;
  surfacePixels: Uint8Array;
  /** Surrounding tensor subsystems in the Transformer universe */
  universeBodies: readonly UniverseBodyData[];
}

const INV_SQRT2 = 1 / Math.SQRT2;
const INV_SQRT2PI = 1 / Math.sqrt(2 * Math.PI);

/** High-accuracy Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7) */
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

function gelu(x: number): number {
  return 0.5 * x * (1 + erf(x * INV_SQRT2));
}

function geluDeriv(x: number): number {
  const cdf = 0.5 * (1 + erf(x * INV_SQRT2));
  const pdf = INV_SQRT2PI * Math.exp(-0.5 * x * x);
  return cdf + x * pdf;
}

/**
 * Computes deterministic 2D functional coordinates (angle, elevation, circular rank)
 * for N vectors of dimension D via two-component power-iteration PCA on normalized rows.
 */
function computeFunctionalEmbedding(
  vectors: Float32Array,
  n: number,
  dim: number
): { angles: Float32Array; elevations: Float32Array; order: Int32Array } {
  const normed = new Float32Array(n * dim);
  const mean = new Float32Array(dim);

  for (let i = 0; i < n; i++) {
    const off = i * dim;
    let ss = 0;
    for (let d = 0; d < dim; d++) ss += vectors[off + d] * vectors[off + d];
    const inv = ss > 1e-10 ? 1 / Math.sqrt(ss) : 1;
    for (let d = 0; d < dim; d++) {
      const v = vectors[off + d] * inv;
      normed[off + d] = v;
      mean[d] += v;
    }
  }
  for (let d = 0; d < dim; d++) mean[d] /= Math.max(1, n);
  for (let i = 0; i < n; i++) {
    const off = i * dim;
    for (let d = 0; d < dim; d++) normed[off + d] -= mean[d];
  }

  // Deterministic initial vectors
  const pc1 = new Float32Array(dim);
  const pc2 = new Float32Array(dim);
  for (let d = 0; d < dim; d++) {
    pc1[d] = Math.cos((d + 0.5) * 1.13);
    pc2[d] = Math.sin((d + 0.5) * 1.79);
  }

  const normalizeVec = (v: Float32Array) => {
    let ss = 0;
    for (let d = 0; d < dim; d++) ss += v[d] * v[d];
    const inv = ss > 1e-12 ? 1 / Math.sqrt(ss) : 0;
    for (let d = 0; d < dim; d++) v[d] *= inv;
  };
  normalizeVec(pc1);

  const tmp = new Float32Array(dim);
  const powerIter = (target: Float32Array, orthoTo?: Float32Array) => {
    for (let it = 0; it < 14; it++) {
      tmp.fill(0);
      for (let i = 0; i < n; i++) {
        const off = i * dim;
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += normed[off + d] * target[d];
        for (let d = 0; d < dim; d++) tmp[d] += normed[off + d] * dot;
      }
      if (orthoTo) {
        let proj = 0;
        for (let d = 0; d < dim; d++) proj += tmp[d] * orthoTo[d];
        for (let d = 0; d < dim; d++) tmp[d] -= proj * orthoTo[d];
      }
      normalizeVec(tmp);
      target.set(tmp);
    }
    // Canonical sign flip for stability across alpha scrubs
    let sumSign = 0;
    for (let d = 0; d < dim; d++) sumSign += target[d] * (d < dim / 2 ? 1 : -0.5);
    if (sumSign < 0) {
      for (let d = 0; d < dim; d++) target[d] = -target[d];
    }
  };

  powerIter(pc1);
  // Orthogonalize pc2 against pc1 before power iteration
  let dot12 = 0;
  for (let d = 0; d < dim; d++) dot12 += pc2[d] * pc1[d];
  for (let d = 0; d < dim; d++) pc2[d] -= dot12 * pc1[d];
  normalizeVec(pc2);
  powerIter(pc2, pc1);

  const coordsX = new Float32Array(n);
  const coordsY = new Float32Array(n);
  const angles = new Float32Array(n);
  const elevations = new Float32Array(n);

  let maxRad = 1e-6;
  for (let i = 0; i < n; i++) {
    const off = i * dim;
    let x = 0;
    let y = 0;
    for (let d = 0; d < dim; d++) {
      x += normed[off + d] * pc1[d];
      y += normed[off + d] * pc2[d];
    }
    coordsX[i] = x;
    coordsY[i] = y;
    const r = Math.hypot(x, y);
    if (r > maxRad) maxRad = r;
  }

  const indices = Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < n; i++) {
    const angle = Math.atan2(coordsY[i], coordsX[i]);
    angles[i] = angle < 0 ? angle + Math.PI * 2 : angle;
    // Third-component proxy: projection along radius deviation mapped softly to [-0.75, 0.75]
    const radNorm = Math.hypot(coordsX[i], coordsY[i]) / maxRad;
    elevations[i] = (radNorm - 0.5) * 1.25;
  }

  indices.sort((a, b) => angles[a] - angles[b]);
  const order = new Int32Array(n);
  for (let rank = 0; rank < n; rank++) {
    order[indices[rank]] = rank;
  }

  return { angles, elevations, order };
}

function buildUniverseBodies(
  allStats: readonly TemporalTensorStats[],
  numLayers: number,
  targetBlockIndex: number
): UniverseBodyData[] {
  const defs: Array<{
    id: string;
    label: string;
    sublabel: string;
    kind: UniverseBodyData['kind'];
    layerIndex: number;
    match: (s: TemporalTensorStats) => boolean;
  }> = [
    {
      id: 'embed',
      label: 'EMBEDDINGS',
      sublabel: 'token [32×32] · pos [16×32]',
      kind: 'embedding',
      layerIndex: -1,
      match: (s) => s.layerIndex === -1,
    },
  ];

  for (let l = 0; l < numLayers; l++) {
    defs.push(
      {
        id: `b${l}-attn`,
        label: `BLOCK ${l} · ATTN`,
        sublabel: 'ln1 · q · k · v · o [2H]',
        kind: 'attention',
        layerIndex: l,
        match: (s) => s.layerIndex === l && (s.group === 'attention' || s.component === 'input_layernorm'),
      },
      {
        id: `b${l}-mlp`,
        label: `BLOCK ${l} · MLP`,
        sublabel: 'ln2 · 32→64 [GELU]→32',
        kind: 'mlp',
        layerIndex: l,
        match: (s) => s.layerIndex === l && (s.group === 'mlp' || s.component === 'post_attention_layernorm'),
      }
    );
  }

  defs.push({
    id: 'output',
    label: 'NORM + OUTPUT',
    sublabel: 'final norm · tied lm_head',
    kind: 'output',
    layerIndex: numLayers,
    match: (s) => s.layerIndex === numLayers,
  });

  const bodies: UniverseBodyData[] = [];
  let maxDelta = 1e-6;

  for (const def of defs) {
    const matched = allStats.filter(def.match);
    let paramCount = 0;
    let sumSqVal = 0;
    let sumSqDelta = 0;
    let signFlips = 0;
    let domIdx = matched[0]?.dominantElementIndex ?? 0;
    let domMax = -1;
    const tensorIds: string[] = [];

    for (const st of matched) {
      tensorIds.push(st.tensorId);
      paramCount += st.paramCount;
      sumSqVal += st.rmsB * st.rmsB * st.paramCount;
      sumSqDelta += st.rmsDelta * st.rmsDelta * st.paramCount;
      signFlips += st.signFlipCount;
      if (st.maxAbsDelta > domMax) {
        domMax = st.maxAbsDelta;
        domIdx = st.dominantElementIndex;
      }
    }

    const rmsVal = Math.sqrt(sumSqVal / Math.max(1, paramCount));
    const rmsDelta = Math.sqrt(sumSqDelta / Math.max(1, paramCount));
    if (rmsDelta > maxDelta) maxDelta = rmsDelta;

    bodies.push({
      id: def.id,
      label: def.label,
      sublabel: def.sublabel,
      kind: def.kind,
      layerIndex: def.layerIndex,
      isTargetMlp: def.kind === 'mlp' && def.layerIndex === targetBlockIndex,
      isSiblingMlp: def.kind === 'mlp' && def.layerIndex !== targetBlockIndex,
      paramCount,
      rmsVal,
      rmsDelta,
      normalizedEnergy: 0,
      signFlipCount: signFlips,
      dominantElementIndex: domIdx,
      tensorIds,
    });
  }

  for (const body of bodies) {
    body.normalizedEnergy = body.rmsDelta / maxDelta;
  }

  return bodies;
}

/**
 * Extracts and computes the exact MLP mathematical states, forward-pass signal flows,
 * neuron affinities, and edge computational relevances from a Tensor Atlas TemporalCheckpointPair.
 */
export function computeMlpSnapshot(
  pair: TemporalCheckpointPair,
  blockIndex: number,
  alpha: number,
  probe: MlpProbeSelection
): MlpComputationSnapshot {
  const numLayers = pair.providerA.metadata.numLayers;
  const clampedBlock = Math.max(0, Math.min(numLayers - 1, blockIndex));
  const prefix = `blocks.${clampedBlock}`;

  const getSlice = (id: string): TemporalSliceData => pair.getTemporalSlice(id, alpha);
  const firstIdx = (id: string): number => pair.getTensorStats(id)?.firstElementIndex ?? 0;

  const ln2W = getSlice(`${prefix}.ln2.weight`);
  const ln2B = getSlice(`${prefix}.ln2.bias`);
  const w0 = getSlice(`${prefix}.mlp.0.weight`); // [64, 32]
  const b0 = getSlice(`${prefix}.mlp.0.bias`); // [1, 64]
  const w2 = getSlice(`${prefix}.mlp.2.weight`); // [32, 64]
  const b2 = getSlice(`${prefix}.mlp.2.bias`); // [1, 32]

  const tokenSlice = getSlice('token.weight'); // [32, 32]
  const posSlice = getSlice('position.weight'); // [16, 32]

  const hiddenDim = w0.rows; // 64
  const inputDim = w0.cols; // 32
  const outputDim = w2.rows; // 32

  const ln2WBase = firstIdx(`${prefix}.ln2.weight`);
  const w0Base = firstIdx(`${prefix}.mlp.0.weight`);
  const b0Base = firstIdx(`${prefix}.mlp.0.bias`);
  const w2Base = firstIdx(`${prefix}.mlp.2.weight`);
  const b2Base = firstIdx(`${prefix}.mlp.2.bias`);

  // Determine probe input vectors from the checkpoint's own token + position embeddings
  const vocabSize = tokenSlice.rows;
  const probeIndices: number[] =
    probe.mode === 'token'
      ? [Math.max(0, Math.min(vocabSize - 1, probe.tokenIndex))]
      : Array.from({ length: vocabSize }, (_, v) => v);
  const numProbes = probeIndices.length;

  const xHatMean = new Float32Array(inputDim);
  const xHatSq = new Float32Array(inputDim);
  const zMean = new Float32Array(hiddenDim);
  const hMean = new Float32Array(hiddenDim);
  const hSq = new Float32Array(hiddenDim);
  const gateMean = new Float32Array(hiddenDim);
  const firingCount = new Float32Array(hiddenDim);
  const yMean = new Float32Array(outputDim);
  const ySq = new Float32Array(outputDim);

  // Per-edge accumulated signed & RMS computational contributions
  const w0Count = hiddenDim * inputDim;
  const w2Count = outputDim * hiddenDim;
  const w0ContribSum = new Float32Array(w0Count);
  const w0ContribSq = new Float32Array(w0Count);
  const w0GatedSq = new Float32Array(w0Count);
  const w2ContribSum = new Float32Array(w2Count);
  const w2ContribSq = new Float32Array(w2Count);

  const xHat = new Float32Array(inputDim);
  const zVec = new Float32Array(hiddenDim);
  const hVec = new Float32Array(hiddenDim);
  const gVec = new Float32Array(hiddenDim);

  // Exact forward pass: x_hat = LN2(token[v] + pos[p]) -> z = W0 x_hat + b0 -> h = GELU(z) -> y = W2 h + b2
  for (let pIdx = 0; pIdx < numProbes; pIdx++) {
    const tok = probeIndices[pIdx];
    const posRow = (tok % posSlice.rows) * inputDim;
    const tokRow = tok * inputDim;

    let meanU = 0;
    for (let i = 0; i < inputDim; i++) {
      meanU += tokenSlice.current[tokRow + i] + posSlice.current[posRow + i];
    }
    meanU /= inputDim;

    let varU = 0;
    for (let i = 0; i < inputDim; i++) {
      const diff = tokenSlice.current[tokRow + i] + posSlice.current[posRow + i] - meanU;
      varU += diff * diff;
    }
    const invStd = 1 / Math.sqrt(varU / inputDim + 1e-5);

    for (let i = 0; i < inputDim; i++) {
      const u = tokenSlice.current[tokRow + i] + posSlice.current[posRow + i];
      const xh = ((u - meanU) * invStd) * ln2W.current[i] + ln2B.current[i];
      xHat[i] = xh;
      xHatMean[i] += xh;
      xHatSq[i] += xh * xh;
    }

    for (let k = 0; k < hiddenDim; k++) {
      const rowOff = k * inputDim;
      let z = b0.current[k];
      for (let i = 0; i < inputDim; i++) {
        z += w0.current[rowOff + i] * xHat[i];
      }
      const h = gelu(z);
      const gp = geluDeriv(z);
      zVec[k] = z;
      hVec[k] = h;
      gVec[k] = gp;

      zMean[k] += z;
      hMean[k] += h;
      hSq[k] += h * h;
      gateMean[k] += gp;
      if (z > 0) firingCount[k] += 1;

      for (let i = 0; i < inputDim; i++) {
        const idx = rowOff + i;
        const c = w0.current[idx] * xHat[i];
        w0ContribSum[idx] += c;
        w0ContribSq[idx] += c * c;
        const cg = c * Math.max(0.12, gp);
        w0GatedSq[idx] += cg * cg;
      }
    }

    for (let j = 0; j < outputDim; j++) {
      const rowOff = j * hiddenDim;
      let y = b2.current[j];
      for (let k = 0; k < hiddenDim; k++) {
        const idx = rowOff + k;
        const c = w2.current[idx] * hVec[k];
        y += c;
        w2ContribSum[idx] += c;
        w2ContribSq[idx] += c * c;
      }
      yMean[j] += y;
      ySq[j] += y * y;
    }
  }

  const invProbes = 1 / Math.max(1, numProbes);
  for (let i = 0; i < inputDim; i++) xHatMean[i] *= invProbes;
  for (let k = 0; k < hiddenDim; k++) {
    zMean[k] *= invProbes;
    hMean[k] *= invProbes;
    gateMean[k] *= invProbes;
    firingCount[k] *= invProbes;
  }
  for (let j = 0; j < outputDim; j++) yMean[j] *= invProbes;

  // Functional PCA embeddings for input channels (columns of W0), hidden neurons ([W0 row, W2 col]), and output channels (rows of W2)
  const inFeatureMat = new Float32Array(inputDim * hiddenDim);
  const inWeightNorms = new Float32Array(inputDim);
  const inDeltaSq = new Float32Array(inputDim);
  const inFlips = new Int32Array(inputDim);

  for (let i = 0; i < inputDim; i++) {
    let ss = 0;
    let dss = 0;
    let flips = 0;
    for (let k = 0; k < hiddenDim; k++) {
      const idx = k * inputDim + i;
      const w = w0.current[idx];
      const d = w0.delta[idx];
      inFeatureMat[i * hiddenDim + k] = w;
      ss += w * w;
      dss += d * d;
      if (w0.signFlip[idx] === 1) flips++;
    }
    inWeightNorms[i] = Math.sqrt(ss);
    inDeltaSq[i] = Math.sqrt(dss / hiddenDim);
    inFlips[i] = flips;
  }

  const outFeatureMat = new Float32Array(outputDim * hiddenDim);
  const outWeightNorms = new Float32Array(outputDim);
  const outDeltaSq = new Float32Array(outputDim);
  const outFlips = new Int32Array(outputDim);

  for (let j = 0; j < outputDim; j++) {
    let ss = 0;
    let dss = 0;
    let flips = 0;
    const rowOff = j * hiddenDim;
    for (let k = 0; k < hiddenDim; k++) {
      const idx = rowOff + k;
      const w = w2.current[idx];
      const d = w2.delta[idx];
      outFeatureMat[rowOff + k] = w;
      ss += w * w;
      dss += d * d;
      if (w2.signFlip[idx] === 1) flips++;
    }
    outWeightNorms[j] = Math.sqrt(ss);
    outDeltaSq[j] = Math.sqrt(dss / hiddenDim);
    outFlips[j] = flips;
  }

  const hiddenSigDim = inputDim + outputDim; // 64
  const hiddenFeatureMat = new Float32Array(hiddenDim * hiddenSigDim);
  const hiddenInNorms = new Float32Array(hiddenDim);
  const hiddenOutNorms = new Float32Array(hiddenDim);
  const hiddenDeltaRms = new Float32Array(hiddenDim);
  const hiddenFlipFrac = new Float32Array(hiddenDim);
  const hiddenDomIn = new Int32Array(hiddenDim);
  const hiddenDomOut = new Int32Array(hiddenDim);

  for (let k = 0; k < hiddenDim; k++) {
    let ssIn = 0;
    let ssOut = 0;
    let dss = 0;
    let flips = 0;
    let bestIn = 0;
    let bestInScore = -1;
    let bestOut = 0;
    let bestOutScore = -1;

    const sigOff = k * hiddenSigDim;
    for (let i = 0; i < inputDim; i++) {
      const idx = k * inputDim + i;
      const w = w0.current[idx];
      const d = w0.delta[idx];
      hiddenFeatureMat[sigOff + i] = w;
      ssIn += w * w;
      dss += d * d;
      if (w0.signFlip[idx] === 1) flips++;
      const score = Math.sqrt(w0ContribSq[idx] * invProbes);
      if (score > bestInScore) {
        bestInScore = score;
        bestIn = i;
      }
    }
    for (let j = 0; j < outputDim; j++) {
      const idx = j * hiddenDim + k;
      const w = w2.current[idx];
      const d = w2.delta[idx];
      hiddenFeatureMat[sigOff + inputDim + j] = w;
      ssOut += w * w;
      dss += d * d;
      if (w2.signFlip[idx] === 1) flips++;
      const score = Math.sqrt(w2ContribSq[idx] * invProbes);
      if (score > bestOutScore) {
        bestOutScore = score;
        bestOut = j;
      }
    }

    hiddenInNorms[k] = Math.sqrt(ssIn);
    hiddenOutNorms[k] = Math.sqrt(ssOut);
    hiddenDeltaRms[k] = Math.sqrt(dss / hiddenSigDim);
    hiddenFlipFrac[k] = flips / hiddenSigDim;
    hiddenDomIn[k] = bestIn;
    hiddenDomOut[k] = bestOut;
  }

  const inEmbed = computeFunctionalEmbedding(inFeatureMat, inputDim, hiddenDim);
  const hiddenEmbed = computeFunctionalEmbedding(hiddenFeatureMat, hiddenDim, hiddenSigDim);
  const outEmbed = computeFunctionalEmbedding(outFeatureMat, outputDim, hiddenDim);

  // Normalize node arrays
  const maxInAct = Math.max(1e-5, ...Array.from({ length: inputDim }, (_, i) => Math.sqrt(xHatSq[i] * invProbes)));
  const maxInWNorm = Math.max(1e-5, ...inWeightNorms);
  const maxInDelta = Math.max(1e-5, ...inDeltaSq);

  const inputNodes: MlpChannelNode[] = [];
  let topInputIndex = 0;
  let topInputMag = -1;
  let sumInSq = 0;

  for (let i = 0; i < inputDim; i++) {
    const mag = Math.sqrt(xHatSq[i] * invProbes);
    sumInSq += mag * mag;
    if (mag > topInputMag) {
      topInputMag = mag;
      topInputIndex = i;
    }
    inputNodes.push({
      index: i,
      stage: 'input',
      globalIndex: ln2WBase + i,
      tensorId: ln2W.tensorId,
      shortName: ln2W.shortName,
      paramVal: ln2W.current[i],
      paramDelta: ln2W.delta[i],
      biasVal: ln2B.current[i],
      activation: xHatMean[i],
      activationMag: mag,
      activationNorm: mag / maxInAct,
      weightNorm: inWeightNorms[i],
      weightNorm01: inWeightNorms[i] / maxInWNorm,
      deltaEnergy: pair.summary.isIdentical ? 0 : inDeltaSq[i] / maxInDelta,
      signFlipCount: inFlips[i],
      affinityAngle: inEmbed.angles[i],
      affinityElevation: inEmbed.elevations[i],
      affinityOrder: inEmbed.order[i],
    });
  }

  const maxOutAct = Math.max(1e-5, ...Array.from({ length: outputDim }, (_, j) => Math.sqrt(ySq[j] * invProbes)));
  const maxOutWNorm = Math.max(1e-5, ...outWeightNorms);
  const maxOutDelta = Math.max(1e-5, ...outDeltaSq);

  const outputNodes: MlpChannelNode[] = [];
  let topOutputIndex = 0;
  let topOutputMag = -1;
  let sumOutSq = 0;

  for (let j = 0; j < outputDim; j++) {
    const mag = Math.sqrt(ySq[j] * invProbes);
    sumOutSq += mag * mag;
    if (mag > topOutputMag) {
      topOutputMag = mag;
      topOutputIndex = j;
    }
    outputNodes.push({
      index: j,
      stage: 'output',
      globalIndex: b2Base + j,
      tensorId: b2.tensorId,
      shortName: b2.shortName,
      paramVal: b2.current[j],
      paramDelta: b2.delta[j],
      biasVal: 0,
      activation: yMean[j],
      activationMag: mag,
      activationNorm: mag / maxOutAct,
      weightNorm: outWeightNorms[j],
      weightNorm01: outWeightNorms[j] / maxOutWNorm,
      deltaEnergy: pair.summary.isIdentical ? 0 : outDeltaSq[j] / maxOutDelta,
      signFlipCount: outFlips[j],
      affinityAngle: outEmbed.angles[j],
      affinityElevation: outEmbed.elevations[j],
      affinityOrder: outEmbed.order[j],
    });
  }

  const rawSaliency = new Float32Array(hiddenDim);
  const rawStructural = new Float32Array(hiddenDim);
  let maxSaliency = 1e-6;
  let maxStructural = 1e-6;
  let maxHidDelta = 1e-6;

  for (let k = 0; k < hiddenDim; k++) {
    const hMag = Math.sqrt(hSq[k] * invProbes);
    const sal = hMag * hiddenOutNorms[k];
    const str = hiddenInNorms[k] * hiddenOutNorms[k];
    rawSaliency[k] = sal;
    rawStructural[k] = str;
    if (sal > maxSaliency) maxSaliency = sal;
    if (str > maxStructural) maxStructural = str;
    if (hiddenDeltaRms[k] > maxHidDelta) maxHidDelta = hiddenDeltaRms[k];
  }

  const hiddenNodes: MlpHiddenNeuron[] = [];
  let topNeuronIndex = 0;
  let topNeuronSal = -1;
  let activeNeurons = 0;
  let sumGate = 0;

  for (let k = 0; k < hiddenDim; k++) {
    const hMag = Math.sqrt(hSq[k] * invProbes);
    const salNorm = rawSaliency[k] / maxSaliency;
    if (salNorm > topNeuronSal) {
      topNeuronSal = salNorm;
      topNeuronIndex = k;
    }
    if (gateMean[k] > 0.35) activeNeurons++;
    sumGate += gateMean[k];

    hiddenNodes.push({
      index: k,
      globalIndex: b0Base + k,
      tensorId: b0.tensorId,
      shortName: b0.shortName,
      bias: b0.current[k],
      biasDelta: b0.delta[k],
      preActivation: zMean[k],
      activation: hMean[k],
      activationMag: hMag,
      geluGate: gateMean[k],
      firingRate: firingCount[k],
      inNorm: hiddenInNorms[k],
      outNorm: hiddenOutNorms[k],
      saliency: salNorm,
      structuralEnergy: rawStructural[k] / maxStructural,
      deltaEnergy: pair.summary.isIdentical ? 0 : hiddenDeltaRms[k] / maxHidDelta,
      signFlipFraction: hiddenFlipFrac[k],
      dominantInput: hiddenDomIn[k],
      dominantOutput: hiddenDomOut[k],
      affinityAngle: hiddenEmbed.angles[k],
      affinityElevation: hiddenEmbed.elevations[k],
      affinityOrder: hiddenEmbed.order[k],
    });
  }

  // Build all 4096 directed synaptic edges with exact normalized computational relevances
  let maxW0Act = 1e-6;
  let maxW2Act = 1e-6;
  let maxW0W = 1e-6;
  let maxW2W = 1e-6;
  let maxDeltaAll = 1e-6;
  let maxWeightAll = 1e-6;

  const w0ActRaw = new Float32Array(w0Count);
  const w0WeightRaw = new Float32Array(w0Count);
  for (let k = 0; k < hiddenDim; k++) {
    const outW = hiddenOutNorms[k];
    for (let i = 0; i < inputDim; i++) {
      const idx = k * inputDim + i;
      const act = Math.sqrt(w0GatedSq[idx] * invProbes);
      const wAbs = Math.abs(w0.current[idx]);
      const wCoupling = wAbs * outW;
      w0ActRaw[idx] = act;
      w0WeightRaw[idx] = wCoupling;
      if (act > maxW0Act) maxW0Act = act;
      if (wCoupling > maxW0W) maxW0W = wCoupling;
      if (wAbs > maxWeightAll) maxWeightAll = wAbs;
      if (w0.absDelta[idx] > maxDeltaAll) maxDeltaAll = w0.absDelta[idx];
    }
  }

  const w2ActRaw = new Float32Array(w2Count);
  const w2WeightRaw = new Float32Array(w2Count);
  for (let j = 0; j < outputDim; j++) {
    for (let k = 0; k < hiddenDim; k++) {
      const idx = j * hiddenDim + k;
      const act = Math.sqrt(w2ContribSq[idx] * invProbes);
      const wAbs = Math.abs(w2.current[idx]);
      const wCoupling = wAbs * hiddenInNorms[k];
      w2ActRaw[idx] = act;
      w2WeightRaw[idx] = wCoupling;
      if (act > maxW2Act) maxW2Act = act;
      if (wCoupling > maxW2W) maxW2W = wCoupling;
      if (wAbs > maxWeightAll) maxWeightAll = wAbs;
      if (w2.absDelta[idx] > maxDeltaAll) maxDeltaAll = w2.absDelta[idx];
    }
  }

  const edges: MlpSynapseEdge[] = new Array(w0Count + w2Count);
  let totalSignFlips = 0;
  let totalDeltaSqSum = 0;

  // Stage 0: input i -> hidden k (W0 [64, 32])
  let eCursor = 0;
  for (let k = 0; k < hiddenDim; k++) {
    for (let i = 0; i < inputDim; i++) {
      const idx = k * inputDim + i;
      const ad = w0.absDelta[idx];
      const flip = w0.signFlip[idx] === 1;
      if (flip) totalSignFlips++;
      totalDeltaSqSum += ad * ad;

      const meanContrib = w0ContribSum[idx] * invProbes;
      const signedContrib =
        probe.mode === 'token'
          ? meanContrib
          : (w0.current[idx] >= 0 ? 1 : -1) * Math.sqrt(w0ContribSq[idx] * invProbes);

      const dRel = pair.summary.isIdentical
        ? 0
        : Math.min(1, Math.pow(ad / maxDeltaAll, 0.72) + (flip ? 0.14 : 0));

      edges[eCursor] = {
        edgeIndex: eCursor,
        stage: 0,
        srcIndex: i,
        dstIndex: k,
        globalIndex: w0Base + idx,
        tensorId: w0.tensorId,
        shortName: w0.shortName,
        row: k,
        col: i,
        valA: w0.valA[idx],
        valB: w0.valB[idx],
        weight: w0.current[idx],
        delta: w0.delta[idx],
        absDelta: ad,
        signFlip: flip,
        coherence: w0.coherence[idx],
        contribution: signedContrib,
        activationRelevance: Math.pow(w0ActRaw[idx] / maxW0Act, 0.78),
        weightRelevance: Math.pow(w0WeightRaw[idx] / maxW0W, 0.78),
        deltaRelevance: dRel,
      };
      eCursor++;
    }
  }

  // Stage 1: hidden k -> output j (W2 [32, 64])
  for (let j = 0; j < outputDim; j++) {
    for (let k = 0; k < hiddenDim; k++) {
      const idx = j * hiddenDim + k;
      const ad = w2.absDelta[idx];
      const flip = w2.signFlip[idx] === 1;
      if (flip) totalSignFlips++;
      totalDeltaSqSum += ad * ad;

      const meanContrib = w2ContribSum[idx] * invProbes;
      const signedContrib =
        probe.mode === 'token'
          ? meanContrib
          : (w2.current[idx] >= 0 ? 1 : -1) * Math.sqrt(w2ContribSq[idx] * invProbes);

      const dRel = pair.summary.isIdentical
        ? 0
        : Math.min(1, Math.pow(ad / maxDeltaAll, 0.72) + (flip ? 0.14 : 0));

      edges[eCursor] = {
        edgeIndex: eCursor,
        stage: 1,
        srcIndex: k,
        dstIndex: j,
        globalIndex: w2Base + idx,
        tensorId: w2.tensorId,
        shortName: w2.shortName,
        row: j,
        col: k,
        valA: w2.valA[idx],
        valB: w2.valB[idx],
        weight: w2.current[idx],
        delta: w2.delta[idx],
        absDelta: ad,
        signFlip: flip,
        coherence: w2.coherence[idx],
        contribution: signedContrib,
        activationRelevance: Math.pow(w2ActRaw[idx] / maxW2Act, 0.78),
        weightRelevance: Math.pow(w2WeightRaw[idx] / maxW2W, 0.78),
        deltaRelevance: dRel,
      };
      eCursor++;
    }
  }

  // Synthesize 64 x 32 RGBA planetary surface field ordered by functional affinity
  // U (width=64): hidden neurons sorted by affinityOrder
  // V (height=32): residual channels sorted by affinityOrder
  const texW = hiddenDim;
  const texH = inputDim;
  const surfacePixels = new Uint8Array(texW * texH * 4);
  const neuronByRank = new Int32Array(hiddenDim);
  const channelByRank = new Int32Array(inputDim);
  for (let k = 0; k < hiddenDim; k++) neuronByRank[hiddenEmbed.order[k]] = k;
  for (let i = 0; i < inputDim; i++) channelByRank[inEmbed.order[i]] = i;

  for (let vy = 0; vy < texH; vy++) {
    const ch = channelByRank[vy];
    for (let ux = 0; ux < texW; ux++) {
      const k = neuronByRank[ux];
      const idx0 = k * inputDim + ch;
      const idx2 = ch * hiddenDim + k;
      const w0v = w0.current[idx0];
      const w2v = w2.current[idx2];
      const combinedSigned = (w0v + w2v) / Math.max(0.08, maxWeightAll * 1.4);
      const rVal = Math.max(0, Math.min(255, Math.round((Math.tanh(combinedSigned * 1.6) * 0.5 + 0.5) * 255)));

      const sal = hiddenNodes[k].saliency;
      const actEdge = Math.max(w0ActRaw[idx0] / maxW0Act, w2ActRaw[idx2] / maxW2Act);
      const gVal = Math.max(0, Math.min(255, Math.round(Math.min(1, sal * 0.65 + actEdge * 0.55) * 255)));

      const dMag = pair.summary.isIdentical
        ? 0
        : Math.max(w0.absDelta[idx0], w2.absDelta[idx2]) / maxDeltaAll;
      const bVal = Math.max(0, Math.min(255, Math.round(Math.pow(Math.min(1, dMag), 0.72) * 255)));

      const hasFlip = w0.signFlip[idx0] === 1 || w2.signFlip[idx2] === 1 ? 1 : 0;
      const energy = Math.min(1, Math.max(sal * 0.6, actEdge * 0.7, dMag * 0.85, hasFlip * 0.95));
      const aVal = Math.max(0, Math.min(255, Math.round(energy * 255)));

      const pOff = (vy * texW + ux) * 4;
      surfacePixels[pOff] = rVal;
      surfacePixels[pOff + 1] = gVal;
      surfacePixels[pOff + 2] = bVal;
      surfacePixels[pOff + 3] = aVal;
    }
  }

  const universeBodies = buildUniverseBodies(
    pair.getAllTensorStats(),
    numLayers,
    clampedBlock
  );

  return {
    blockIndex: clampedBlock,
    numLayers,
    inputDim,
    hiddenDim,
    outputDim,
    alpha,
    probe,
    isIdentical: pair.summary.isIdentical,
    inputNodes,
    hiddenNodes,
    outputNodes,
    edges,
    metrics: {
      activeNeuronFraction: activeNeurons / Math.max(1, hiddenDim),
      meanGeluGate: sumGate / Math.max(1, hiddenDim),
      outputRms: Math.sqrt(sumOutSq / Math.max(1, outputDim)),
      inputRms: Math.sqrt(sumInSq / Math.max(1, inputDim)),
      totalDeltaEnergy: Math.sqrt(totalDeltaSqSum / Math.max(1, w0Count + w2Count)),
      totalSignFlips,
      topNeuronIndex,
      topInputIndex,
      topOutputIndex,
      maxEdgeContribution: Math.max(maxW0Act, maxW2Act),
      maxEdgeWeight: maxWeightAll,
      maxEdgeDelta: maxDeltaAll,
    },
    surfaceTextureWidth: texW,
    surfaceTextureHeight: texH,
    surfacePixels,
    universeBodies,
  };
}
