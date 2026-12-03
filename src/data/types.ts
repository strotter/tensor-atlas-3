export type TensorDType = 'bf16' | 'fp16' | 'fp32';

export type TensorComponentKind =
  | 'embed_tokens'
  | 'position_embedding'
  | 'input_layernorm'
  | 'q_proj'
  | 'k_proj'
  | 'v_proj'
  | 'o_proj'
  | 'post_attention_layernorm'
  | 'gate_proj'
  | 'up_proj'
  | 'down_proj'
  | 'mlp_in'
  | 'mlp_out'
  | 'final_norm'
  | 'lm_head';

export type ComponentGroup = 'embedding' | 'layernorm' | 'attention' | 'mlp';

export interface ModelMetadata {
  name: string;
  architecture: string;
  numLayers: number;
  hiddenSize: number;
  intermediateSize: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;
  headDim: number;
  vocabSize: number;
  contextSize?: number;
  dtype: TensorDType;
  tiedWeights: boolean;
  seed: number;
  totalParameters: number;
  tensorCount: number;
  tileSize: number;
  step?: number;
  totalCheckpoints?: number;
}

export interface TensorDescriptor {
  id: string;
  name: string;
  shortName: string;
  /** -1 = embeddings, 0..numLayers-1 = transformer blocks, numLayers = final norm & output head */
  layerIndex: number;
  component: TensorComponentKind;
  group: ComponentGroup;
  shape: readonly [number, number];
  dtype: TensorDType;
  isBias?: boolean;
  axes?: readonly string[];
  tiedTo?: string;
  tileSize: readonly [number, number];
  tileGrid: readonly [number, number];
  /** Nominal base standard deviation for this tensor */
  nominalStd: number;
  /** Threshold above which |w| is classified as a statistical outlier */
  outlierThreshold: number;
  /** Row stride for very tall tensors like embed_tokens so tiles span the full vocab */
  vocabRowStep: number;
}

export interface TensorStats {
  tensorId: string;
  min: number;
  max: number;
  maxAbs: number;
  mean: number;
  std: number;
  rms: number;
  kurtosis: number;
  sparsity: number;
  outlierCount: number;
  outlierThreshold: number;
}

export interface TileSummary {
  globalIndex: number;
  tensorId: string;
  shortName: string;
  layerIndex: number;
  component: TensorComponentKind;
  group: ComponentGroup;
  tileRow: number;
  tileCol: number;
  rowStart: number;
  rowEnd: number;
  colStart: number;
  colEnd: number;
  mean: number;
  signedPeak: number;
  maxAbs: number;
  rms: number;
  /** Ratio of this tile's RMS to its parent tensor's baseline RMS */
  rmsRatio: number;
  variance: number;
  kurtosis: number;
  sparsity: number;
  outlierCount: number;
  isOutlier: boolean;
  /** Row/column directional coherence [0..1] for metallic ribbon shimmer */
  coherence: number;
  /** Exact coordinates of the peak |w| value inside this tile */
  peakRow: number;
  peakCol: number;
  peakBF16: number;
}

export interface TensorSliceData {
  tensorId: string;
  shortName: string;
  rowStart: number;
  rowEnd: number;
  colStart: number;
  colEnd: number;
  rows: number;
  cols: number;
  floats: Float32Array;
  bf16: Uint16Array;
  outlierMask: Uint8Array;
  outlierThreshold: number;
  min: number;
  max: number;
  maxAbs: number;
  rms: number;
  outlierCount: number;
  peakLocalRow: number;
  peakLocalCol: number;
}

export interface LayerOutlierSummary {
  layerIndex: number;
  label: string;
  outlierCount: number;
  outlierTileCount: number;
  maxAbs: number;
  meanRms: number;
  dominantTensorId: string;
  dominantTileIndex: number;
  hasLayerNormSpike: boolean;
  hasMlpCluster: boolean;
}

export interface HealthCheckItem {
  label: string;
  status: 'OK' | 'WARN' | 'ERR';
  detail: string;
}

export interface HealthCheckReport {
  timestamp: string;
  allOk: boolean;
  items: HealthCheckItem[];
}

export interface BF16Breakdown {
  word: number;
  hex: string;
  value: number;
  sign: number;
  exponent: number;
  mantissa: number;
  exponentBits: string;
  mantissaBits: string;
}

export interface FP32Breakdown {
  word: number;
  hex: string;
  value: number;
  sign: number;
  exponent: number;
  mantissa: number;
  exponentBits: string;
  mantissaBits: string;
}

export type ExperimentId =
  | 'training-sequence'
  | 'uniform-shift'
  | 'localized-patch'
  | 'sign-reversals'
  | 'sparse-spikes'
  | 'distributed-drift'
  | 'coherent-patterns'
  | 'identical-null';

export interface SyntheticExperimentSpec {
  id: ExperimentId;
  name: string;
  shortLabel: string;
  tagline: string;
  description: string;
  expectedSignature: string;
  recommendedShade: 'delta-flow' | 'state-echo' | 'sign-crossing' | 'coherence-field' | 'tensor-energy';
  supportsStepSelection?: boolean;
  defaultStepA: number;
  defaultStepB: number;
  labelA: string;
  labelB: string;
}

export interface TemporalTensorStats {
  tensorId: string;
  shortName: string;
  layerIndex: number;
  component: TensorComponentKind;
  group: ComponentGroup;
  isBias: boolean;
  tiedTo?: string;
  shape: readonly [number, number];
  paramCount: number;
  rmsA: number;
  rmsB: number;
  meanDelta: number;
  rmsDelta: number;
  maxAbsDelta: number;
  signedPeakDelta: number;
  l2NormDelta: number;
  relativeChange: number;
  /** Normalized tensor update energy [0..1] relative to max tensor rmsDelta across model */
  normalizedEnergy: number;
  posCount: number;
  negCount: number;
  unchangedCount: number;
  signFlipCount: number;
  meanCoherence: number;
  changeSparsity: number;
  dominantElementIndex: number;
  dominantRow: number;
  dominantCol: number;
  firstElementIndex: number;
}

export interface TemporalSummary {
  experimentId: ExperimentId;
  experimentName: string;
  stepA: number;
  stepB: number;
  labelA: string;
  labelB: string;
  totalElements: number;
  uniqueParameters: number;
  changedCount: number;
  changedFraction: number;
  posDeltaCount: number;
  negDeltaCount: number;
  signFlipCount: number;
  globalMaxAbsA: number;
  globalMaxAbsB: number;
  globalMaxAbsVal: number;
  globalMaxAbsDelta: number;
  globalRmsDelta: number;
  p95AbsDelta: number;
  meanActiveCoherence: number;
  isIdentical: boolean;
  dominantElementIndex: number;
  dominantTensorId: string;
}

export interface TemporalElementView {
  globalIndex: number;
  tensorId: string;
  shortName: string;
  row: number;
  col: number;
  valA: number;
  valB: number;
  interpolated: number;
  delta: number;
  absDelta: number;
  signFlip: boolean;
  crossingT: number;
  coherence: number;
  tensorRelDelta: number;
  localConcentration: number;
}

export interface TemporalSliceData {
  tensorId: string;
  shortName: string;
  rows: number;
  cols: number;
  valA: Float32Array;
  valB: Float32Array;
  current: Float32Array;
  delta: Float32Array;
  absDelta: Float32Array;
  signFlip: Uint8Array;
  crossingT: Float32Array;
  coherence: Float32Array;
  maxAbsVal: number;
  maxAbsDelta: number;
  rmsDelta: number;
  signFlipCount: number;
  peakDeltaRow: number;
  peakDeltaCol: number;
}

export interface TemporalCheckpointPair {
  readonly providerA: TensorCheckpointProvider;
  readonly providerB: TensorCheckpointProvider;
  readonly summary: TemporalSummary;
  readonly valA: Float32Array;
  readonly valB: Float32Array;
  readonly delta: Float32Array;
  readonly absDelta: Float32Array;
  readonly signFlip: Uint8Array;
  readonly crossingT: Float32Array;
  readonly coherence: Float32Array;
  readonly tensorRelDelta: Float32Array;
  readonly localConcentration: Float32Array;
  getTensorStats(tensorId: string): TemporalTensorStats | undefined;
  getAllTensorStats(): readonly TemporalTensorStats[];
  getTopChangedTensors(limit?: number): readonly TemporalTensorStats[];
  getTopChangedElements(limit?: number): readonly TemporalElementView[];
  getElementView(globalIndex: number, alpha: number): TemporalElementView;
  getTemporalSlice(tensorId: string, alpha: number): TemporalSliceData;
  runTemporalHealthCheck(): HealthCheckReport;
}

/**
 * Clean adapter interface for any Transformer checkpoint source.
 * Real safetensors / NumPy / GGUF / binary loaders can implement this directly
 * without touching React UI or Three.js scene code.
 */
export interface TensorCheckpointProvider {
  readonly metadata: ModelMetadata;
  getTensors(): readonly TensorDescriptor[];
  getTensor(tensorId: string): TensorDescriptor | undefined;
  getTensorStats(tensorId: string): TensorStats;
  getAllTiles(): readonly TileSummary[];
  getTilesForTensor(tensorId: string): readonly TileSummary[];
  getTilesForLayer(layerIndex: number): readonly TileSummary[];
  getLayerOutlierSummaries(): readonly LayerOutlierSummary[];
  getTopOutlierTiles(limit?: number): readonly TileSummary[];
  getSlice(
    tensorId: string,
    rowStart: number,
    rowEnd: number,
    colStart: number,
    colEnd: number
  ): TensorSliceData;
  getTileSlice(globalTileIndex: number): TensorSliceData;
  runHealthCheck(): HealthCheckReport;
}
