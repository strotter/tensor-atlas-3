export type TensorDType = 'bf16' | 'fp16' | 'fp32';

export type TensorComponentKind =
  | 'embed_tokens'
  | 'input_layernorm'
  | 'q_proj'
  | 'k_proj'
  | 'v_proj'
  | 'o_proj'
  | 'post_attention_layernorm'
  | 'gate_proj'
  | 'up_proj'
  | 'down_proj'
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
  dtype: TensorDType;
  tiedWeights: boolean;
  seed: number;
  totalParameters: number;
  tensorCount: number;
  tileSize: number;
}

export interface TensorDescriptor {
  id: string;
  name: string;
  shortName: string;
  /** -1 = embed_tokens, 0..numLayers-1 = transformer layers, numLayers = lm_head */
  layerIndex: number;
  component: TensorComponentKind;
  group: ComponentGroup;
  shape: readonly [number, number];
  dtype: TensorDType;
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
