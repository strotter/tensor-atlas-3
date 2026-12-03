import { float32ToBf16 } from './bf16';
import type {
  ComponentGroup,
  HealthCheckItem,
  HealthCheckReport,
  LayerOutlierSummary,
  ModelMetadata,
  TensorCheckpointProvider,
  TensorComponentKind,
  TensorDescriptor,
  TensorSliceData,
  TensorStats,
  TileSummary,
} from './types';

export interface TransformerCatalogEntry {
  id: string;
  shortName: string;
  layerIndex: number;
  component: TensorComponentKind;
  group: ComponentGroup;
  shape: readonly [number, number];
  isBias: boolean;
  axes: readonly string[];
  tiedTo?: string;
  nominalStd: number;
}

export const ARITHMETIC_MODEL_CONFIG = {
  name: 'arithmetic-motif-2L',
  architecture: 'TransformerLM (2L · 2H · d32 · mlp64)',
  numLayers: 2,
  hiddenSize: 32,
  intermediateSize: 64,
  numAttentionHeads: 2,
  numKeyValueHeads: 2,
  headDim: 16,
  contextSize: 16,
  vocabSize: 32,
  totalCheckpoints: 301,
  maxStep: 3000,
  stepStride: 10,
} as const;

/**
 * Canonical 37-entry parameter catalog matching docs/artifact-interface.md and lab/model.py.
 * 1D vectors (biases and LayerNorm weights) are stored as [1, N] for uniform 2D atlas indexing
 * while preserving their source axes and names.
 */
export function buildTwoBlockCatalog(): readonly TransformerCatalogEntry[] {
  const H = ARITHMETIC_MODEL_CONFIG.hiddenSize; // 32
  const M = ARITHMETIC_MODEL_CONFIG.intermediateSize; // 64
  const V = ARITHMETIC_MODEL_CONFIG.vocabSize; // 32
  const C = ARITHMETIC_MODEL_CONFIG.contextSize; // 16
  const L = ARITHMETIC_MODEL_CONFIG.numLayers; // 2

  const entries: TransformerCatalogEntry[] = [
    {
      id: 'token.weight',
      shortName: 'token',
      layerIndex: -1,
      component: 'embed_tokens',
      group: 'embedding',
      shape: [V, H],
      isBias: false,
      axes: ['token', 'residual'],
      nominalStd: 0.08,
    },
    {
      id: 'position.weight',
      shortName: 'pos',
      layerIndex: -1,
      component: 'position_embedding',
      group: 'embedding',
      shape: [C, H],
      isBias: false,
      axes: ['position', 'residual'],
      nominalStd: 0.07,
    },
  ];

  for (let l = 0; l < L; l++) {
    const bp = `blocks.${l}`;
    const sp = `B${l}`;

    entries.push(
      {
        id: `${bp}.ln1.weight`,
        shortName: `${sp}.ln1.w`,
        layerIndex: l,
        component: 'input_layernorm',
        group: 'layernorm',
        shape: [1, H],
        isBias: false,
        axes: ['residual'],
        nominalStd: 0.14,
      },
      {
        id: `${bp}.ln1.bias`,
        shortName: `${sp}.ln1.b`,
        layerIndex: l,
        component: 'input_layernorm',
        group: 'layernorm',
        shape: [1, H],
        isBias: true,
        axes: ['residual'],
        nominalStd: 0.05,
      },
      {
        id: `${bp}.attn.q.weight`,
        shortName: `${sp}.q.w`,
        layerIndex: l,
        component: 'q_proj',
        group: 'attention',
        shape: [H, H],
        isBias: false,
        axes: ['out_head_dim', 'in_residual'],
        nominalStd: 0.085,
      },
      {
        id: `${bp}.attn.q.bias`,
        shortName: `${sp}.q.b`,
        layerIndex: l,
        component: 'q_proj',
        group: 'attention',
        shape: [1, H],
        isBias: true,
        axes: ['out_head_dim'],
        nominalStd: 0.035,
      },
      {
        id: `${bp}.attn.k.weight`,
        shortName: `${sp}.k.w`,
        layerIndex: l,
        component: 'k_proj',
        group: 'attention',
        shape: [H, H],
        isBias: false,
        axes: ['out_head_dim', 'in_residual'],
        nominalStd: 0.085,
      },
      {
        id: `${bp}.attn.k.bias`,
        shortName: `${sp}.k.b`,
        layerIndex: l,
        component: 'k_proj',
        group: 'attention',
        shape: [1, H],
        isBias: true,
        axes: ['out_head_dim'],
        nominalStd: 0.035,
      },
      {
        id: `${bp}.attn.v.weight`,
        shortName: `${sp}.v.w`,
        layerIndex: l,
        component: 'v_proj',
        group: 'attention',
        shape: [H, H],
        isBias: false,
        axes: ['out_head_dim', 'in_residual'],
        nominalStd: 0.08,
      },
      {
        id: `${bp}.attn.v.bias`,
        shortName: `${sp}.v.b`,
        layerIndex: l,
        component: 'v_proj',
        group: 'attention',
        shape: [1, H],
        isBias: true,
        axes: ['out_head_dim'],
        nominalStd: 0.035,
      },
      {
        id: `${bp}.attn.o.weight`,
        shortName: `${sp}.o.w`,
        layerIndex: l,
        component: 'o_proj',
        group: 'attention',
        shape: [H, H],
        isBias: false,
        axes: ['out_residual', 'in_head_dim'],
        nominalStd: 0.075,
      },
      {
        id: `${bp}.attn.o.bias`,
        shortName: `${sp}.o.b`,
        layerIndex: l,
        component: 'o_proj',
        group: 'attention',
        shape: [1, H],
        isBias: true,
        axes: ['out_residual'],
        nominalStd: 0.03,
      },
      {
        id: `${bp}.ln2.weight`,
        shortName: `${sp}.ln2.w`,
        layerIndex: l,
        component: 'post_attention_layernorm',
        group: 'layernorm',
        shape: [1, H],
        isBias: false,
        axes: ['residual'],
        nominalStd: 0.14,
      },
      {
        id: `${bp}.ln2.bias`,
        shortName: `${sp}.ln2.b`,
        layerIndex: l,
        component: 'post_attention_layernorm',
        group: 'layernorm',
        shape: [1, H],
        isBias: true,
        axes: ['residual'],
        nominalStd: 0.05,
      },
      {
        id: `${bp}.mlp.0.weight`,
        shortName: `${sp}.mlp0.w`,
        layerIndex: l,
        component: 'mlp_in',
        group: 'mlp',
        shape: [M, H],
        isBias: false,
        axes: ['mlp_feature', 'residual'],
        nominalStd: 0.08,
      },
      {
        id: `${bp}.mlp.0.bias`,
        shortName: `${sp}.mlp0.b`,
        layerIndex: l,
        component: 'mlp_in',
        group: 'mlp',
        shape: [1, M],
        isBias: true,
        axes: ['mlp_feature'],
        nominalStd: 0.04,
      },
      {
        id: `${bp}.mlp.2.weight`,
        shortName: `${sp}.mlp2.w`,
        layerIndex: l,
        component: 'mlp_out',
        group: 'mlp',
        shape: [H, M],
        isBias: false,
        axes: ['residual', 'mlp_feature'],
        nominalStd: 0.075,
      },
      {
        id: `${bp}.mlp.2.bias`,
        shortName: `${sp}.mlp2.b`,
        layerIndex: l,
        component: 'mlp_out',
        group: 'mlp',
        shape: [1, H],
        isBias: true,
        axes: ['residual'],
        nominalStd: 0.03,
      }
    );
  }

  entries.push(
    {
      id: 'norm.weight',
      shortName: 'norm.w',
      layerIndex: L,
      component: 'final_norm',
      group: 'layernorm',
      shape: [1, H],
      isBias: false,
      axes: ['residual'],
      nominalStd: 0.14,
    },
    {
      id: 'norm.bias',
      shortName: 'norm.b',
      layerIndex: L,
      component: 'final_norm',
      group: 'layernorm',
      shape: [1, H],
      isBias: true,
      axes: ['residual'],
      nominalStd: 0.05,
    },
    {
      id: 'output.weight',
      shortName: 'output',
      layerIndex: L,
      component: 'lm_head',
      group: 'embedding',
      shape: [V, H],
      isBias: false,
      axes: ['vocabulary', 'residual'],
      tiedTo: 'token.weight',
      nominalStd: 0.08,
    }
  );

  return entries;
}

export const TWO_BLOCK_CATALOG = buildTwoBlockCatalog();

export interface MaterializedProviderOptions {
  step: number;
  seed?: number;
  label?: string;
}

/**
 * Lossless float32 materialized checkpoint provider implementing TensorCheckpointProvider.
 * Each individual parameter element maps 1:1 to a TileSummary (19,712 rendered elements total
 * across all 37 state-dict tensors; 18,688 unique parameters excluding tied output.weight).
 * Real /api/tensor float32 payloads can construct this provider directly without changing UI or scene code.
 */
export class MaterializedCheckpointProvider implements TensorCheckpointProvider {
  public readonly metadata: ModelMetadata;
  public readonly label: string;

  private readonly tensors: TensorDescriptor[] = [];
  private readonly tensorMap = new Map<string, TensorDescriptor>();
  private readonly arrays = new Map<string, Float32Array>();
  private readonly tiles: TileSummary[] = [];
  private readonly tilesByTensor = new Map<string, TileSummary[]>();
  private readonly tilesByLayer = new Map<number, TileSummary[]>();
  private readonly tensorStatsMap = new Map<string, TensorStats>();
  private readonly layerSummaries: LayerOutlierSummary[] = [];
  private readonly topOutlierTiles: TileSummary[] = [];

  constructor(
    tensorData: ReadonlyMap<string, Float32Array>,
    options: MaterializedProviderOptions
  ) {
    this.label = options.label ?? `step ${options.step}`;
    let uniqueParams = 0;

    for (const entry of TWO_BLOCK_CATALOG) {
      const [rows, cols] = entry.shape;
      const expectedLen = rows * cols;
      const sourceId = entry.tiedTo ?? entry.id;
      const rawArr = tensorData.get(entry.id) ?? tensorData.get(sourceId);
      if (!rawArr || rawArr.length !== expectedLen) {
        throw new Error(
          `Missing or mismatched tensor "${entry.id}" (expected ${expectedLen}, got ${rawArr?.length ?? 0})`
        );
      }

      // Compute exact tensor RMS to derive a source-appropriate outlier threshold
      let sumSq = 0;
      let sum = 0;
      for (let i = 0; i < expectedLen; i++) {
        const v = rawArr[i];
        sum += v;
        sumSq += v * v;
      }
      const mean = sum / expectedLen;
      const std = Math.sqrt(Math.max(1e-10, sumSq / expectedLen - mean * mean));
      const outlierThreshold =
        entry.group === 'layernorm' && !entry.isBias
          ? Math.max(1.5, Math.abs(mean) + std * 3.0)
          : Math.max(0.22, std * 3.2);

      const desc: TensorDescriptor = {
        id: entry.id,
        name: entry.id,
        shortName: entry.shortName,
        layerIndex: entry.layerIndex,
        component: entry.component,
        group: entry.group,
        shape: entry.shape,
        dtype: 'fp32',
        isBias: entry.isBias,
        axes: entry.axes,
        tiedTo: entry.tiedTo,
        tileSize: [1, 1],
        tileGrid: [rows, cols],
        nominalStd: Math.max(1e-4, std),
        outlierThreshold,
        vocabRowStep: 1,
      };

      this.tensors.push(desc);
      this.tensorMap.set(desc.id, desc);
      this.arrays.set(desc.id, rawArr);

      if (!entry.tiedTo) {
        uniqueParams += expectedLen;
      }
    }

    this.metadata = {
      name: ARITHMETIC_MODEL_CONFIG.name,
      architecture: ARITHMETIC_MODEL_CONFIG.architecture,
      numLayers: ARITHMETIC_MODEL_CONFIG.numLayers,
      hiddenSize: ARITHMETIC_MODEL_CONFIG.hiddenSize,
      intermediateSize: ARITHMETIC_MODEL_CONFIG.intermediateSize,
      numAttentionHeads: ARITHMETIC_MODEL_CONFIG.numAttentionHeads,
      numKeyValueHeads: ARITHMETIC_MODEL_CONFIG.numKeyValueHeads,
      headDim: ARITHMETIC_MODEL_CONFIG.headDim,
      vocabSize: ARITHMETIC_MODEL_CONFIG.vocabSize,
      contextSize: ARITHMETIC_MODEL_CONFIG.contextSize,
      dtype: 'fp32',
      tiedWeights: true,
      seed: options.seed ?? 1,
      totalParameters: uniqueParams,
      tensorCount: this.tensors.length,
      tileSize: 1,
      step: options.step,
      totalCheckpoints: ARITHMETIC_MODEL_CONFIG.totalCheckpoints,
    };

    this.buildExactSummaries();
  }

  public getRawArray(tensorId: string): Float32Array {
    const arr = this.arrays.get(tensorId);
    if (!arr) throw new Error(`Unknown tensor: ${tensorId}`);
    return arr;
  }

  private buildExactSummaries(): void {
    let globalIndex = 0;

    for (const desc of this.tensors) {
      const [rows, cols] = desc.shape;
      const arr = this.arrays.get(desc.id)!;
      const n = arr.length;
      const tensorTiles: TileSummary[] = [];

      let tMin = Infinity;
      let tMax = -Infinity;
      let tMaxAbs = 0;
      let tSum = 0;
      let tSumSq = 0;
      let tNearZero = 0;
      let tOutlierCount = 0;

      for (let i = 0; i < n; i++) {
        const v = arr[i];
        const av = Math.abs(v);
        if (v < tMin) tMin = v;
        if (v > tMax) tMax = v;
        if (av > tMaxAbs) tMaxAbs = av;
        tSum += v;
        tSumSq += v * v;
        if (av < desc.nominalStd * 0.25) tNearZero++;
        if (av >= desc.outlierThreshold) tOutlierCount++;
      }

      const tMean = tSum / Math.max(1, n);
      const tMeanSq = tSumSq / Math.max(1, n);
      const tVar = Math.max(1e-10, tMeanSq - tMean * tMean);
      const tStd = Math.sqrt(tVar);
      const tRms = Math.sqrt(Math.max(1e-10, tMeanSq));

      let m4 = 0;
      for (let i = 0; i < n; i++) {
        const d = arr[i] - tMean;
        const d2 = d * d;
        m4 += d2 * d2;
      }
      const tKurt = Math.max(-2, Math.min(60, m4 / Math.max(1, n) / (tVar * tVar) - 3));

      this.tensorStatsMap.set(desc.id, {
        tensorId: desc.id,
        min: tMin,
        max: tMax,
        maxAbs: tMaxAbs,
        mean: tMean,
        std: tStd,
        rms: tRms,
        kurtosis: tKurt,
        sparsity: tNearZero / Math.max(1, n),
        outlierCount: tOutlierCount,
        outlierThreshold: desc.outlierThreshold,
      });

      let layerBucket = this.tilesByLayer.get(desc.layerIndex);
      if (!layerBucket) {
        layerBucket = [];
        this.tilesByLayer.set(desc.layerIndex, layerBucket);
      }

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const idx = r * cols + c;
          const v = arr[idx];
          const av = Math.abs(v);
          const isOut = av >= desc.outlierThreshold;

          // Local spatial smoothness of the static weight value
          let neighborSum = 0;
          let neighborCount = 0;
          if (c > 0) {
            neighborSum += arr[idx - 1];
            neighborCount++;
          }
          if (c + 1 < cols) {
            neighborSum += arr[idx + 1];
            neighborCount++;
          }
          if (r > 0) {
            neighborSum += arr[idx - cols];
            neighborCount++;
          }
          if (r + 1 < rows) {
            neighborSum += arr[idx + cols];
            neighborCount++;
          }
          const nMean = neighborCount > 0 ? neighborSum / neighborCount : v;
          const coherence =
            av + Math.abs(nMean) > 1e-6
              ? Math.max(
                  0,
                  Math.min(1, 1 - Math.abs(v - nMean) / (Math.max(av, Math.abs(nMean), tStd) * 2))
                )
              : 0.5;

          const tile: TileSummary = {
            globalIndex,
            tensorId: desc.id,
            shortName: desc.shortName,
            layerIndex: desc.layerIndex,
            component: desc.component,
            group: desc.group,
            tileRow: r,
            tileCol: c,
            rowStart: r,
            rowEnd: r + 1,
            colStart: c,
            colEnd: c + 1,
            mean: v,
            signedPeak: v,
            maxAbs: av,
            rms: av,
            rmsRatio: av / Math.max(1e-5, tRms),
            variance: tVar,
            kurtosis: tKurt,
            sparsity: av < desc.nominalStd * 0.25 ? 1 : 0,
            outlierCount: isOut ? 1 : 0,
            isOutlier: isOut,
            coherence,
            peakRow: r,
            peakCol: c,
            peakBF16: float32ToBf16(v),
          };

          this.tiles.push(tile);
          tensorTiles.push(tile);
          layerBucket.push(tile);
          globalIndex++;
        }
      }

      this.tilesByTensor.set(desc.id, tensorTiles);
    }

    // Build per-layer summaries dynamically from metadata.numLayers
    const minLayer = -1;
    const maxLayer = this.metadata.numLayers;
    for (let l = minLayer; l <= maxLayer; l++) {
      const lTiles = this.tilesByLayer.get(l) ?? [];
      let outlierCount = 0;
      let maxAbs = 0;
      let sumSq = 0;
      let dominant = lTiles[0];
      let hasLayerNormSpike = false;
      let hasMlpCluster = false;

      for (const t of lTiles) {
        if (t.isOutlier) {
          outlierCount++;
          if (t.group === 'layernorm') hasLayerNormSpike = true;
          if (t.group === 'mlp') hasMlpCluster = true;
        }
        sumSq += t.maxAbs * t.maxAbs;
        if (t.maxAbs > maxAbs) {
          maxAbs = t.maxAbs;
          dominant = t;
        }
      }

      const label =
        l === -1 ? 'EMBED' : l === maxLayer ? 'OUT' : `BLK${l}`;

      this.layerSummaries.push({
        layerIndex: l,
        label,
        outlierCount,
        outlierTileCount: outlierCount,
        maxAbs,
        meanRms: Math.sqrt(sumSq / Math.max(1, lTiles.length)),
        dominantTensorId: dominant?.tensorId ?? '',
        dominantTileIndex: dominant?.globalIndex ?? 0,
        hasLayerNormSpike,
        hasMlpCluster,
      });
    }

    const sorted = [...this.tiles].sort((a, b) => b.maxAbs - a.maxAbs);
    this.topOutlierTiles.push(...sorted.slice(0, 128));
  }

  public getTensors(): readonly TensorDescriptor[] {
    return this.tensors;
  }

  public getTensor(tensorId: string): TensorDescriptor | undefined {
    return this.tensorMap.get(tensorId);
  }

  public getTensorStats(tensorId: string): TensorStats {
    const s = this.tensorStatsMap.get(tensorId);
    if (!s) throw new Error(`Unknown tensor: ${tensorId}`);
    return s;
  }

  public getAllTiles(): readonly TileSummary[] {
    return this.tiles;
  }

  public getTilesForTensor(tensorId: string): readonly TileSummary[] {
    return this.tilesByTensor.get(tensorId) ?? [];
  }

  public getTilesForLayer(layerIndex: number): readonly TileSummary[] {
    return this.tilesByLayer.get(layerIndex) ?? [];
  }

  public getLayerOutlierSummaries(): readonly LayerOutlierSummary[] {
    return this.layerSummaries;
  }

  public getTopOutlierTiles(limit = 64): readonly TileSummary[] {
    return this.topOutlierTiles.slice(0, limit);
  }

  public getSlice(
    tensorId: string,
    rowStart: number,
    rowEnd: number,
    colStart: number,
    colEnd: number
  ): TensorSliceData {
    const desc = this.tensorMap.get(tensorId);
    if (!desc) throw new Error(`Unknown tensor: ${tensorId}`);
    const arr = this.arrays.get(tensorId)!;
    const totalCols = desc.shape[1];

    const r0 = Math.max(0, Math.min(desc.shape[0] - 1, rowStart));
    const r1 = Math.max(r0 + 1, Math.min(desc.shape[0], rowEnd));
    const c0 = Math.max(0, Math.min(desc.shape[1] - 1, colStart));
    const c1 = Math.max(c0 + 1, Math.min(desc.shape[1], colEnd));
    const rows = r1 - r0;
    const cols = c1 - c0;
    const total = rows * cols;

    const floats = new Float32Array(total);
    const bf16 = new Uint16Array(total);
    const outlierMask = new Uint8Array(total);

    let min = Infinity;
    let max = -Infinity;
    let maxAbs = 0;
    let sumSq = 0;
    let outlierCount = 0;
    let peakLocalRow = 0;
    let peakLocalCol = 0;

    for (let lr = 0; lr < rows; lr++) {
      const srcRow = (r0 + lr) * totalCols;
      const dstRow = lr * cols;
      for (let lc = 0; lc < cols; lc++) {
        const v = arr[srcRow + c0 + lc];
        const i = dstRow + lc;
        floats[i] = v;
        bf16[i] = float32ToBf16(v);
        const av = Math.abs(v);
        if (av >= desc.outlierThreshold) {
          outlierMask[i] = 1;
          outlierCount++;
        }
        if (v < min) min = v;
        if (v > max) max = v;
        if (av > maxAbs) {
          maxAbs = av;
          peakLocalRow = lr;
          peakLocalCol = lc;
        }
        sumSq += v * v;
      }
    }

    return {
      tensorId: desc.id,
      shortName: desc.shortName,
      rowStart: r0,
      rowEnd: r1,
      colStart: c0,
      colEnd: c1,
      rows,
      cols,
      floats,
      bf16,
      outlierMask,
      outlierThreshold: desc.outlierThreshold,
      min,
      max,
      maxAbs,
      rms: Math.sqrt(sumSq / Math.max(1, total)),
      outlierCount,
      peakLocalRow,
      peakLocalCol,
    };
  }

  public getTileSlice(globalTileIndex: number): TensorSliceData {
    const tile = this.tiles[globalTileIndex] ?? this.tiles[0];
    return this.getSlice(
      tile.tensorId,
      tile.rowStart,
      tile.rowEnd,
      tile.colStart,
      tile.colEnd
    );
  }

  public runHealthCheck(): HealthCheckReport {
    const items: HealthCheckItem[] = [];
    let nonFinite = 0;

    for (const arr of this.arrays.values()) {
      for (let i = 0; i < arr.length; i++) {
        if (!Number.isFinite(arr[i])) nonFinite++;
      }
    }

    const tokArr = this.arrays.get('token.weight');
    const outArr = this.arrays.get('output.weight');
    let tiedExact = Boolean(tokArr && outArr && tokArr.length === outArr.length);
    if (tiedExact && tokArr && outArr) {
      for (let i = 0; i < tokArr.length; i++) {
        if (tokArr[i] !== outArr[i]) {
          tiedExact = false;
          break;
        }
      }
    }

    items.push({
      label: 'catalog_schema',
      status: this.tensors.length === 37 ? 'OK' : 'WARN',
      detail: `${this.tensors.length} state-dict tensors (36 unique · ${this.metadata.totalParameters.toLocaleString()} fp32 params)`,
    });
    items.push({
      label: 'tied_embeddings',
      status: tiedExact ? 'OK' : 'ERR',
      detail: tiedExact
        ? 'output.weight == token.weight exact float32 match'
        : 'Tied weight mismatch detected',
    });
    items.push({
      label: 'fp32_finiteness',
      status: nonFinite === 0 ? 'OK' : 'ERR',
      detail: nonFinite === 0 ? `0 NaN/Inf across ${this.tiles.length.toLocaleString()} elements` : `${nonFinite} non-finite values`,
    });

    return {
      timestamp: new Date().toISOString().slice(11, 19),
      allOk: items.every((i) => i.status === 'OK'),
      items,
    };
  }
}
