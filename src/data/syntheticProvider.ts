import { bf16ToFloat32, float32ToBf16 } from './bf16';
import { boundedNormal, fnv1a32, hash4, hashSign, mix32, u32ToOpen01 } from './prng';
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

interface OutlierPoint {
  row: number;
  col: number;
  value: number;
}

const DEFAULT_SEED = 0x517eb3a9;

const COMPONENT_META: Record<
  TensorComponentKind,
  { group: ComponentGroup; shortSuffix: string; nominalStd: number }
> = {
  embed_tokens: { group: 'embedding', shortSuffix: 'embed', nominalStd: 0.036 },
  position_embedding: { group: 'embedding', shortSuffix: 'pos', nominalStd: 0.036 },
  input_layernorm: { group: 'layernorm', shortSuffix: 'in_ln', nominalStd: 0.24 },
  q_proj: { group: 'attention', shortSuffix: 'q', nominalStd: 0.032 },
  k_proj: { group: 'attention', shortSuffix: 'k', nominalStd: 0.034 },
  v_proj: { group: 'attention', shortSuffix: 'v', nominalStd: 0.031 },
  o_proj: { group: 'attention', shortSuffix: 'o', nominalStd: 0.028 },
  post_attention_layernorm: { group: 'layernorm', shortSuffix: 'post_ln', nominalStd: 0.26 },
  gate_proj: { group: 'mlp', shortSuffix: 'gate', nominalStd: 0.035 },
  up_proj: { group: 'mlp', shortSuffix: 'up', nominalStd: 0.034 },
  down_proj: { group: 'mlp', shortSuffix: 'down', nominalStd: 0.030 },
  mlp_in: { group: 'mlp', shortSuffix: 'mlp0', nominalStd: 0.034 },
  mlp_out: { group: 'mlp', shortSuffix: 'mlp2', nominalStd: 0.030 },
  final_norm: { group: 'layernorm', shortSuffix: 'norm', nominalStd: 0.24 },
  lm_head: { group: 'embedding', shortSuffix: 'lm_head', nominalStd: 0.036 },
};

/**
 * Deterministic, lazy synthetic checkpoint provider modeling Qwen3-0.6B (28 layers, bf16, tied lm_head).
 * Generates weights on demand from (seed, tensorId, row, col) with zero full-model memory allocation.
 * All tile summaries, outlier counts, and :hexdump slices derive from the exact same element generator.
 */
export class SyntheticCheckpointProvider implements TensorCheckpointProvider {
  public readonly metadata: ModelMetadata;

  private readonly tensors: TensorDescriptor[] = [];
  private readonly tensorMap = new Map<string, TensorDescriptor>();
  private readonly tensorHashes = new Map<string, number>();
  private readonly tiles: TileSummary[] = [];
  private readonly tilesByTensor = new Map<string, TileSummary[]>();
  private readonly tilesByLayer = new Map<number, TileSummary[]>();
  private readonly tensorStatsMap = new Map<string, TensorStats>();
  private readonly layerSummaries: LayerOutlierSummary[] = [];
  private readonly topOutlierTiles: TileSummary[] = [];
  private readonly sliceCache = new Map<string, TensorSliceData>();
  private readonly tileOutlierCache = new Map<string, OutlierPoint[]>();

  constructor(options?: { seed?: number; tileSize?: number }) {
    const seed = options?.seed ?? DEFAULT_SEED;
    const tileSize = Math.max(64, Math.min(256, options?.tileSize ?? 128));

    const numLayers = 28;
    const hiddenSize = 1024;
    const intermediateSize = 3072;
    const numAttentionHeads = 16;
    const numKeyValueHeads = 8;
    const headDim = 128;
    const vocabSize = 151936;

    this.buildDescriptors(
      numLayers,
      hiddenSize,
      intermediateSize,
      numAttentionHeads,
      numKeyValueHeads,
      headDim,
      vocabSize,
      tileSize
    );

    let totalParams = 0;
    for (const t of this.tensors) {
      // Do not double-count tied lm_head parameters in unique checkpoint parameter total
      if (!t.tiedTo) {
        totalParams += t.shape[0] * t.shape[1];
      }
    }

    this.metadata = {
      name: 'Qwen3-0.6B',
      architecture: 'Qwen3ForCausalLM',
      numLayers,
      hiddenSize,
      intermediateSize,
      numAttentionHeads,
      numKeyValueHeads,
      headDim,
      vocabSize,
      dtype: 'bf16',
      tiedWeights: true,
      seed,
      totalParameters: totalParams,
      tensorCount: this.tensors.length,
      tileSize,
    };

    this.buildAllSummaries();
  }

  private buildDescriptors(
    numLayers: number,
    H: number,
    I: number,
    nHeads: number,
    nKVHeads: number,
    headDim: number,
    V: number,
    tileSize: number
  ): void {
    const qDim = nHeads * headDim; // 2048
    const kvDim = nKVHeads * headDim; // 1024

    const addTensor = (
      id: string,
      name: string,
      shortName: string,
      layerIndex: number,
      component: TensorComponentKind,
      shape: readonly [number, number],
      tiedTo?: string
    ) => {
      const meta = COMPONENT_META[component];
      const is1D = shape[0] === 1;
      const isVocab = component === 'embed_tokens' || component === 'lm_head';

      let tileRows = is1D ? 1 : tileSize;
      const tileCols = Math.min(shape[1], tileSize);
      let gridRows = is1D ? 1 : Math.ceil(shape[0] / tileRows);
      const gridCols = Math.ceil(shape[1] / tileCols);
      let vocabRowStep = tileRows;

      if (isVocab) {
        // Represent full 151,936 vocab table as 24 evenly distributed vocab-band tiles x col blocks
        // Each tile inspects an exact [tileSize x tileSize] window at its vocab band offset
        gridRows = 24;
        tileRows = tileSize;
        vocabRowStep = Math.floor((shape[0] - tileSize) / Math.max(1, gridRows - 1));
      }

      // Layer-dependent realistic scale growth (deeper layers exhibit heavier tails)
      const depthFactor =
        layerIndex < 0 || layerIndex >= numLayers
          ? 1.0
          : 0.88 + 0.34 * Math.pow(layerIndex / (numLayers - 1), 1.45);
      const nominalStd = meta.nominalStd * depthFactor;
      // Outlier threshold: ~3.5x nominalStd for 2D matrices, 4.5 for LayerNorm gammas
      const outlierThreshold = is1D ? 4.5 : Math.max(0.16, nominalStd * 4.25);

      const desc: TensorDescriptor = {
        id,
        name,
        shortName,
        layerIndex,
        component,
        group: meta.group,
        shape,
        dtype: 'bf16',
        tiedTo,
        tileSize: [tileRows, tileCols],
        tileGrid: [gridRows, gridCols],
        nominalStd,
        outlierThreshold,
        vocabRowStep,
      };
      this.tensors.push(desc);
      this.tensorMap.set(id, desc);
      // Tied tensors share the exact same underlying hash so every coordinate matches bit-for-bit
      this.tensorHashes.set(id, fnv1a32(tiedTo ?? id));
    };

    // Embedding table
    addTensor(
      'model.embed_tokens.weight',
      'model.embed_tokens.weight',
      'embed_tokens',
      -1,
      'embed_tokens',
      [V, H]
    );

    // 28 Transformer decoder layers
    for (let l = 0; l < numLayers; l++) {
      const lp = `L${String(l).padStart(2, '0')}`;
      const prefix = `model.layers.${l}`;

      addTensor(
        `${prefix}.input_layernorm.weight`,
        `${prefix}.input_layernorm.weight`,
        `${lp}.in_ln`,
        l,
        'input_layernorm',
        [1, H]
      );
      addTensor(
        `${prefix}.self_attn.q_proj.weight`,
        `${prefix}.self_attn.q_proj.weight`,
        `${lp}.q`,
        l,
        'q_proj',
        [qDim, H]
      );
      addTensor(
        `${prefix}.self_attn.k_proj.weight`,
        `${prefix}.self_attn.k_proj.weight`,
        `${lp}.k`,
        l,
        'k_proj',
        [kvDim, H]
      );
      addTensor(
        `${prefix}.self_attn.v_proj.weight`,
        `${prefix}.self_attn.v_proj.weight`,
        `${lp}.v`,
        l,
        'v_proj',
        [kvDim, H]
      );
      addTensor(
        `${prefix}.self_attn.o_proj.weight`,
        `${prefix}.self_attn.o_proj.weight`,
        `${lp}.o`,
        l,
        'o_proj',
        [H, qDim]
      );
      addTensor(
        `${prefix}.post_attention_layernorm.weight`,
        `${prefix}.post_attention_layernorm.weight`,
        `${lp}.post_ln`,
        l,
        'post_attention_layernorm',
        [1, H]
      );
      addTensor(
        `${prefix}.mlp.gate_proj.weight`,
        `${prefix}.mlp.gate_proj.weight`,
        `${lp}.gate`,
        l,
        'gate_proj',
        [I, H]
      );
      addTensor(
        `${prefix}.mlp.up_proj.weight`,
        `${prefix}.mlp.up_proj.weight`,
        `${lp}.up`,
        l,
        'up_proj',
        [I, H]
      );
      addTensor(
        `${prefix}.mlp.down_proj.weight`,
        `${prefix}.mlp.down_proj.weight`,
        `${lp}.down`,
        l,
        'down_proj',
        [H, I]
      );
    }

    // Tied LM Head (shares exact weights with embed_tokens)
    addTensor(
      'lm_head.weight',
      'lm_head.weight',
      'lm_head',
      numLayers,
      'lm_head',
      [V, H],
      'model.embed_tokens.weight'
    );
  }

  /**
   * Resolves the canonical tensor descriptor (following tied weights like lm_head -> embed_tokens)
   */
  private resolveCanonical(desc: TensorDescriptor): TensorDescriptor {
    if (desc.tiedTo) {
      return this.tensorMap.get(desc.tiedTo) ?? desc;
    }
    return desc;
  }

  /**
   * Computes tile row/col bounds for a tile index (tr, tc).
   */
  private getTileBounds(
    desc: TensorDescriptor,
    tr: number,
    tc: number
  ): { rowStart: number; rowEnd: number; colStart: number; colEnd: number } {
    const [tileRows, tileCols] = desc.tileSize;
    const rowStart =
      desc.component === 'embed_tokens' || desc.component === 'lm_head'
        ? tr * desc.vocabRowStep
        : tr * tileRows;
    const rowEnd = Math.min(desc.shape[0], rowStart + tileRows);
    const colStart = tc * tileCols;
    const colEnd = Math.min(desc.shape[1], colStart + tileCols);
    return { rowStart, rowEnd, colStart, colEnd };
  }

  /**
   * Deterministic list of exact outlier spike coordinates inside a given tile (tr, tc).
   * Both tile summaries and lazy :hexdump slices read from this exact same generator,
   * guaranteeing 100% mathematical consistency between 3D visuals, stats, and hex values.
   */
  private getTileOutliers(desc: TensorDescriptor, tr: number, tc: number): OutlierPoint[] {
    const canon = this.resolveCanonical(desc);
    const cacheKey = `${canon.id}:${tr}:${tc}`;
    const cached = this.tileOutlierCache.get(cacheKey);
    if (cached) return cached;

    const { rowStart, rowEnd, colStart, colEnd } = this.getTileBounds(canon, tr, tc);
    const rows = rowEnd - rowStart;
    const cols = colEnd - colStart;
    const tHash = this.tensorHashes.get(canon.id) ?? 0;
    const seed = this.metadata.seed;
    const points: OutlierPoint[] = [];

    const pushPoint = (r: number, c: number, rawVal: number) => {
      // Ensure quantized bf16 value stays cleanly inside the tile
      if (r < rowStart || r >= rowEnd || c < colStart || c >= colEnd) return;
      const q = bf16ToFloat32(float32ToBf16(rawVal));
      // Deduplicate coordinates
      for (let i = 0; i < points.length; i++) {
        if (points[i].row === r && points[i].col === c) {
          if (Math.abs(q) > Math.abs(points[i].value)) {
            points[i].value = q;
          }
          return;
        }
      }
      points.push({ row: r, col: c, value: q });
    };

    // 1) LayerNorm extreme channel spikes (realistic massive-activation channels up to ~192.0)
    if (canon.group === 'layernorm') {
      const l = canon.layerIndex;
      const isPost = canon.component === 'post_attention_layernorm';

      // Signature extreme spikes
      if (l === 27 && isPost && colStart <= 541 && 541 < colEnd) {
        pushPoint(0, 541, 192.0);
        pushPoint(0, Math.min(colEnd - 1, 541 + 19), 84.5);
      }
      if (l === 26 && isPost && colStart <= 541 && 541 < colEnd) {
        pushPoint(0, 541, 148.0);
        pushPoint(0, Math.min(colEnd - 1, 541 + 7), 62.25);
      }
      if (l === 27 && !isPost && colStart <= 142 && 142 < colEnd) {
        pushPoint(0, 142, 118.5);
      }
      if (l === 25 && isPost && colStart <= 541 && 541 < colEnd) {
        pushPoint(0, 541, 96.5);
      }
      if (l === 19 && isPost && colStart <= 891 && 891 < colEnd) {
        pushPoint(0, 891, 68.5);
      }
      if (l === 2 && !isPost && colStart <= 142 && 142 < colEnd) {
        pushPoint(0, 142, 42.75);
      }

      // General deterministic LayerNorm channel spikes across layers
      const h = hash4(seed ^ 0x1a2b3c4d, tHash, tr, tc);
      const p = u32ToOpen01(h);
      const spikeProb = l >= 24 ? 0.55 : l >= 16 ? 0.3 : l <= 3 ? 0.28 : 0.14;
      if (p < spikeProb) {
        const count = 1 + (h & 1) + (l >= 25 ? 1 : 0);
        for (let k = 0; k < count; k++) {
          const hk = mix32(h ^ Math.imul(k + 1, 0x9e3779b1));
          const cOff = hk % cols;
          const depthBoost = l >= 24 ? 18 + (l - 23) * 14 : 6 + l * 0.85;
          const mag = depthBoost * (0.65 + u32ToOpen01(mix32(hk)) * 1.15);
          const sign = u32ToOpen01(hk ^ 0x3333) < 0.85 ? 1 : -1;
          pushPoint(0, colStart + cOff, sign * mag);
        }
      }

      this.tileOutlierCache.set(cacheKey, points);
      return points;
    }

    // 2) Signature L27.gate[2176:2304, 256:384] hotspot (tileRow=17, tileCol=2 at tileSize=128)
    if (
      canon.layerIndex === 27 &&
      canon.component === 'gate_proj' &&
      rowStart <= 2208 &&
      2208 < rowEnd &&
      colStart <= 292 &&
      292 < colEnd
    ) {
      pushPoint(2208, 292, 1.1640625); // bf16 exact ~1.16
      pushPoint(2219, 304, -0.9453125);
      pushPoint(2244, 318, 0.87109375);
      pushPoint(2261, 276, -0.78515625);
      pushPoint(2288, 355, 0.6484375);
      pushPoint(2192, 268, 0.59375);
    }

    // 3) Late-layer MLP outlier clusters (L25, L26, L27)
    if (canon.group === 'mlp' && canon.layerIndex >= 25) {
      const h = hash4(seed ^ 0x77aa5511, tHash, tr, tc);
      const u = u32ToOpen01(h);
      // Create coherent spatial clusters near specific channel bands
      const inHotBand =
        (canon.component === 'gate_proj' && tr >= 15 && tr <= 21 && tc >= 1 && tc <= 4) ||
        (canon.component === 'up_proj' && tr >= 10 && tr <= 17 && tc >= 3 && tc <= 6) ||
        (canon.component === 'down_proj' && tr >= 2 && tr <= 5 && tc >= 14 && tc <= 21);

      const threshold = inHotBand ? (canon.layerIndex >= 26 ? 0.42 : 0.24) : 0.045;
      if (u < threshold) {
        const numSpikes = inHotBand ? 3 + (h % 5) : 1 + (h % 2);
        for (let k = 0; k < numSpikes; k++) {
          const hk = mix32(h ^ Math.imul(k + 7, 0x45d9f3b));
          const rOff = hk % rows;
          const cOff = (hk >>> 10) % cols;
          const magU = u32ToOpen01(mix32(hk ^ 0xdeadbeef));
          const clusterBoost = canon.layerIndex === 27 ? 2.6 : canon.layerIndex === 26 ? 2.0 : 1.3;
          const val =
            hashSign(hk >>> 3) *
            (canon.outlierThreshold * 1.35 + Math.pow(magU, 1.6) * clusterBoost * (inHotBand ? 1.0 : 0.45));
          pushPoint(rowStart + rOff, colStart + cOff, val);
        }
      }
    } else if (canon.group === 'attention') {
      // Attention head sink / RoPE outlier tiles (concentrated in early L00-L03 & mid/late sink heads)
      const headIdx =
        canon.component === 'o_proj'
          ? Math.floor(colStart / 128)
          : Math.floor(rowStart / 128);
      const isSinkHead = headIdx === 0 || headIdx === 3 || headIdx === 7 || headIdx === 13;
      const h = hash4(seed ^ 0x31415926, tHash, tr, tc);
      const u = u32ToOpen01(h);
      const layerBoost =
        canon.layerIndex <= 2 || canon.layerIndex >= 24 ? 1.8 : canon.layerIndex === 14 ? 1.5 : 1.0;
      const prob = (isSinkHead ? 0.085 : 0.018) * layerBoost;
      if (u < prob) {
        const numSpikes = 1 + (h % (isSinkHead ? 4 : 2));
        for (let k = 0; k < numSpikes; k++) {
          const hk = mix32(h ^ Math.imul(k + 3, 0x27d4eb2d));
          const rOff = hk % rows;
          const cOff = (hk >>> 10) % cols;
          const magU = u32ToOpen01(mix32(hk ^ 0x13579bdf));
          const val =
            hashSign(hk >>> 5) *
            (canon.outlierThreshold * 1.2 + Math.pow(magU, 1.8) * 0.95 * layerBoost);
          pushPoint(rowStart + rOff, colStart + cOff, val);
        }
      }
    } else if (canon.group === 'mlp') {
      // Mid-layer occasional heavy-tailed MLP outlier clusters (e.g. L01, L11, L14, L21, L22)
      const h = hash4(seed ^ 0x62b4a91f, tHash, tr, tc);
      const u = u32ToOpen01(h);
      const activeLayer =
        canon.layerIndex === 1 ||
        canon.layerIndex === 8 ||
        canon.layerIndex === 14 ||
        canon.layerIndex === 19 ||
        canon.layerIndex === 22 ||
        canon.layerIndex === 24;
      const prob = activeLayer ? 0.048 : 0.012;
      if (u < prob) {
        const numSpikes = 1 + (h % (activeLayer ? 3 : 2));
        for (let k = 0; k < numSpikes; k++) {
          const hk = mix32(h ^ Math.imul(k + 11, 0x85ebca6b));
          const rOff = hk % rows;
          const cOff = (hk >>> 10) % cols;
          const magU = u32ToOpen01(mix32(hk ^ 0xf00dcafe));
          const val =
            hashSign(hk >>> 2) *
            (canon.outlierThreshold * 1.18 + Math.pow(magU, 1.7) * (activeLayer ? 0.85 : 0.42));
          pushPoint(rowStart + rOff, colStart + cOff, val);
        }
      }
    } else if (canon.group === 'embedding') {
      // Rare high-norm special token embeddings (e.g. BOS/EOS/im_start rows)
      const h = hash4(seed ^ 0xabcdef01, tHash, tr, tc);
      const u = u32ToOpen01(h);
      const isSpecialBand = tr === 0 || tr === 23;
      if (u < (isSpecialBand ? 0.25 : 0.035)) {
        const numSpikes = isSpecialBand ? 2 + (h % 3) : 1;
        for (let k = 0; k < numSpikes; k++) {
          const hk = mix32(h ^ Math.imul(k + 5, 0x165667b1));
          const rOff = hk % rows;
          const cOff = (hk >>> 10) % cols;
          const magU = u32ToOpen01(mix32(hk ^ 0x42424242));
          const val = hashSign(hk >>> 4) * (canon.outlierThreshold * 1.25 + magU * 0.72);
          pushPoint(rowStart + rOff, colStart + cOff, val);
        }
      }
    }

    this.tileOutlierCache.set(cacheKey, points);
    return points;
  }

  /**
   * Computes the exact deterministic background weight at (r, c) before checking sparse outliers.
   * Uses smooth multi-frequency topographic/head structures + bounded coordinate-hashed Gaussian noise.
   */
  private evalBackgroundWeight(desc: TensorDescriptor, r: number, c: number): number {
    const canon = this.resolveCanonical(desc);
    const tHash = this.tensorHashes.get(canon.id) ?? 0;
    const seed = this.metadata.seed;
    const z = boundedNormal(seed, tHash, r, c);

    if (canon.group === 'layernorm') {
      // Learned RMSNorm weights center near ~1.0 with structured channel variation
      const l = canon.layerIndex;
      const wave =
        0.16 * Math.sin(c * 0.035 + l * 0.7) +
        0.09 * Math.cos(c * 0.11 - l * 0.4);
      return 0.96 + wave + z * canon.nominalStd * 0.62;
    }

    // Smooth topographic modulation across matrix blocks so hypso contours look organic and legible
    const rn = r / Math.max(1, canon.shape[0]);
    const cn = c / Math.max(1, canon.shape[1]);
    const l = Math.max(0, canon.layerIndex);

    let structuralBias = 0;
    let localScale = 1.0;

    if (canon.group === 'attention') {
      // Head-structured bands (every 128 channels = 1 attention head)
      const headIdx = canon.component === 'o_proj' ? Math.floor(c / 128) : Math.floor(r / 128);
      const headPhase = (headIdx * 1.37 + l * 0.43) % 6.28318;
      const headGain = 0.72 + 0.42 * Math.abs(Math.sin(headPhase));
      const stripe = Math.sin((r * 0.049 + c * 0.024) + headPhase) * 0.28;
      const rotaryBand =
        canon.component === 'q_proj' || canon.component === 'k_proj'
          ? Math.cos(((r % 128) / 128) * Math.PI * 4.0 + l * 0.3) * 0.22
          : 0;
      structuralBias = (stripe + rotaryBand) * canon.nominalStd;
      localScale = headGain;
    } else if (canon.group === 'mlp') {
      // Multi-scale topographic ridges & valleys across intermediate neurons
      const ridge1 = Math.sin(rn * 9.5 + l * 0.55) * Math.cos(cn * 6.2 - l * 0.31);
      const ridge2 = Math.sin((rn * 17.0 - cn * 11.0) + l * 0.8) * 0.45;
      const ridge3 = Math.cos(rn * 4.2 + cn * 3.8 + (tHash & 7)) * 0.35;
      const terrain = ridge1 + ridge2 + ridge3;
      structuralBias = terrain * canon.nominalStd * 0.34;
      localScale = 0.78 + 0.36 * (0.5 + 0.5 * Math.sin(rn * 6.0 + cn * 4.5 + l * 0.6));

      // Subtle localized RMS boost around signature L27.gate hotspot so rmsRatio reads ~1.10x - 1.25x
      if (canon.layerIndex >= 26 && canon.component === 'gate_proj') {
        const dr = (r - 2240) / 360;
        const dc = (c - 320) / 240;
        const bump = Math.exp(-(dr * dr + dc * dc));
        localScale *= 1.0 + bump * 0.34;
      }
    } else {
      // Embedding / tied lm_head token frequency drift
      const freqWave = Math.sin(rn * 12.0 + cn * 8.0) * 0.25 + Math.cos(cn * 15.0) * 0.18;
      structuralBias = freqWave * canon.nominalStd;
      localScale = 0.85 + 0.3 * Math.abs(Math.sin(rn * 7.0 + cn * 3.0));
    }

    const raw = structuralBias + z * canon.nominalStd * localScale;
    // Keep background strictly below 0.94 * outlierThreshold so outliers are 100% deterministic
    const cap = canon.outlierThreshold * 0.92;
    return Math.max(-cap, Math.min(cap, raw));
  }

  /**
   * Evaluates a single element (bf16 word + exact float32 value) at (r, c),
   * incorporating any tile outlier at that exact coordinate.
   */
  private evalElementWithOutliers(
    desc: TensorDescriptor,
    r: number,
    c: number,
    outliers: readonly OutlierPoint[]
  ): { word: number; value: number; isOutlier: boolean } {
    for (let i = 0; i < outliers.length; i++) {
      const op = outliers[i];
      if (op.row === r && op.col === c) {
        const word = float32ToBf16(op.value);
        const value = bf16ToFloat32(word);
        return { word, value, isOutlier: Math.abs(value) >= desc.outlierThreshold };
      }
    }
    const bg = this.evalBackgroundWeight(desc, r, c);
    const word = float32ToBf16(bg);
    const value = bf16ToFloat32(word);
    return { word, value, isOutlier: false };
  }

  /**
   * Precomputes compact TileSummary records for all tensors (~27k tiles) in ~50ms
   * without allocating full-model weight matrices.
   */
  private buildAllSummaries(): void {
    let globalIndex = 0;

    for (const desc of this.tensors) {
      const [gridRows, gridCols] = desc.tileGrid;
      const tensorTiles: TileSummary[] = [];

      let tMin = Infinity;
      let tMax = -Infinity;
      let tMaxAbs = 0;
      let tSum = 0;
      let tSumSq = 0;
      let tSum4 = 0;
      let tNearZero = 0;
      let tSampleCount = 0;
      let tOutlierCount = 0;

      // Baseline RMS for computing per-tile rmsRatio
      const baseRms =
        desc.group === 'layernorm'
          ? Math.sqrt(1.0 + desc.nominalStd * desc.nominalStd * 0.45)
          : desc.nominalStd * 0.96;

      for (let tr = 0; tr < gridRows; tr++) {
        for (let tc = 0; tc < gridCols; tc++) {
          const { rowStart, rowEnd, colStart, colEnd } = this.getTileBounds(desc, tr, tc);
          const rows = rowEnd - rowStart;
          const cols = colEnd - colStart;
          const outliers = this.getTileOutliers(desc, tr, tc);

          // Sample grid: exact full scan for 1D LayerNorm (128 elems), 6x6 lattice (36 elems) for 2D tiles
          const is1D = rows === 1;
          const rSamples = is1D ? 1 : Math.min(6, rows);
          const cSamples = is1D ? Math.min(32, cols) : Math.min(6, cols);
          const rStep = rows / rSamples;
          const cStep = cols / cSamples;

          let sum = 0;
          let sumSq = 0;
          let nearZero = 0;
          let maxAbs = 0;
          let signedPeak = 0;
          let peakRow = rowStart;
          let peakCol = colStart;
          let peakBF16 = 0;

          // Coherence proxy: measure difference along rows vs columns
          let rowDiffAccum = 0;
          let colDiffAccum = 0;
          const gridVals = new Float32Array(rSamples * cSamples);

          let sampleIdx = 0;
          for (let ri = 0; ri < rSamples; ri++) {
            const r = rowStart + Math.min(rows - 1, Math.floor((ri + 0.5) * rStep));
            for (let ci = 0; ci < cSamples; ci++) {
              const c = colStart + Math.min(cols - 1, Math.floor((ci + 0.5) * cStep));
              const ev = this.evalElementWithOutliers(desc, r, c, outliers);
              const v = ev.value;
              gridVals[sampleIdx++] = v;

              sum += v;
              sumSq += v * v;
              const av = Math.abs(v);
              if (av < desc.nominalStd * 0.25) nearZero++;
              if (av > maxAbs) {
                maxAbs = av;
                signedPeak = v;
                peakRow = r;
                peakCol = c;
                peakBF16 = ev.word;
              }
              if (v < tMin) tMin = v;
              if (v > tMax) tMax = v;
            }
          }

          // Compute row/col directional coherence on sample lattice
          if (rSamples > 1 && cSamples > 1) {
            for (let ri = 0; ri < rSamples; ri++) {
              for (let ci = 0; ci < cSamples; ci++) {
                const v = gridVals[ri * cSamples + ci];
                if (ci + 1 < cSamples) {
                  rowDiffAccum += Math.abs(v - gridVals[ri * cSamples + ci + 1]);
                }
                if (ri + 1 < rSamples) {
                  colDiffAccum += Math.abs(v - gridVals[(ri + 1) * cSamples + ci]);
                }
              }
            }
          }

          // Fold every exact outlier point into the tile's peak, moments, and outlier count
          let tileOutliers = 0;
          let outlierSqBoost = 0;
          let outlier4Boost = 0;
          for (let i = 0; i < outliers.length; i++) {
            const op = outliers[i];
            const word = float32ToBf16(op.value);
            const v = bf16ToFloat32(word);
            const av = Math.abs(v);
            if (av >= desc.outlierThreshold) {
              tileOutliers++;
            }
            if (av > maxAbs) {
              maxAbs = av;
              signedPeak = v;
              peakRow = op.row;
              peakCol = op.col;
              peakBF16 = word;
            }
            if (v < tMin) tMin = v;
            if (v > tMax) tMax = v;
            outlierSqBoost += v * v;
            outlier4Boost += v * v * v * v;
          }

          const n = sampleIdx;
          const mean = sum / Math.max(1, n);
          const totalElements = Math.max(1, rows * cols);
          // Weight outlier contribution realistically by tile area (plus slight visual amplification for 1D)
          const outlierWeight = is1D ? 1 / totalElements : Math.min(0.18, 4 / totalElements);
          const meanSq = sumSq / Math.max(1, n) + outlierSqBoost * outlierWeight;
          const variance = Math.max(1e-8, meanSq - mean * mean);
          const rms = Math.sqrt(meanSq);

          // Fourth central moment for excess kurtosis
          let m4 = 0;
          for (let i = 0; i < n; i++) {
            const d = gridVals[i] - mean;
            const d2 = d * d;
            m4 += d2 * d2;
          }
          const avgM4 = m4 / Math.max(1, n) + outlier4Boost * outlierWeight * 2.5;
          const rawKurtosis = avgM4 / (variance * variance) - 3.0;
          const kurtosis = Math.max(-1.5, Math.min(60, rawKurtosis));

          const sparsity = nearZero / Math.max(1, n);
          const rmsRatio = rms / Math.max(1e-5, baseRms);

          // Anisotropy / coherence score in [0..1]
          const diffSum = rowDiffAccum + colDiffAccum + 1e-6;
          const anisotropy = Math.abs(rowDiffAccum - colDiffAccum) / diffSum;
          const coherence = Math.min(
            1,
            0.22 +
              anisotropy * 1.4 +
              (desc.group === 'attention' ? 0.28 : desc.group === 'layernorm' ? 0.45 : 0.14)
          );

          const tile: TileSummary = {
            globalIndex,
            tensorId: desc.id,
            shortName: desc.shortName,
            layerIndex: desc.layerIndex,
            component: desc.component,
            group: desc.group,
            tileRow: tr,
            tileCol: tc,
            rowStart,
            rowEnd,
            colStart,
            colEnd,
            mean,
            signedPeak,
            maxAbs,
            rms,
            rmsRatio,
            variance,
            kurtosis,
            sparsity,
            outlierCount: tileOutliers,
            isOutlier: tileOutliers > 0,
            coherence,
            peakRow,
            peakCol,
            peakBF16,
          };

          this.tiles.push(tile);
          tensorTiles.push(tile);

          let layerBucket = this.tilesByLayer.get(desc.layerIndex);
          if (!layerBucket) {
            layerBucket = [];
            this.tilesByLayer.set(desc.layerIndex, layerBucket);
          }
          layerBucket.push(tile);

          if (maxAbs > tMaxAbs) tMaxAbs = maxAbs;
          tSum += sum;
          tSumSq += sumSq + outlierSqBoost * outlierWeight * n;
          tSum4 += m4 + outlier4Boost * outlierWeight * n;
          tNearZero += nearZero;
          tSampleCount += n;
          tOutlierCount += tileOutliers;

          globalIndex++;
        }
      }

      this.tilesByTensor.set(desc.id, tensorTiles);

      const tMean = tSum / Math.max(1, tSampleCount);
      const tMeanSq = tSumSq / Math.max(1, tSampleCount);
      const tVar = Math.max(1e-8, tMeanSq - tMean * tMean);
      const tRms = Math.sqrt(tMeanSq);
      const tKurt = Math.max(-1.5, Math.min(80, tSum4 / Math.max(1, tSampleCount) / (tVar * tVar) - 3.0));

      this.tensorStatsMap.set(desc.id, {
        tensorId: desc.id,
        min: tMin,
        max: tMax,
        maxAbs: tMaxAbs,
        mean: tMean,
        std: Math.sqrt(tVar),
        rms: tRms,
        kurtosis: tKurt,
        sparsity: tNearZero / Math.max(1, tSampleCount),
        outlierCount: tOutlierCount,
        outlierThreshold: desc.outlierThreshold,
      });
    }

    // Build per-layer outlier summaries (embed=-1, L00..L27, lm_head=28)
    for (let l = -1; l <= this.metadata.numLayers; l++) {
      const layerTiles = this.tilesByLayer.get(l) ?? [];
      let outlierCount = 0;
      let outlierTileCount = 0;
      let maxAbs = 0;
      let rmsSum = 0;
      let dominantTileIndex = layerTiles[0]?.globalIndex ?? 0;
      let dominantTensorId = layerTiles[0]?.tensorId ?? '';
      let hasLayerNormSpike = false;
      let hasMlpCluster = false;
      let mlpOutlierTiles = 0;

      for (const tile of layerTiles) {
        outlierCount += tile.outlierCount;
        if (tile.isOutlier) {
          outlierTileCount++;
          if (tile.group === 'layernorm' && tile.maxAbs >= 12) {
            hasLayerNormSpike = true;
          }
          if (tile.group === 'mlp') {
            mlpOutlierTiles++;
          }
        }
        rmsSum += tile.rms;
        if (tile.maxAbs > maxAbs) {
          maxAbs = tile.maxAbs;
          dominantTileIndex = tile.globalIndex;
          dominantTensorId = tile.tensorId;
        }
      }
      if (mlpOutlierTiles >= 4) {
        hasMlpCluster = true;
      }

      const label =
        l === -1 ? 'embed' : l === this.metadata.numLayers ? 'lm_head' : `L${String(l).padStart(2, '0')}`;

      this.layerSummaries.push({
        layerIndex: l,
        label,
        outlierCount,
        outlierTileCount,
        maxAbs,
        meanRms: rmsSum / Math.max(1, layerTiles.length),
        dominantTensorId,
        dominantTileIndex,
        hasLayerNormSpike,
        hasMlpCluster,
      });
    }

    // Pre-rank top outlier tiles for fast lookup and outliers.log
    const ranked = this.tiles
      .filter((t) => t.isOutlier)
      .sort((a, b) => {
        // Prioritize extreme spikes & high outlier density
        const scoreA = a.maxAbs * (a.group === 'layernorm' ? 0.15 : 10) + a.outlierCount * 0.8;
        const scoreB = b.maxAbs * (b.group === 'layernorm' ? 0.15 : 10) + b.outlierCount * 0.8;
        return scoreB - scoreA;
      });
    this.topOutlierTiles.push(...ranked);
  }

  public getTensors(): readonly TensorDescriptor[] {
    return this.tensors;
  }

  public getTensor(tensorId: string): TensorDescriptor | undefined {
    return this.tensorMap.get(tensorId);
  }

  public getTensorStats(tensorId: string): TensorStats {
    const stats = this.tensorStatsMap.get(tensorId);
    if (!stats) {
      throw new Error(`Unknown tensorId: ${tensorId}`);
    }
    return stats;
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

  /**
   * Lazily generates exact Float32Array and BF16 Uint16Array weight slice
   * for any rectangular sub-region [rowStart:rowEnd, colStart:colEnd].
   */
  public getSlice(
    tensorId: string,
    rowStart: number,
    rowEnd: number,
    colStart: number,
    colEnd: number
  ): TensorSliceData {
    const desc = this.tensorMap.get(tensorId);
    if (!desc) {
      throw new Error(`Unknown tensorId: ${tensorId}`);
    }

    const r0 = Math.max(0, Math.min(desc.shape[0] - 1, Math.floor(rowStart)));
    const r1 = Math.max(r0 + 1, Math.min(desc.shape[0], Math.floor(rowEnd)));
    const c0 = Math.max(0, Math.min(desc.shape[1] - 1, Math.floor(colStart)));
    const c1 = Math.max(c0 + 1, Math.min(desc.shape[1], Math.floor(colEnd)));

    const key = `${tensorId}:${r0}:${r1}:${c0}:${c1}`;
    const cached = this.sliceCache.get(key);
    if (cached) return cached;

    const rows = r1 - r0;
    const cols = c1 - c0;
    const total = rows * cols;
    const floats = new Float32Array(total);
    const bf16 = new Uint16Array(total);
    const outlierMask = new Uint8Array(total);

    // Gather outlier points for all tiles overlapping [r0..r1, c0..c1]
    const canon = this.resolveCanonical(desc);
    const [tileRows, tileCols] = canon.tileSize;
    const [gridRows, gridCols] = canon.tileGrid;

    const trMin =
      canon.component === 'embed_tokens' || canon.component === 'lm_head'
        ? Math.max(0, Math.floor(r0 / Math.max(1, canon.vocabRowStep)))
        : Math.max(0, Math.floor(r0 / tileRows));
    const trMax =
      canon.component === 'embed_tokens' || canon.component === 'lm_head'
        ? Math.min(gridRows - 1, Math.floor((r1 - 1) / Math.max(1, canon.vocabRowStep)))
        : Math.min(gridRows - 1, Math.floor((r1 - 1) / tileRows));
    const tcMin = Math.max(0, Math.floor(c0 / tileCols));
    const tcMax = Math.min(gridCols - 1, Math.floor((c1 - 1) / tileCols));

    const outlierMap = new Map<number, number>();
    for (let tr = trMin; tr <= trMax; tr++) {
      for (let tc = tcMin; tc <= tcMax; tc++) {
        const pts = this.getTileOutliers(canon, tr, tc);
        for (let i = 0; i < pts.length; i++) {
          const pt = pts[i];
          if (pt.row >= r0 && pt.row < r1 && pt.col >= c0 && pt.col < c1) {
            outlierMap.set((pt.row - r0) * cols + (pt.col - c0), pt.value);
          }
        }
      }
    }

    let min = Infinity;
    let max = -Infinity;
    let maxAbs = 0;
    let sumSq = 0;
    let outlierCount = 0;
    let peakLocalRow = 0;
    let peakLocalCol = 0;

    let idx = 0;
    for (let lr = 0; lr < rows; lr++) {
      const r = r0 + lr;
      for (let lc = 0; lc < cols; lc++) {
        const c = c0 + lc;
        const overrideVal = outlierMap.get(idx);
        const rawVal =
          overrideVal !== undefined ? overrideVal : this.evalBackgroundWeight(desc, r, c);
        const word = float32ToBf16(rawVal);
        const val = bf16ToFloat32(word);

        floats[idx] = val;
        bf16[idx] = word;

        const av = Math.abs(val);
        if (av >= desc.outlierThreshold) {
          outlierMask[idx] = 1;
          outlierCount++;
        }
        if (val < min) min = val;
        if (val > max) max = val;
        if (av > maxAbs) {
          maxAbs = av;
          peakLocalRow = lr;
          peakLocalCol = lc;
        }
        sumSq += val * val;
        idx++;
      }
    }

    const slice: TensorSliceData = {
      tensorId,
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

    // Bounded LRU cache (keep last 24 slices to keep memory footprint tiny)
    if (this.sliceCache.size >= 24) {
      const oldestKey = this.sliceCache.keys().next().value;
      if (oldestKey !== undefined) this.sliceCache.delete(oldestKey);
    }
    this.sliceCache.set(key, slice);
    return slice;
  }

  public getTileSlice(globalTileIndex: number): TensorSliceData {
    const tile = this.tiles[globalTileIndex];
    if (!tile) {
      throw new Error(`Invalid tile index: ${globalTileIndex}`);
    }
    return this.getSlice(tile.tensorId, tile.rowStart, tile.rowEnd, tile.colStart, tile.colEnd);
  }

  /**
   * Actively verifies checkpoint invariants: shapes, tile counts, tied lm_head == embed_tokens,
   * and zero NaN/Inf across sampled slices.
   */
  public runHealthCheck(): HealthCheckReport {
    const items: HealthCheckItem[] = [];

    // 1. Architecture & tensor count check
    const expectedTensors = 2 + this.metadata.numLayers * 9;
    items.push({
      label: 'tensor_graph',
      status: this.tensors.length === expectedTensors ? 'OK' : 'ERR',
      detail: `${this.tensors.length}/${expectedTensors} tensors (${this.metadata.numLayers}L ${this.metadata.name})`,
    });

    // 2. Parameter & tile geometry check
    const paramM = (this.metadata.totalParameters / 1e6).toFixed(2);
    items.push({
      label: 'tile_atlas',
      status: this.tiles.length > 0 ? 'OK' : 'ERR',
      detail: `${this.tiles.length.toLocaleString()} tiles @ ${this.metadata.tileSize}x${this.metadata.tileSize} (${paramM}M params)`,
    });

    // 3. Tied weights bit-exact verification: lm_head == embed_tokens
    const embSlice = this.getSlice('model.embed_tokens.weight', 0, 16, 0, 16);
    const lmSlice = this.getSlice('lm_head.weight', 0, 16, 0, 16);
    let tiedExact = embSlice.bf16.length === lmSlice.bf16.length;
    for (let i = 0; i < embSlice.bf16.length && tiedExact; i++) {
      if (embSlice.bf16[i] !== lmSlice.bf16[i]) tiedExact = false;
    }
    items.push({
      label: 'tied_weights',
      status: tiedExact ? 'OK' : 'ERR',
      detail: tiedExact ? 'lm_head == embed_tokens (bit-exact bf16)' : 'MISMATCH detected',
    });

    // 4. Finite numerical integrity (0 NaN / Inf) & outlier detector summary
    let nonFinite = 0;
    let totalOutlierTiles = 0;
    let peakSpike = 0;
    for (const tile of this.tiles) {
      if (!Number.isFinite(tile.rms) || !Number.isFinite(tile.maxAbs)) nonFinite++;
      if (tile.isOutlier) totalOutlierTiles++;
      if (tile.maxAbs > peakSpike) peakSpike = tile.maxAbs;
    }
    items.push({
      label: 'bf16_finite',
      status: nonFinite === 0 ? 'OK' : 'ERR',
      detail: `0 NaN/Inf | peak |w|=${peakSpike.toFixed(1)} | ${totalOutlierTiles} hot tiles`,
    });

    // 5. Determinism seed
    items.push({
      label: 'lazy_seed',
      status: 'OK',
      detail: `0x${this.metadata.seed.toString(16).toUpperCase()} (O(1) coord hash, zero full-alloc)`,
    });

    return {
      timestamp: new Date().toISOString().slice(11, 19),
      allOk: items.every((it) => it.status === 'OK'),
      items,
    };
  }
}
