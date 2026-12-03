import * as THREE from 'three';
import type {
  TemporalCheckpointPair,
  TensorCheckpointProvider,
  TensorComponentKind,
  TensorDescriptor,
  TileSummary,
} from '../data';

export type LayoutMode = 'wall' | 'spine' | 'curtain' | 'torus' | 'scatter';

export interface CameraPreset {
  position: [number, number, number];
  target: [number, number, number];
}

export interface LayoutAnchor {
  id: string;
  label: string;
  sublabel?: string;
  position: [number, number, number];
  layerIndex: number;
  kind: 'stage' | 'tensor';
}

export interface LayoutResult {
  positions: Float32Array;
  quaternions: Float32Array;
  scales: Float32Array;
  layerCenters: Map<number, [number, number, number]>;
  tensorCenters: Map<string, [number, number, number]>;
  defaultCamera: CameraPreset;
  /** Line segment pairs [x0,y0,z0, x1,y1,z1, ...] for architectural frames / conduits / axes */
  filamentPositions: Float32Array;
  /** Stage and tensor landmark labels */
  anchors: LayoutAnchor[];
  /** Indices of highest-change or outlier elements */
  outlierIndices: Int32Array;
}

const _quat = new THREE.Quaternion();
const _euler = new THREE.Euler();
const _up = new THREE.Vector3(0, 1, 0);
const _dir = new THREE.Vector3();
const _mat = new THREE.Matrix4();
const _xAxis = new THREE.Vector3();
const _yAxis = new THREE.Vector3();
const _zAxis = new THREE.Vector3();

function writePose(
  positions: Float32Array,
  quaternions: Float32Array,
  scales: Float32Array,
  idx: number,
  px: number,
  py: number,
  pz: number,
  q: THREE.Quaternion,
  sx: number,
  sy: number,
  sz: number
): void {
  const i3 = idx * 3;
  const i4 = idx * 4;
  positions[i3] = px;
  positions[i3 + 1] = py;
  positions[i3 + 2] = pz;
  quaternions[i4] = q.x;
  quaternions[i4 + 1] = q.y;
  quaternions[i4 + 2] = q.z;
  quaternions[i4 + 3] = q.w;
  scales[i3] = sx;
  scales[i3 + 1] = sy;
  scales[i3 + 2] = sz;
}

function pushRectFrame(
  filaments: number[],
  x0: number,
  x1: number,
  z0: number,
  z1: number,
  y: number
): void {
  filaments.push(x0, y, z0, x1, y, z0);
  filaments.push(x1, y, z0, x1, y, z1);
  filaments.push(x1, y, z1, x0, y, z1);
  filaments.push(x0, y, z1, x0, y, z0);
}

/** Local grid coordinates (in cell units) of an element inside a 2-block board (width ~147, depth ~73) */
function blockBoardLocalCoords(
  desc: TensorDescriptor,
  r: number,
  c: number
): { lx: number; lz: number; sw: number; sd: number } {
  const headGap = 0.85;
  let lx = 0;
  let lz = 0;
  let sw = 0.88;
  let sd = 0.88;

  switch (desc.component) {
    case 'input_layernorm':
      lx = desc.isBias ? 1.35 : 0.0;
      lz = 19.5 + c;
      sw = 0.84;
      sd = 0.86;
      break;
    case 'q_proj':
      if (desc.isBias) {
        lx = 3.8 + c;
        lz = 33.9;
      } else {
        lx = 3.8 + c;
        lz = r + (r >= 16 ? headGap : 0);
      }
      break;
    case 'k_proj':
      if (desc.isBias) {
        lx = 38.2 + c;
        lz = 33.9;
      } else {
        lx = 38.2 + c;
        lz = r + (r >= 16 ? headGap : 0);
      }
      break;
    case 'v_proj':
      if (desc.isBias) {
        lx = 3.8 + c;
        lz = 71.7;
      } else {
        lx = 3.8 + c;
        lz = 37.8 + r + (r >= 16 ? headGap : 0);
      }
      break;
    case 'o_proj':
      if (desc.isBias) {
        lx = 38.2 + c + (c >= 16 ? headGap : 0);
        lz = 71.7;
      } else {
        // o_proj input columns correspond to Head 0 [0..15] and Head 1 [16..31]
        lx = 38.2 + c + (c >= 16 ? headGap : 0);
        lz = 37.8 + r;
      }
      break;
    case 'post_attention_layernorm':
      lx = desc.isBias ? 74.85 : 73.5;
      lz = 19.5 + c;
      sw = 0.84;
      sd = 0.86;
      break;
    case 'mlp_in':
    case 'gate_proj':
    case 'up_proj':
      if (desc.isBias) {
        lx = 110.9;
        lz = 4.2 + c;
      } else {
        lx = 77.6 + c;
        lz = 4.2 + r;
      }
      break;
    case 'mlp_out':
    case 'down_proj':
      if (desc.isBias) {
        lx = 114.2 + c;
        lz = 69.8;
      } else {
        // Align mlp_feature (64 cols) along Z so hidden neuron k sits directly beside row k of mlp.0!
        lx = 114.2 + r;
        lz = 4.2 + c;
      }
      break;
    default:
      lx = c;
      lz = r;
      break;
  }

  return { lx, lz, sw, sd };
}

function finalizeTensorCenters(
  tiles: readonly TileSummary[],
  positions: Float32Array
): Map<string, [number, number, number]> {
  const sums = new Map<string, [number, number, number, number]>();
  for (let i = 0; i < tiles.length; i++) {
    const id = tiles[i].tensorId;
    let acc = sums.get(id);
    if (!acc) {
      acc = [0, 0, 0, 0];
      sums.set(id, acc);
    }
    const i3 = i * 3;
    acc[0] += positions[i3];
    acc[1] += positions[i3 + 1];
    acc[2] += positions[i3 + 2];
    acc[3] += 1;
  }
  const centers = new Map<string, [number, number, number]>();
  for (const [id, acc] of sums) {
    centers.set(id, [acc[0] / acc[3], acc[1] / acc[3], acc[2] / acc[3]]);
  }
  return centers;
}

/**
 * 1. LAYOUT WALL: Architectural Blueprint Table
 * Full 2-block transformer laid out left-to-right & back-to-front at 1:1 element resolution.
 * Every matrix row/col neighbor is a direct spatial neighbor; attention heads have a crisp seam;
 * MLP neurons align horizontally between mlp.0 and mlp.2.
 */
function buildWallLayout(provider: TensorCheckpointProvider): LayoutResult {
  const tiles = provider.getAllTiles();
  const tensors = provider.getTensors();
  const tensorMap = new Map<string, TensorDescriptor>();
  for (const d of tensors) tensorMap.set(d.id, d);

  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const anchors: LayoutAnchor[] = [];
  const filaments: number[] = [];
  const outlierList: number[] = [];

  const numLayers = provider.metadata.numLayers;
  const p = 0.24; // cell pitch
  const boardW = 147.2 * p; // ~35.3
  const boardD = 73.0 * p; // ~17.5
  const gapZ = 4.6;
  const totalD = numLayers * boardD + Math.max(0, numLayers - 1) * gapZ;
  const originX = -boardW * 0.5;
  const originZ = -totalD * 0.5;
  const idQuat = new THREE.Quaternion();
  const reliefUnit = 1.65;

  // Stage frames & centers for each transformer block
  for (let l = 0; l < numLayers; l++) {
    const bz = originZ + l * (boardD + gapZ);
    const by = (numLayers - 1 - l) * 0.65;
    layerCenters.set(l, [0, by + 0.5, bz + boardD * 0.5]);

    pushRectFrame(filaments, originX - 0.55, originX + boardW + 0.55, bz - 0.55, bz + boardD + 0.55, by - 0.04);
    // Attention sub-island outline
    pushRectFrame(
      filaments,
      originX + 3.1 * p,
      originX + 71.5 * p,
      bz - 0.25,
      bz + 72.5 * p,
      by - 0.03
    );
    // MLP sub-island outline
    pushRectFrame(
      filaments,
      originX + 76.9 * p,
      originX + 146.9 * p,
      bz + 3.5 * p,
      bz + 70.6 * p,
      by - 0.03
    );

    anchors.push({
      id: `stage-b${l}-attn`,
      label: `BLOCK ${l} · ATTENTION`,
      sublabel: 'q · k · v · o [32×32 · 2H]',
      position: [originX + 37.2 * p, by + 0.35, bz - 0.95],
      layerIndex: l,
      kind: 'stage',
    });
    anchors.push({
      id: `stage-b${l}-mlp`,
      label: `BLOCK ${l} · MLP`,
      sublabel: 'mlp.0 [64×32] → mlp.2 [32×64]',
      position: [originX + 111.5 * p, by + 0.35, bz - 0.95],
      layerIndex: l,
      kind: 'stage',
    });
  }

  // Left flanking Embeddings (layer -1)
  const embedX = originX - 10.6;
  const embedY = (numLayers - 1) * 0.45;
  const tokZ = -7.8;
  const posZ = 3.2;
  layerCenters.set(-1, [embedX + 16 * p, embedY + 0.5, 0]);
  pushRectFrame(filaments, embedX - 0.45, embedX + 32 * p + 0.45, tokZ - 0.45, tokZ + 32 * p + 0.45, embedY - 0.04);
  pushRectFrame(filaments, embedX - 0.45, embedX + 32 * p + 0.45, posZ - 0.45, posZ + 16 * p + 0.45, embedY - 0.04);

  anchors.push({
    id: 'stage-token',
    label: 'token.weight',
    sublabel: '[32×32]',
    position: [embedX + 16 * p, embedY + 0.35, tokZ - 0.9],
    layerIndex: -1,
    kind: 'tensor',
  });
  anchors.push({
    id: 'stage-pos',
    label: 'position.weight',
    sublabel: '[16×32]',
    position: [embedX + 16 * p, embedY + 0.35, posZ - 0.9],
    layerIndex: -1,
    kind: 'tensor',
  });

  // Right flanking Final Norm + Tied Output Head (layer = numLayers)
  const outX = originX + boardW + 3.2;
  const outY = 0;
  const outZ = -3.8;
  layerCenters.set(numLayers, [outX + 18 * p, outY + 0.5, 0]);
  pushRectFrame(filaments, outX + 1.8 - 0.45, outX + 1.8 + 32 * p + 0.45, outZ - 0.45, outZ + 32 * p + 0.45, outY - 0.04);

  anchors.push({
    id: 'stage-output',
    label: 'output.weight',
    sublabel: 'tied == token [32×32]',
    position: [outX + 1.8 + 16 * p, outY + 0.35, outZ - 0.9],
    layerIndex: numLayers,
    kind: 'tensor',
  });

  // Forward-pass flow conduits connecting Embed -> Block 0 -> Block 1 -> Output
  filaments.push(embedX + 32 * p + 0.55, embedY, -2.5, originX - 0.65, (numLayers - 1) * 0.65, originZ + boardD * 0.5);
  if (numLayers >= 2) {
    filaments.push(0, 0.65, originZ + boardD + 0.55, 0, 0, originZ + boardD + gapZ - 0.55);
  }
  filaments.push(originX + boardW + 0.65, 0, originZ + totalD - boardD * 0.5, outX - 0.3, outY, 0);

  for (let i = 0; i < n; i++) {
    const t = tiles[i];
    if (t.isOutlier) outlierList.push(i);
    const desc = tensorMap.get(t.tensorId)!;

    if (t.layerIndex === -1) {
      const isPos = desc.component === 'position_embedding';
      const px = embedX + t.tileCol * p;
      const pz = (isPos ? posZ : tokZ) + t.tileRow * p;
      writePose(positions, quaternions, scales, i, px, embedY, pz, idQuat, p * 0.88, reliefUnit, p * 0.88);
      continue;
    }

    if (t.layerIndex === numLayers) {
      if (desc.component === 'final_norm') {
        const px = outX + (desc.isBias ? 0.55 : 0.0);
        const pz = outZ + t.tileCol * p;
        writePose(positions, quaternions, scales, i, px, outY, pz, idQuat, p * 0.84, reliefUnit, p * 0.86);
      } else {
        const px = outX + 1.8 + t.tileCol * p;
        const pz = outZ + t.tileRow * p;
        writePose(positions, quaternions, scales, i, px, outY, pz, idQuat, p * 0.88, reliefUnit, p * 0.88);
      }
      continue;
    }

    const bz = originZ + t.layerIndex * (boardD + gapZ);
    const by = (numLayers - 1 - t.layerIndex) * 0.65;
    const { lx, lz, sw, sd } = blockBoardLocalCoords(desc, t.tileRow, t.tileCol);
    const px = originX + lx * p;
    const pz = bz + lz * p;
    writePose(positions, quaternions, scales, i, px, by, pz, idQuat, p * sw, reliefUnit, p * sd);
  }

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    tensorCenters: finalizeTensorCenters(tiles, positions),
    defaultCamera: {
      position: [0, 34, 42],
      target: [0, 0, 1],
    },
    filamentPositions: new Float32Array(filaments),
    anchors,
    outlierIndices: new Int32Array(outlierList),
  };
}

/**
 * 2. LAYOUT SPINE: Vertical Transformer Stack
 * Stacks Embeddings (top) -> Block 0 -> Block 1 -> Output (bottom) as floating sculptural decks.
 * Expanding a block fans its sub-tensors outward into labeled radial islands!
 */
function buildSpineLayout(
  provider: TensorCheckpointProvider,
  expandedLayer: number | null
): LayoutResult {
  const tiles = provider.getAllTiles();
  const tensors = provider.getTensors();
  const tensorMap = new Map<string, TensorDescriptor>();
  for (const d of tensors) tensorMap.set(d.id, d);

  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const anchors: LayoutAnchor[] = [];
  const filaments: number[] = [];
  const outlierList: number[] = [];

  const numLayers = provider.metadata.numLayers;
  const idQuat = new THREE.Quaternion();
  const p = 0.2;
  const deckW = 147.2 * p;
  const deckD = 73.0 * p;
  const reliefUnit = 1.45;

  const spacing = 9.5;
  const expandGap = 5.5;
  const mid = (numLayers - 1) * 0.5;
  const layerY = (l: number): number => {
    let y = (mid - l) * spacing;
    if (l === -1) y += 1.5;
    if (l === numLayers) y -= 1.5;
    if (expandedLayer !== null) {
      if (l < expandedLayer) y += expandGap;
      else if (l > expandedLayer) y -= expandGap;
    }
    return y;
  };

  for (let l = -1; l <= numLayers; l++) {
    const y = layerY(l);
    layerCenters.set(l, [0, y, 0]);
    const stageLabel =
      l === -1 ? 'STAGE 0 · EMBEDDINGS' : l === numLayers ? 'STAGE 3 · NORM + OUTPUT' : `STAGE ${l + 1} · BLOCK ${l}`;
    anchors.push({
      id: `spine-stage-${l}`,
      label: stageLabel,
      position: [l === -1 || l === numLayers ? -10.5 : -deckW * 0.5 - 1.2, y + 0.4, 0],
      layerIndex: l,
      kind: 'stage',
    });
  }

  // Vertical spine conduits
  for (let l = -1; l < numLayers; l++) {
    const y0 = layerY(l);
    const y1 = layerY(l + 1);
    for (const [cx, cz] of [
      [-5.5, -5.5],
      [5.5, -5.5],
      [5.5, 5.5],
      [-5.5, 5.5],
    ]) {
      filaments.push(cx, y0, cz, cx, y1, cz);
    }
  }

  // Radial expansion orbits when a block is zoomed/expanded
  const orbitMap: Partial<Record<TensorComponentKind, { angle: number; r: number; yOff: number }>> = {
    input_layernorm: { angle: Math.PI * 0.85, r: 9.5, yOff: 1.8 },
    q_proj: { angle: 0.25, r: 13.5, yOff: 1.4 },
    k_proj: { angle: 1.05, r: 13.5, yOff: 0.7 },
    v_proj: { angle: 1.85, r: 13.5, yOff: -0.7 },
    o_proj: { angle: 2.65, r: 13.5, yOff: -1.4 },
    post_attention_layernorm: { angle: -Math.PI * 0.15, r: 9.5, yOff: -1.8 },
    mlp_in: { angle: -1.15, r: 16.5, yOff: 0.8 },
    mlp_out: { angle: -2.15, r: 16.5, yOff: -0.8 },
  };

  if (expandedLayer !== null && expandedLayer >= 0 && expandedLayer < numLayers) {
    const cy = layerY(expandedLayer);
    const segs = 64;
    for (const ringR of [13.5, 16.5]) {
      for (let s = 0; s < segs; s++) {
        const a0 = (s / segs) * Math.PI * 2;
        const a1 = ((s + 1) / segs) * Math.PI * 2;
        filaments.push(Math.cos(a0) * ringR, cy, Math.sin(a0) * ringR, Math.cos(a1) * ringR, cy, Math.sin(a1) * ringR);
      }
    }
    for (const [comp, cfg] of Object.entries(orbitMap)) {
      if (!cfg) continue;
      const ox = Math.cos(cfg.angle) * cfg.r;
      const oz = Math.sin(cfg.angle) * cfg.r;
      filaments.push(0, cy, 0, ox, cy + cfg.yOff, oz);
      anchors.push({
        id: `spine-exp-${comp}`,
        label: `B${expandedLayer}.${comp.replace('_proj', '').replace('input_layernorm', 'ln1').replace('post_attention_layernorm', 'ln2')}`,
        position: [ox, cy + cfg.yOff + 1.6, oz],
        layerIndex: expandedLayer,
        kind: 'tensor',
      });
    }
  }

  for (let i = 0; i < n; i++) {
    const t = tiles[i];
    if (t.isOutlier) outlierList.push(i);
    const desc = tensorMap.get(t.tensorId)!;
    const cy = layerY(t.layerIndex);

    if (t.layerIndex === -1) {
      const isPos = desc.component === 'position_embedding';
      const px = (isPos ? 3.5 : -7.5) + t.tileCol * p;
      const pz = (t.tileRow - (isPos ? 8 : 16)) * p;
      writePose(positions, quaternions, scales, i, px, cy, pz, idQuat, p * 0.88, reliefUnit, p * 0.88);
      continue;
    }

    if (t.layerIndex === numLayers) {
      if (desc.component === 'final_norm') {
        const px = -5.4 + (desc.isBias ? 0.5 : 0);
        const pz = (t.tileCol - 16) * p;
        writePose(positions, quaternions, scales, i, px, cy, pz, idQuat, p * 0.85, reliefUnit, p * 0.85);
      } else {
        const px = -3.2 + t.tileCol * p;
        const pz = (t.tileRow - 16) * p;
        writePose(positions, quaternions, scales, i, px, cy, pz, idQuat, p * 0.88, reliefUnit, p * 0.88);
      }
      continue;
    }

    const isExpanded = expandedLayer === t.layerIndex;
    if (isExpanded) {
      const orb = orbitMap[desc.component];
      if (orb) {
        const ox = Math.cos(orb.angle) * orb.r;
        const oz = Math.sin(orb.angle) * orb.r;
        const [rows, cols] = desc.shape;
        const biasOff = desc.isBias ? rows * p * 0.5 + 1.2 : 0;
        const px = ox + (t.tileCol - cols * 0.5) * p;
        const pz = oz + (t.tileRow - rows * 0.5) * p + biasOff;
        writePose(positions, quaternions, scales, i, px, cy + orb.yOff, pz, idQuat, p * 0.88, reliefUnit * 1.15, p * 0.88);
        continue;
      }
    }

    const { lx, lz, sw, sd } = blockBoardLocalCoords(desc, t.tileRow, t.tileCol);
    const px = -deckW * 0.5 + lx * p;
    const pz = -deckD * 0.5 + lz * p;
    writePose(positions, quaternions, scales, i, px, cy, pz, idQuat, p * sw, reliefUnit, p * sd);
  }

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    tensorCenters: finalizeTensorCenters(tiles, positions),
    defaultCamera: {
      position: [26, 10, 38],
      target: [0, 0, 0],
    },
    filamentPositions: new Float32Array(filaments),
    anchors,
    outlierIndices: new Int32Array(outlierList),
  };
}

/**
 * 3. LAYOUT CURTAIN: Hanging Tapestry Gallery
 * Suspends the 2-block transformer vertically in a dramatic curved amphitheater arc.
 * Local +Y points radially inward so temporal relief billows cleanly off each hanging curtain.
 */
function buildCurtainLayout(provider: TensorCheckpointProvider): LayoutResult {
  const tiles = provider.getAllTiles();
  const tensors = provider.getTensors();
  const tensorMap = new Map<string, TensorDescriptor>();
  for (const d of tensors) tensorMap.set(d.id, d);

  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const anchors: LayoutAnchor[] = [];
  const filaments: number[] = [];
  const outlierList: number[] = [];

  const numLayers = provider.metadata.numLayers;
  const R = 21.0;
  const reliefUnit = 1.35;

  // Map every stage around a 210° curved gallery centered at -Z
  // Left wing: Embeddings (-175°..-142°), Block 0 (-135°..-92°), Block 1 (-88°..-45°), Right wing: Output (-38°..-5°)
  const stageArc = (layerIdx: number): [number, number] => {
    if (layerIdx === -1) return [-Math.PI * 0.96, -Math.PI * 0.78];
    if (layerIdx === numLayers) return [-Math.PI * 0.22, -Math.PI * 0.04];
    const span = Math.PI * 0.48;
    const start = -Math.PI * 0.74;
    const perBlock = span / Math.max(1, numLayers);
    return [start + layerIdx * perBlock + 0.03, start + (layerIdx + 1) * perBlock - 0.03];
  };

  for (let l = -1; l <= numLayers; l++) {
    const [a0, a1] = stageArc(l);
    const midA = (a0 + a1) * 0.5;
    layerCenters.set(l, [Math.cos(midA) * R, 0, Math.sin(midA) * R]);
    const topY = 9.4;
    const segs = 12;
    for (let s = 0; s < segs; s++) {
      const t0 = a0 + (s / segs) * (a1 - a0);
      const t1 = a0 + ((s + 1) / segs) * (a1 - a0);
      filaments.push(Math.cos(t0) * R, topY, Math.sin(t0) * R, Math.cos(t1) * R, topY, Math.sin(t1) * R);
    }
    filaments.push(Math.cos(a0) * R, topY, Math.sin(a0) * R, Math.cos(a0) * R, topY + 2.4, Math.sin(a0) * R);
    filaments.push(Math.cos(a1) * R, topY, Math.sin(a1) * R, Math.cos(a1) * R, topY + 2.4, Math.sin(a1) * R);

    anchors.push({
      id: `curtain-stage-${l}`,
      label: l === -1 ? 'EMBEDDINGS' : l === numLayers ? 'OUTPUT [TIED]' : `BLOCK ${l}`,
      position: [Math.cos(midA) * (R - 1.5), topY + 0.75, Math.sin(midA) * (R - 1.5)],
      layerIndex: l,
      kind: 'stage',
    });
  }

  // Helper: build quaternion where local +Y points radially INWARD (-cos θ, 0, -sin θ),
  // local +X is tangent along arc, local +Z is world +Y
  const setCurtainQuat = (theta: number, out: THREE.Quaternion) => {
    _yAxis.set(-Math.cos(theta), 0, -Math.sin(theta)).normalize(); // relief points inward toward viewer
    _zAxis.set(0, 1, 0);
    _xAxis.crossVectors(_yAxis, _zAxis).normalize();
    _mat.makeBasis(_xAxis, _yAxis, _zAxis);
    out.setFromRotationMatrix(_mat);
  };

  for (let i = 0; i < n; i++) {
    const t = tiles[i];
    if (t.isOutlier) outlierList.push(i);
    const desc = tensorMap.get(t.tensorId)!;
    const [a0, a1] = stageArc(t.layerIndex);

    let u = 0.5; // [0..1] along arc
    let y = 0; // vertical coordinate [-8..+8]
    let rOff = 0;

    if (t.layerIndex === -1) {
      if (desc.component === 'embed_tokens') {
        u = (t.tileCol + 0.5) / 32;
        y = 7.6 - t.tileRow * 0.34;
      } else {
        u = (t.tileCol + 0.5) / 32;
        y = -4.2 - t.tileRow * 0.34;
      }
    } else if (t.layerIndex === numLayers) {
      if (desc.component === 'final_norm') {
        u = (t.tileCol + 0.5) / 32;
        y = desc.isBias ? 8.1 : 8.6;
      } else {
        u = (t.tileCol + 0.5) / 32;
        y = 6.8 - t.tileRow * 0.42;
      }
    } else {
      const { lx, lz } = blockBoardLocalCoords(desc, t.tileRow, t.tileCol);
      u = lx / 147.2;
      y = 8.4 - (lz / 73.0) * 16.4;
      rOff = desc.group === 'mlp' ? 0.55 : desc.group === 'layernorm' ? -0.45 : 0;
    }

    const theta = a0 + u * (a1 - a0);
    const ripple = Math.sin(y * 0.4 + theta * 5.0) * 0.32;
    const rad = R + rOff + ripple;
    const px = Math.cos(theta) * rad;
    const pz = Math.sin(theta) * rad;

    setCurtainQuat(theta, _quat);
    writePose(positions, quaternions, scales, i, px, y, pz, _quat, 0.19, reliefUnit, 0.21);
  }

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    tensorCenters: finalizeTensorCenters(tiles, positions),
    defaultCamera: {
      position: [0, 6.5, 22],
      target: [0, 0, -14],
    },
    filamentPositions: new Float32Array(filaments),
    anchors,
    outlierIndices: new Int32Array(outlierList),
  };
}

/**
 * 4. LAYOUT TORUS: Concentric Cylindrical / Toroidal Core
 * Inner shell = LayerNorms, Middle shell = Attention, Outer shell = MLP.
 * Block 0 and Block 1 span opposite 180° arcs; Embeddings & Output form polar halos.
 */
function buildTorusLayout(provider: TensorCheckpointProvider): LayoutResult {
  const tiles = provider.getAllTiles();
  const tensors = provider.getTensors();
  const tensorMap = new Map<string, TensorDescriptor>();
  for (const d of tensors) tensorMap.set(d.id, d);

  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const anchors: LayoutAnchor[] = [];
  const filaments: number[] = [];
  const outlierList: number[] = [];

  const numLayers = provider.metadata.numLayers;
  const R_major = 15.0;
  const rLN = 2.1;
  const rAttn = 4.6;
  const rMLP = 8.2;
  const reliefUnit = 1.3;

  const segs = 72;
  for (const rRing of [R_major - rMLP, R_major, R_major + rMLP]) {
    for (let s = 0; s < segs; s++) {
      const a0 = (s / segs) * Math.PI * 2;
      const a1 = ((s + 1) / segs) * Math.PI * 2;
      filaments.push(Math.cos(a0) * rRing, 0, Math.sin(a0) * rRing, Math.cos(a1) * rRing, 0, Math.sin(a1) * rRing);
    }
  }

  for (let l = 0; l < numLayers; l++) {
    const theta = ((l + 0.5) / numLayers) * Math.PI * 2;
    layerCenters.set(l, [Math.cos(theta) * R_major, 0, Math.sin(theta) * R_major]);
    anchors.push({
      id: `torus-b${l}`,
      label: `BLOCK ${l}`,
      sublabel: 'inner LN · mid ATTN · outer MLP',
      position: [Math.cos(theta) * (R_major + rMLP + 1.4), 1.6, Math.sin(theta) * (R_major + rMLP + 1.4)],
      layerIndex: l,
      kind: 'stage',
    });
  }
  layerCenters.set(-1, [0, 7.6, 0]);
  layerCenters.set(numLayers, [0, -7.6, 0]);
  anchors.push({
    id: 'torus-emb',
    label: 'EMBEDDINGS',
    position: [0, 9.2, 0],
    layerIndex: -1,
    kind: 'stage',
  });
  anchors.push({
    id: 'torus-out',
    label: 'OUTPUT [TIED]',
    position: [0, -9.2, 0],
    layerIndex: numLayers,
    kind: 'stage',
  });

  const blockArc = (Math.PI * 2) / Math.max(1, numLayers);

  for (let i = 0; i < n; i++) {
    const t = tiles[i];
    if (t.isOutlier) outlierList.push(i);
    const desc = tensorMap.get(t.tensorId)!;

    if (t.layerIndex === -1 || t.layerIndex === numLayers) {
      const isEmbed = t.layerIndex === -1;
      const yBase = isEmbed ? 7.4 : -7.4;
      const isSecondary = desc.component === 'position_embedding' || desc.component === 'final_norm';
      const cols = desc.shape[1];
      const theta = ((t.tileCol + 0.5) / cols) * Math.PI * 2;
      const r = isSecondary ? 2.4 + t.tileRow * 0.16 : 4.2 + t.tileRow * 0.15;
      const px = Math.cos(theta) * r;
      const pz = Math.sin(theta) * r;
      _dir.set(0, isEmbed ? 1 : -1, 0);
      _quat.setFromUnitVectors(_up, _dir);
      writePose(positions, quaternions, scales, i, px, yBase, pz, _quat, 0.16, reliefUnit, 0.16);
      continue;
    }

    const baseTheta = t.layerIndex * blockArc;
    const usableArc = blockArc * 0.88;
    const padArc = blockArc * 0.06;
    let rMinor = rMLP;
    let u = 0.5;
    let phi = 0;

    switch (desc.component) {
      case 'input_layernorm':
        rMinor = rLN;
        u = desc.isBias ? 0.28 : 0.22;
        phi = (t.tileCol / 32) * Math.PI * 2;
        break;
      case 'post_attention_layernorm':
        rMinor = rLN;
        u = desc.isBias ? 0.78 : 0.72;
        phi = (t.tileCol / 32) * Math.PI * 2;
        break;
      case 'q_proj':
        rMinor = rAttn;
        u = desc.isBias ? 0.04 : 0.06 + (t.tileCol / 32) * 0.42;
        phi = desc.isBias ? (t.tileCol / 32) * Math.PI * 0.45 : (t.tileRow / 32) * Math.PI * 0.48;
        break;
      case 'k_proj':
        rMinor = rAttn;
        u = desc.isBias ? 0.52 : 0.54 + (t.tileCol / 32) * 0.42;
        phi = Math.PI * 0.5 + (desc.isBias ? (t.tileCol / 32) * 0.45 : (t.tileRow / 32) * 0.48) * Math.PI;
        break;
      case 'v_proj':
        rMinor = rAttn;
        u = desc.isBias ? 0.04 : 0.06 + (t.tileCol / 32) * 0.42;
        phi = Math.PI + (desc.isBias ? (t.tileCol / 32) * 0.45 : (t.tileRow / 32) * 0.48) * Math.PI;
        break;
      case 'o_proj':
        rMinor = rAttn;
        u = desc.isBias ? 0.52 : 0.54 + (t.tileRow / 32) * 0.42;
        phi = Math.PI * 1.5 + (desc.isBias ? (t.tileCol / 32) * 0.45 : (t.tileCol / 32) * 0.48) * Math.PI;
        break;
      case 'mlp_in':
        rMinor = rMLP;
        u = desc.isBias ? 0.04 : 0.06 + (t.tileCol / 32) * 0.42;
        phi = ((desc.isBias ? t.tileCol : t.tileRow) / 64) * Math.PI * 1.92;
        break;
      case 'mlp_out':
        rMinor = rMLP;
        u = desc.isBias ? 0.52 : 0.54 + (t.tileRow / 32) * 0.42;
        phi = ((desc.isBias ? t.tileCol * 2 : t.tileCol) / 64) * Math.PI * 1.92;
        break;
      default:
        break;
    }

    const theta = baseTheta + padArc + u * usableArc;
    const ringR = R_major + rMinor * Math.cos(phi);
    const px = Math.cos(theta) * ringR;
    const pz = Math.sin(theta) * ringR;
    const py = rMinor * Math.sin(phi);

    _dir.set(Math.cos(theta) * Math.cos(phi), Math.sin(phi), Math.sin(theta) * Math.cos(phi)).normalize();
    _quat.setFromUnitVectors(_up, _dir);

    const w = desc.group === 'mlp' ? 0.26 : desc.group === 'attention' ? 0.2 : 0.16;
    writePose(positions, quaternions, scales, i, px, py, pz, _quat, w, reliefUnit, w);
  }

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    tensorCenters: finalizeTensorCenters(tiles, positions),
    defaultCamera: {
      position: [26, 24, 34],
      target: [0, 0, 0],
    },
    filamentPositions: new Float32Array(filaments),
    anchors,
    outlierIndices: new Int32Array(outlierList),
  };
}

/**
 * 5. LAYOUT SCATTER: Temporal Phase-Space Cloud [A, Δ = B - A, Coherence]
 * X = original value A (signed, asinh-scaled)
 * Y = signed change B - A (asinh-scaled around Y=0 null-change plane)
 * Z = spatial neighborhood coherence [0..1] (incoherent spikes at -Z, coherent waves at +Z)
 */
function buildScatterLayout(
  provider: TensorCheckpointProvider,
  pair?: TemporalCheckpointPair
): LayoutResult {
  const tiles = provider.getAllTiles();
  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const anchors: LayoutAnchor[] = [];
  const outlierList: number[] = [];
  const layerSum = new Map<number, [number, number, number, number]>();

  const maxDeltaRef = pair ? Math.max(0.02, pair.summary.p95AbsDelta, pair.summary.globalMaxAbsDelta * 0.45) : 0.15;
  const isIdentical = pair?.summary.isIdentical ?? false;

  for (let i = 0; i < n; i++) {
    const t = tiles[i];
    const a = pair ? pair.valA[i] : t.mean;
    const d = pair ? pair.delta[i] : 0;
    const ad = pair ? pair.absDelta[i] : 0;
    const coh = pair ? pair.coherence[i] : t.coherence;
    const isFlip = pair ? pair.signFlip[i] === 1 : false;

    if (isFlip || ad > maxDeltaRef * 0.85) outlierList.push(i);

    // Tiny deterministic micro-jitter to prevent Z-fighting in identical/uniform sheets
    const j1 = (((i * 2654435761) >>> 0) / 4294967295 - 0.5) * 0.32;
    const j2 = ((((i + 17) * 2246822519) >>> 0) / 4294967295 - 0.5) * 0.12;
    const j3 = ((((i + 31) * 3266489917) >>> 0) / 4294967295 - 0.5) * 0.38;

    // X: signed state A (LayerNorm centered around 1.0 shifted softly so everything fits [-22, +22])
    const effA = t.group === 'layernorm' && a > 0.45 ? a - 1.0 : a;
    const px = Math.asinh(effA * 6.5) * 8.2 + j1;

    // Y: signed change Δ = B - A (0 plane = unchanged; identical states sit dead-flat at Y = 0!)
    const py = isIdentical ? 0 : Math.asinh((d / maxDeltaRef) * 2.8) * 9.5 + j2;

    // Z: spatial coherence [0..1] -> [-16..+16] (incoherent/sparse front-left, coherent back-right)
    const pz = isIdentical ? -14 + ((t.layerIndex + 1) / 4) * 28 + j3 : (coh - 0.5) * 32.0 + j3;

    _euler.set((i % 7) * 0.22, (i % 11) * 0.19, (i % 5) * 0.17);
    _quat.setFromEuler(_euler);

    const s = isFlip ? 0.34 : ad > 1e-5 ? 0.19 + Math.min(0.18, (ad / maxDeltaRef) * 0.14) : 0.14;
    writePose(positions, quaternions, scales, i, px, py, pz, _quat, s, s, s);

    const acc = layerSum.get(t.layerIndex) ?? [0, 0, 0, 0];
    const w = 1 + (ad / maxDeltaRef) * 4;
    acc[0] += px * w;
    acc[1] += py * w;
    acc[2] += pz * w;
    acc[3] += w;
    layerSum.set(t.layerIndex, acc);
  }

  for (const [l, acc] of layerSum) {
    layerCenters.set(l, [acc[0] / acc[3], acc[1] / acc[3], acc[2] / acc[3]]);
  }

  // Analytical 3D phase-space axes + Y=0 null-change plane + X=0 zero-value line
  const filaments: number[] = [];
  const xMin = -24,
    xMax = 24;
  const yMin = -18,
    yMax = 18;
  const zMin = -18,
    zMax = 18;

  // Outer axes
  filaments.push(xMin, yMin, zMin, xMax, yMin, zMin);
  filaments.push(xMin, yMin, zMin, xMin, yMax, zMin);
  filaments.push(xMin, yMin, zMin, xMin, yMin, zMax);

  // Y = 0 Null-Change Datum Plane grid
  for (let gx = xMin; gx <= xMax; gx += 6) {
    filaments.push(gx, 0, zMin, gx, 0, zMax);
  }
  for (let gz = zMin; gz <= zMax; gz += 6) {
    filaments.push(xMin, 0, gz, xMax, 0, gz);
  }
  // X = 0 vertical meridian (zero-value axis)
  filaments.push(0, yMin, zMin, 0, yMax, zMin);
  filaments.push(0, yMin, zMax, 0, yMax, zMax);

  anchors.push(
    { id: 'sc-x', label: 'X :: State A (signed) →', position: [25.5, 0, -18], layerIndex: 0, kind: 'stage' },
    { id: 'sc-y', label: 'Y :: Δ = B − A (+↑ / −↓)', position: [-24, 19.5, -18], layerIndex: 0, kind: 'stage' },
    { id: 'sc-z', label: 'Z :: Spatial Coherence (0 → 1) →', position: [-24, 0, 19.5], layerIndex: 0, kind: 'stage' },
    { id: 'sc-zero', label: 'Δ = 0 null-change plane', position: [19, 0.8, 17.5], layerIndex: 0, kind: 'stage' }
  );

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    tensorCenters: finalizeTensorCenters(tiles, positions),
    defaultCamera: {
      position: [30, 18, 36],
      target: [0, 0, 0],
    },
    filamentPositions: new Float32Array(filaments),
    anchors,
    outlierIndices: new Int32Array(outlierList),
  };
}

export function computeLayout(
  mode: LayoutMode,
  provider: TensorCheckpointProvider,
  expandedLayer: number | null = null,
  pair?: TemporalCheckpointPair
): LayoutResult {
  switch (mode) {
    case 'wall':
      return buildWallLayout(provider);
    case 'spine':
      return buildSpineLayout(provider, expandedLayer);
    case 'curtain':
      return buildCurtainLayout(provider);
    case 'torus':
      return buildTorusLayout(provider);
    case 'scatter':
      return buildScatterLayout(provider, pair);
  }
}
