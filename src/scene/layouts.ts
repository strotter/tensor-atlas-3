import * as THREE from 'three';
import type { TensorCheckpointProvider, TensorComponentKind, TileSummary } from '../data';

export type LayoutMode = 'wall' | 'spine' | 'curtain' | 'torus' | 'scatter';

export interface CameraPreset {
  position: [number, number, number];
  target: [number, number, number];
}

export interface LayoutResult {
  positions: Float32Array;
  quaternions: Float32Array;
  scales: Float32Array;
  layerCenters: Map<number, [number, number, number]>;
  defaultCamera: CameraPreset;
  /** Line segment pairs [x0,y0,z0, x1,y1,z1, ...] for architectural filaments / axes */
  filamentPositions: Float32Array;
  /** Outlier marker tile indices and their world box transforms */
  outlierIndices: Int32Array;
}

const _quat = new THREE.Quaternion();
const _euler = new THREE.Euler();
const _up = new THREE.Vector3(0, 1, 0);
const _dir = new THREE.Vector3();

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

/** Normalized elevation scalar [0..1+] from tile stats */
export function tileElevation(tile: TileSummary): number {
  if (tile.group === 'layernorm') {
    const excess = Math.max(0, tile.maxAbs - 1.2);
    return 0.25 + Math.log1p(excess * 0.35) * 0.42;
  }
  const base = Math.log1p(tile.maxAbs * 8.5) * 0.36;
  const rmsBoost = Math.max(0, tile.rmsRatio - 0.85) * 0.42;
  const spikeBoost = tile.isOutlier ? 0.35 + Math.log1p(tile.maxAbs) * 0.45 : 0;
  return base + rmsBoost + spikeBoost;
}

/**
 * 1. LAYOUT WALL: Hypsometric Terrain & Heightfield
 * Arranges 28 layers in a 4x7 terraced topographic mosaic table (L00 far back -> L27 foreground),
 * with embed_tokens and lm_head flanking the entry/exit.
 */
function buildWallLayout(provider: TensorCheckpointProvider): LayoutResult {
  const tiles = provider.getAllTiles();
  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const outlierList: number[] = [];

  const pitch = 0.25;
  const boardW = 47 * pitch; // ~11.75
  const boardD = 26 * pitch; // ~6.50
  const gapX = 1.85;
  const gapZ = 1.65;
  const colsPerRow = 4;
  const numRows = 7;

  const totalW = colsPerRow * boardW + (colsPerRow - 1) * gapX;
  const totalD = numRows * boardD + (numRows - 1) * gapZ;
  const originX = -totalW * 0.5;
  const originZ = -totalD * 0.5;

  const idQuat = new THREE.Quaternion();

  // Precompute layer board centers
  for (let l = 0; l < 28; l++) {
    const row = Math.floor(l / colsPerRow);
    const col = l % colsPerRow;
    const bx = originX + col * (boardW + gapX);
    const bz = originZ + row * (boardD + gapZ);
    // Subtle amphitheater terrace rise toward back rows so all 28 layers are visible at once
    const baseY = (numRows - 1 - row) * 0.55;
    layerCenters.set(l, [bx + boardW * 0.5, baseY + 0.8, bz + boardD * 0.5]);
  }
  layerCenters.set(-1, [originX - 4.2, (numRows - 1) * 0.55 + 0.6, originZ + boardD * 0.5]);
  layerCenters.set(28, [originX + totalW + 4.2, 0.6, originZ + totalD - boardD * 0.5]);

  const filaments: number[] = [];
  // Draw subtle board perimeter frames for each layer slab
  for (let l = 0; l < 28; l++) {
    const row = Math.floor(l / colsPerRow);
    const col = l % colsPerRow;
    const x0 = originX + col * (boardW + gapX) - 0.18;
    const x1 = x0 + boardW + 0.36;
    const z0 = originZ + row * (boardD + gapZ) - 0.18;
    const z1 = z0 + boardD + 0.36;
    const y = (numRows - 1 - row) * 0.55 - 0.04;
    filaments.push(x0, y, z0, x1, y, z0);
    filaments.push(x1, y, z0, x1, y, z1);
    filaments.push(x1, y, z1, x0, y, z1);
    filaments.push(x0, y, z1, x0, y, z0);
  }

  for (let i = 0; i < n; i++) {
    const t = tiles[i];
    if (t.isOutlier) outlierList.push(i);

    const elev = tileElevation(t);
    const h = Math.max(0.14, elev * 1.45);
    const signedShift = t.group === 'layernorm' ? 0 : Math.tanh(t.signedPeak * 1.4) * 0.14;

    if (t.layerIndex === -1 || t.layerIndex === 28) {
      // Flanking vertical slabs for embed_tokens (top-left) and lm_head (bottom-right)
      const isEmbed = t.layerIndex === -1;
      const baseX = isEmbed ? originX - 5.2 : originX + totalW + 2.2;
      const baseZ = isEmbed ? originZ : originZ + totalD - boardD;
      const baseY = isEmbed ? (numRows - 1) * 0.55 : 0;
      const px = baseX + t.tileCol * pitch;
      const pz = baseZ + t.tileRow * pitch;
      const py = baseY + h * 0.5 + signedShift;
      writePose(positions, quaternions, scales, i, px, py, pz, idQuat, pitch * 0.88, h, pitch * 0.88);
      continue;
    }

    const row = Math.floor(t.layerIndex / colsPerRow);
    const col = t.layerIndex % colsPerRow;
    const bx = originX + col * (boardW + gapX);
    const bz = originZ + row * (boardD + gapZ);
    const baseY = (numRows - 1 - row) * 0.55;

    // Pack 9 sub-matrices cleanly into a 47 x 26 tile board
    let lx = 0;
    let lz = 0;
    let sx = pitch * 0.88;
    let sz = pitch * 0.88;

    switch (t.component) {
      case 'input_layernorm':
        lx = 0;
        lz = t.tileCol * 2.0 + 0.5;
        sx = pitch * 0.72;
        sz = pitch * 1.65;
        break;
      case 'q_proj':
        lx = 1.5 + t.tileCol;
        lz = t.tileRow;
        break;
      case 'k_proj':
        lx = 10.2 + t.tileCol;
        lz = t.tileRow;
        break;
      case 'v_proj':
        lx = 10.2 + t.tileCol;
        lz = 8.6 + t.tileRow;
        break;
      case 'o_proj':
        lx = 1.5 + t.tileCol;
        lz = 17.5 + t.tileRow;
        break;
      case 'post_attention_layernorm':
        lx = 19.2;
        lz = t.tileCol * 2.0 + 0.5;
        sx = pitch * 0.72;
        sz = pitch * 1.65;
        break;
      case 'gate_proj':
        lx = 20.8 + t.tileCol;
        lz = t.tileRow;
        break;
      case 'up_proj':
        lx = 29.5 + t.tileCol;
        lz = t.tileRow;
        break;
      case 'down_proj':
        // Orient down_proj parallel to gate/up (24 depth x 8 width) for a crisp triple-ridge MLP slab
        lx = 38.2 + t.tileRow;
        lz = t.tileCol;
        break;
      default:
        break;
    }

    const px = bx + lx * pitch;
    const pz = bz + lz * pitch;
    const py = baseY + h * 0.5 + signedShift;
    writePose(positions, quaternions, scales, i, px, py, pz, idQuat, sx, h, sz);
  }

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    defaultCamera: {
      position: [26, 30, 44],
      target: [2, 1.5, 6],
    },
    filamentPositions: new Float32Array(filaments),
    outlierIndices: new Int32Array(outlierList),
  };
}

/**
 * 2. LAYOUT SPINE: Spherical Layer Pods
 * Embed crown at top, L00..L27 along vertical spine, lm_head at bottom.
 * When expandedLayer >= 0 (e.g. `:zoom layer 27`), that layer opens into 9 orbiting sub-shells!
 */
function buildSpineLayout(
  provider: TensorCheckpointProvider,
  expandedLayer: number | null
): LayoutResult {
  const tiles = provider.getAllTiles();
  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const outlierList: number[] = [];
  const filaments: number[] = [];

  const spacing = 2.05;
  const expandGap = 6.2;

  const layerY = (l: number): number => {
    // l in [-1..28], center around L13.5
    let y = (13.5 - l) * spacing;
    if (l === -1) y += 1.6;
    if (l === 28) y -= 1.6;
    if (expandedLayer !== null) {
      if (l < expandedLayer) y += expandGap;
      else if (l > expandedLayer) y -= expandGap;
    }
    return y;
  };

  for (let l = -1; l <= 28; l++) {
    layerCenters.set(l, [0, layerY(l), 0]);
  }

  // Spine structural filaments connecting pods + 4 telemetry conduits
  for (let l = -1; l < 28; l++) {
    const y0 = layerY(l);
    const y1 = layerY(l + 1);
    filaments.push(0, y0, 0, 0, y1, 0);
    for (let k = 0; k < 4; k++) {
      const a = (k * Math.PI) / 2 + Math.PI / 4;
      const r = 1.9;
      filaments.push(Math.cos(a) * r, y0, Math.sin(a) * r, Math.cos(a) * r, y1, Math.sin(a) * r);
    }
  }

  // Orbital sub-shell definitions when a layer is expanded
  const subShellMap: Record<
    TensorComponentKind,
    { angle: number; orbitR: number; shellR: number; yOff: number }
  > = {
    embed_tokens: { angle: 0, orbitR: 0, shellR: 3.4, yOff: 0 },
    lm_head: { angle: 0, orbitR: 0, shellR: 3.4, yOff: 0 },
    input_layernorm: { angle: 0, orbitR: 2.5, shellR: 0.72, yOff: 1.7 },
    post_attention_layernorm: { angle: Math.PI, orbitR: 2.5, shellR: 0.72, yOff: -1.7 },
    q_proj: { angle: 0.35, orbitR: 4.5, shellR: 1.25, yOff: 1.1 },
    k_proj: { angle: 1.65, orbitR: 4.5, shellR: 1.0, yOff: 0.6 },
    v_proj: { angle: 2.95, orbitR: 4.5, shellR: 1.0, yOff: -0.6 },
    o_proj: { angle: 4.35, orbitR: 4.5, shellR: 1.25, yOff: -1.1 },
    gate_proj: { angle: 0.9, orbitR: 8.2, shellR: 1.68, yOff: 0.45 },
    up_proj: { angle: 3.0, orbitR: 8.2, shellR: 1.68, yOff: -0.25 },
    down_proj: { angle: 5.1, orbitR: 8.2, shellR: 1.68, yOff: -0.45 },
  };

  if (expandedLayer !== null && expandedLayer >= 0 && expandedLayer < 28) {
    const cy = layerY(expandedLayer);
    const comps: TensorComponentKind[] = [
      'input_layernorm',
      'q_proj',
      'k_proj',
      'v_proj',
      'o_proj',
      'post_attention_layernorm',
      'gate_proj',
      'up_proj',
      'down_proj',
    ];
    for (const comp of comps) {
      const s = subShellMap[comp];
      const ox = Math.cos(s.angle) * s.orbitR;
      const oz = Math.sin(s.angle) * s.orbitR;
      filaments.push(0, cy, 0, ox, cy + s.yOff, oz);
    }
    // Add orbital ring lines at inner (4.5) & outer (8.2) radii
    const segs = 48;
    for (const ringR of [4.5, 8.2]) {
      for (let s = 0; s < segs; s++) {
        const a0 = (s / segs) * Math.PI * 2;
        const a1 = ((s + 1) / segs) * Math.PI * 2;
        filaments.push(
          Math.cos(a0) * ringR,
          cy,
          Math.sin(a0) * ringR,
          Math.cos(a1) * ringR,
          cy,
          Math.sin(a1) * ringR
        );
      }
    }
  }

  const goldenAngle = Math.PI * (3 - Math.sqrt(5));

  // Group tiles by layer for clean Fibonacci sphere indexing
  for (let l = -1; l <= 28; l++) {
    const layerTiles = provider.getTilesForLayer(l);
    const cy = layerY(l);
    const isExpanded = expandedLayer === l && l >= 0 && l < 28;

    if (l === -1 || l === 28) {
      // Radiant faceted crown / pedestal torus-dome for embed_tokens & lm_head
      const count = layerTiles.length;
      for (let k = 0; k < count; k++) {
        const t = layerTiles[k];
        if (t.isOutlier) outlierList.push(t.globalIndex);
        const u = t.tileRow / 24;
        const v = t.tileCol / 8;
        const theta = u * Math.PI * 2;
        const phi = (v - 0.5) * Math.PI * 0.72;
        const R = 3.2;
        const r = 1.05 + tileElevation(t) * 0.35;
        const px = (R + r * Math.cos(phi)) * Math.cos(theta);
        const pz = (R + r * Math.cos(phi)) * Math.sin(theta);
        const py = cy + r * Math.sin(phi);
        _dir.set(Math.cos(phi) * Math.cos(theta), Math.sin(phi), Math.cos(phi) * Math.sin(theta)).normalize();
        _quat.setFromUnitVectors(_up, _dir);
        const h = 0.16 + tileElevation(t) * 0.32;
        writePose(positions, quaternions, scales, t.globalIndex, px, py, pz, _quat, 0.24, h, 0.24);
      }
      continue;
    }

    if (isExpanded) {
      // Expand each sub-tensor into its own orbiting geodesic sub-shell!
      const byComp = new Map<TensorComponentKind, TileSummary[]>();
      for (const t of layerTiles) {
        let arr = byComp.get(t.component);
        if (!arr) {
          arr = [];
          byComp.set(t.component, arr);
        }
        arr.push(t);
      }

      for (const [comp, compTiles] of byComp) {
        const shell = subShellMap[comp];
        const cx = Math.cos(shell.angle) * shell.orbitR;
        const cz = Math.sin(shell.angle) * shell.orbitR;
        const sy = cy + shell.yOff;
        const m = compTiles.length;

        for (let k = 0; k < m; k++) {
          const t = compTiles[k];
          if (t.isOutlier) outlierList.push(t.globalIndex);

          const elev = tileElevation(t);
          if (t.group === 'layernorm') {
            // Equatorial halo ring for LayerNorm
            const a = (k / m) * Math.PI * 2;
            const r = shell.shellR + elev * 0.28;
            const px = cx + Math.cos(a) * r;
            const pz = cz + Math.sin(a) * r;
            _dir.set(Math.cos(a), 0, Math.sin(a)).normalize();
            _quat.setFromUnitVectors(_up, _dir);
            writePose(
              positions,
              quaternions,
              scales,
              t.globalIndex,
              px,
              sy,
              pz,
              _quat,
              0.24,
              0.25 + elev * 0.65,
              0.24
            );
          } else {
            // Fibonacci sphere sub-shell
            const yNorm = 1 - ((k + 0.5) / m) * 2;
            const rad = Math.sqrt(Math.max(0, 1 - yNorm * yNorm));
            const theta = goldenAngle * k;
            const nx = Math.cos(theta) * rad;
            const nz = Math.sin(theta) * rad;
            const r = shell.shellR + elev * 0.34;
            const px = cx + nx * r;
            const py = sy + yNorm * r;
            const pz = cz + nz * r;
            _dir.set(nx, yNorm, nz).normalize();
            _quat.setFromUnitVectors(_up, _dir);
            const tileW = m > 150 ? 0.25 : 0.23;
            const h = 0.14 + elev * 0.45;
            writePose(positions, quaternions, scales, t.globalIndex, px, py, pz, _quat, tileW, h, tileW);
          }
        }
      }
      continue;
    }

    // Standard collapsed spherical geodesic pod for layer l
    const m = layerTiles.length;
    const baseR = 1.18 + (l / 27) * 0.24;
    for (let k = 0; k < m; k++) {
      const t = layerTiles[k];
      if (t.isOutlier) outlierList.push(t.globalIndex);

      const elev = tileElevation(t);
      const yNorm = 1 - ((k + 0.5) / m) * 2;
      const rad = Math.sqrt(Math.max(0, 1 - yNorm * yNorm));
      const theta = goldenAngle * k + l * 0.37;
      const nx = Math.cos(theta) * rad;
      const nz = Math.sin(theta) * rad;
      const r = baseR + (t.group === 'layernorm' ? 0.16 : 0) + elev * 0.28;
      const px = nx * r;
      const py = cy + yNorm * r * 0.66; // slightly oblate geodesic pod so pods stack cleanly
      const pz = nz * r;

      _dir.set(nx, yNorm, nz).normalize();
      _quat.setFromUnitVectors(_up, _dir);
      const h = 0.1 + elev * 0.36;
      writePose(positions, quaternions, scales, t.globalIndex, px, py, pz, _quat, 0.135, h, 0.135);
    }
  }

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    defaultCamera: {
      position: [34, 4, 38],
      target: [0, 0, 0],
    },
    filamentPositions: new Float32Array(filaments),
    outlierIndices: new Int32Array(outlierList),
  };
}

/**
 * 3. LAYOUT CURTAIN: Hanging Tensor Ribbons
 * Suspends major projection matrices vertically like shimmering metallic tapestries
 * arranged in concentric curved amphitheater depth rings.
 */
function buildCurtainLayout(provider: TensorCheckpointProvider): LayoutResult {
  const tiles = provider.getAllTiles();
  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const outlierList: number[] = [];
  const filaments: number[] = [];

  // 4 concentric depth rings, 7 layers per ring, spanning a 240° grand gallery
  const ringRadii = [12.5, 19.5, 26.5, 33.5];
  const arcSpan = Math.PI * 1.45;
  const arcStart = -arcSpan * 0.5 - Math.PI * 0.5; // centered toward -Z so camera at +Z sees inside the gallery

  const ribbonH = 0.34;
  const ribbonW = 0.22;

  for (let l = 0; l < 28; l++) {
    const ring = Math.floor(l / 7);
    const slot = l % 7;
    const R = ringRadii[ring];
    const theta = arcStart + ((slot + 0.5) / 7) * arcSpan;
    layerCenters.set(l, [Math.cos(theta) * R, 0, Math.sin(theta) * R]);

    // Top suspension rod filament for each layer curtain
    const rodHalfArc = (arcSpan / 7) * 0.42;
    const a0 = theta - rodHalfArc;
    const a1 = theta + rodHalfArc;
    const topY = 8.4;
    filaments.push(Math.cos(a0) * R, topY, Math.sin(a0) * R, Math.cos(a1) * R, topY, Math.sin(a1) * R);
    // Vertical hanger cables
    filaments.push(Math.cos(a0) * R, topY, Math.sin(a0) * R, Math.cos(a0) * R, topY + 2.4, Math.sin(a0) * R);
    filaments.push(Math.cos(a1) * R, topY, Math.sin(a1) * R, Math.cos(a1) * R, topY + 2.4, Math.sin(a1) * R);
  }
  layerCenters.set(-1, [-24, 0, 8]);
  layerCenters.set(28, [24, 0, 8]);

  for (let i = 0; i < n; i++) {
    const t = tiles[i];
    if (t.isOutlier) outlierList.push(i);

    const elev = tileElevation(t);

    if (t.layerIndex === -1 || t.layerIndex === 28) {
      // Flanking grand hanging tapestries for embed_tokens and lm_head
      const isEmbed = t.layerIndex === -1;
      const side = isEmbed ? -1 : 1;
      const baseAngle = side * 0.65;
      const localX = (t.tileCol - 3.5) * 0.38;
      const y = (11.5 - t.tileRow) * 0.52;
      const wave = Math.sin(t.tileRow * 0.28 + t.tileCol * 0.5) * 0.45;
      const px = side * 24.5 + Math.cos(baseAngle) * localX + wave;
      const pz = 8.0 + Math.sin(baseAngle) * localX;
      _euler.set(0, -baseAngle, 0);
      _quat.setFromEuler(_euler);
      const thick = 0.08 + elev * 0.26;
      writePose(positions, quaternions, scales, i, px, y, pz, _quat, 0.32, 0.44, thick);
      continue;
    }

    const ring = Math.floor(t.layerIndex / 7);
    const slot = t.layerIndex % 7;
    const R = ringRadii[ring];
    const slotCenterAngle = arcStart + ((slot + 0.5) / 7) * arcSpan;
    const slotArc = (arcSpan / 7) * 0.84;

    // Horizontal strip index across the layer curtain + vertical row
    // Components ordered across curtain width: [Q, K/V, O, Gate, Up, Down] with LN as crown headers
    let stripU = 0; // [-0.5 .. +0.5] across layer slot
    let rowY = 0; // vertical drop
    let radialOffset = 0;

    switch (t.component) {
      case 'input_layernorm':
        stripU = -0.45 + (t.tileCol / 7) * 0.38;
        rowY = 7.9;
        radialOffset = -0.35;
        break;
      case 'post_attention_layernorm':
        stripU = 0.05 + (t.tileCol / 7) * 0.4;
        rowY = 7.9;
        radialOffset = 0.35;
        break;
      case 'q_proj':
        stripU = -0.46 + (t.tileCol / 8) * 0.14;
        rowY = 7.0 - t.tileRow * 0.88;
        radialOffset = -0.65;
        break;
      case 'k_proj':
        stripU = -0.31 + (t.tileCol / 8) * 0.13;
        rowY = 7.0 - t.tileRow * 0.88;
        radialOffset = -0.25;
        break;
      case 'v_proj':
        stripU = -0.31 + (t.tileCol / 8) * 0.13;
        rowY = -0.4 - t.tileRow * 0.88;
        radialOffset = -0.25;
        break;
      case 'o_proj':
        stripU = -0.17 + (t.tileCol / 16) * 0.17;
        rowY = 3.2 - t.tileRow * 0.92;
        radialOffset = 0.15;
        break;
      case 'gate_proj':
        stripU = 0.02 + (t.tileCol / 8) * 0.15;
        rowY = 7.2 - t.tileRow * 0.62;
        radialOffset = -0.4;
        break;
      case 'up_proj':
        stripU = 0.18 + (t.tileCol / 8) * 0.15;
        rowY = 7.2 - t.tileRow * 0.62;
        radialOffset = 0.2;
        break;
      case 'down_proj':
        stripU = 0.34 + (t.tileRow / 8) * 0.15;
        rowY = 7.2 - t.tileCol * 0.62;
        radialOffset = 0.75;
        break;
      default:
        break;
    }

    const theta = slotCenterAngle + stripU * slotArc;
    // Graceful curtain catenary ripple driven by coherence & elevation
    const ripple = Math.sin(rowY * 0.42 + theta * 5.0) * 0.38 + (t.coherence - 0.4) * 0.35;
    const rad = R + radialOffset + ripple;
    const px = Math.cos(theta) * rad;
    const pz = Math.sin(theta) * rad;

    // Face radially inward toward the gallery center
    _euler.set(0, -theta + Math.PI * 0.5, 0);
    _quat.setFromEuler(_euler);

    const tileW = ribbonW * (1 + ring * 0.22);
    const tileH = t.group === 'layernorm' ? 0.32 : ribbonH * 1.42;
    const tileD = 0.06 + elev * 0.34;
    writePose(positions, quaternions, scales, i, px, rowY, pz, _quat, tileW, tileH, tileD);
  }

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    defaultCamera: {
      position: [0, 9, 44],
      target: [0, 0, -8],
    },
    filamentPositions: new Float32Array(filaments),
    outlierIndices: new Int32Array(outlierList),
  };
}

/**
 * 4. LAYOUT TORUS: Concentric Cylindrical / Toroidal Core
 * Wraps LayerNorm spine + Attention Q/K/V/O inner ring inside concentric outer MLP gate/up/down shells,
 * making cross-component parameter scale ratios immediately visible in 3D.
 */
function buildTorusLayout(provider: TensorCheckpointProvider): LayoutResult {
  const tiles = provider.getAllTiles();
  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const outlierList: number[] = [];
  const filaments: number[] = [];

  const R_major = 18.0;
  const rLN = 2.0;
  const rAttn = 4.3;
  const rMLP = 8.1;

  // Draw concentric guide rings around the torus
  const ringSegs = 84;
  for (const rRing of [R_major - rMLP, R_major, R_major + rMLP]) {
    for (let s = 0; s < ringSegs; s++) {
      const a0 = (s / ringSegs) * Math.PI * 2;
      const a1 = ((s + 1) / ringSegs) * Math.PI * 2;
      filaments.push(
        Math.cos(a0) * rRing,
        0,
        Math.sin(a0) * rRing,
        Math.cos(a1) * rRing,
        0,
        Math.sin(a1) * rRing
      );
    }
  }

  for (let l = 0; l < 28; l++) {
    const theta = (l / 28) * Math.PI * 2;
    layerCenters.set(l, [Math.cos(theta) * R_major, 0, Math.sin(theta) * R_major]);
  }
  layerCenters.set(-1, [0, 6.2, 0]);
  layerCenters.set(28, [0, -6.2, 0]);

  const layerArc = (Math.PI * 2) / 28;

  for (let i = 0; i < n; i++) {
    const t = tiles[i];
    if (t.isOutlier) outlierList.push(i);
    const elev = tileElevation(t);

    if (t.layerIndex === -1 || t.layerIndex === 28) {
      // Polar aperture rings suspended in the torus eye for tied embed_tokens & lm_head
      const isEmbed = t.layerIndex === -1;
      const yBase = isEmbed ? 6.2 : -6.2;
      const theta = (t.tileRow / 24) * Math.PI * 2;
      const r = 4.2 + t.tileCol * 0.45;
      const px = Math.cos(theta) * r;
      const pz = Math.sin(theta) * r;
      const py = yBase + (isEmbed ? 1 : -1) * elev * 0.7;
      _dir.set(0, isEmbed ? 1 : -1, 0);
      _quat.setFromUnitVectors(_up, _dir);
      writePose(positions, quaternions, scales, i, px, py, pz, _quat, 0.34, 0.16 + elev * 0.45, 0.34);
      continue;
    }

    const baseTheta = (t.layerIndex / 28) * Math.PI * 2;
    let rMinor = rMLP;
    let thetaOff = 0;
    let phi = 0;

    switch (t.component) {
      case 'input_layernorm':
        rMinor = rLN;
        thetaOff = -layerArc * 0.25;
        phi = (t.tileCol / 8) * Math.PI * 2;
        break;
      case 'post_attention_layernorm':
        rMinor = rLN;
        thetaOff = layerArc * 0.25;
        phi = (t.tileCol / 8) * Math.PI * 2 + 0.35;
        break;
      case 'q_proj':
        rMinor = rAttn;
        thetaOff = ((t.tileCol / 8) - 0.5) * layerArc * 0.78;
        phi = (t.tileRow / 16) * Math.PI * 0.5;
        break;
      case 'k_proj':
        rMinor = rAttn;
        thetaOff = ((t.tileCol / 8) - 0.5) * layerArc * 0.78;
        phi = Math.PI * 0.5 + (t.tileRow / 8) * Math.PI * 0.5;
        break;
      case 'v_proj':
        rMinor = rAttn;
        thetaOff = ((t.tileCol / 8) - 0.5) * layerArc * 0.78;
        phi = Math.PI + (t.tileRow / 8) * Math.PI * 0.5;
        break;
      case 'o_proj':
        rMinor = rAttn;
        thetaOff = ((t.tileRow / 8) - 0.5) * layerArc * 0.78;
        phi = Math.PI * 1.5 + (t.tileCol / 16) * Math.PI * 0.5;
        break;
      case 'gate_proj':
        rMinor = rMLP;
        thetaOff = ((t.tileCol / 8) - 0.5) * layerArc * 0.84;
        phi = (t.tileRow / 24) * ((Math.PI * 2) / 3);
        break;
      case 'up_proj':
        rMinor = rMLP;
        thetaOff = ((t.tileCol / 8) - 0.5) * layerArc * 0.84;
        phi = ((Math.PI * 2) / 3) + (t.tileRow / 24) * ((Math.PI * 2) / 3);
        break;
      case 'down_proj':
        rMinor = rMLP;
        thetaOff = ((t.tileRow / 8) - 0.5) * layerArc * 0.84;
        phi = ((Math.PI * 4) / 3) + (t.tileCol / 24) * ((Math.PI * 2) / 3);
        break;
      default:
        break;
    }

    const theta = baseTheta + thetaOff;
    const radOut = rMinor + elev * 0.52;
    const ringR = R_major + radOut * Math.cos(phi);
    const px = Math.cos(theta) * ringR;
    const pz = Math.sin(theta) * ringR;
    const py = radOut * Math.sin(phi);

    // Outward normal on torus surface
    const nx = Math.cos(theta) * Math.cos(phi);
    const ny = Math.sin(phi);
    const nz = Math.sin(theta) * Math.cos(phi);
    _dir.set(nx, ny, nz).normalize();
    _quat.setFromUnitVectors(_up, _dir);

    const tileW = t.group === 'mlp' ? 0.34 : t.group === 'attention' ? 0.24 : 0.22;
    const tileH = 0.14 + elev * 0.55;
    writePose(positions, quaternions, scales, i, px, py, pz, _quat, tileW, tileH, tileW);
  }

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    defaultCamera: {
      position: [26, 26, 36],
      target: [0, 0, 0],
    },
    filamentPositions: new Float32Array(filaments),
    outlierIndices: new Int32Array(outlierList),
  };
}

/**
 * 5. LAYOUT SCATTER: Spectral / Outlier Scatter Cloud
 * Positions tiles in 3D analytical phase space by [log(RMS), max|w|, kurtosis]
 * to dramatically isolate anomalous weight blocks & LayerNorm spikes.
 */
function buildScatterLayout(provider: TensorCheckpointProvider): LayoutResult {
  const tiles = provider.getAllTiles();
  const n = tiles.length;
  const positions = new Float32Array(n * 3);
  const quaternions = new Float32Array(n * 4);
  const scales = new Float32Array(n * 3);
  const layerCenters = new Map<number, [number, number, number]>();
  const outlierList: number[] = [];

  // Accumulate per-layer centroids for camera navigation
  const layerSum = new Map<number, [number, number, number, number]>();
  const idQuat = new THREE.Quaternion();

  for (let i = 0; i < n; i++) {
    const t = tiles[i];
    if (t.isOutlier) outlierList.push(i);

    // Deterministic sub-cell jitter to avoid Z-fighting in dense Gaussian core
    const j1 = (((i * 2654435761) >>> 0) / 4294967295 - 0.5) * 0.65;
    const j2 = ((((i + 17) * 2246822519) >>> 0) / 4294967295 - 0.5) * 0.45;
    const j3 = ((((i + 31) * 3266489917) >>> 0) / 4294967295 - 0.5) * 0.65;

    // X = log10(rms), typical matrix rms ~ 0.02..0.08 (-1.7..-1.1), LN rms ~ 1.0..18.0 (0..1.25)
    const logRms = Math.log10(Math.max(1e-4, t.rms));
    const px = ((logRms + 1.65) / 2.8) * 44 - 16 + j1;

    // Y = log-compressed max|w| so Gaussian core sits near Y=-10..-3, MLP outliers Y=0..12, LN spikes Y=14..24
    const py = Math.log1p(t.maxAbs * 6.0) * 4.4 - 12.5 + j2;

    // Z = signed asinh(kurtosis) + mild layer stratification so anomalies fan cleanly across depth
    const pz = Math.asinh(t.kurtosis * 0.45) * 4.6 + ((t.layerIndex - 13.5) / 28) * 4.5 + j3;

    // Slight crystalline rotation for scatter diamonds
    _euler.set((i % 7) * 0.12, (i % 11) * 0.15, (i % 5) * 0.12);
    _quat.setFromEuler(_euler);

    const s = t.isOutlier
      ? Math.min(0.88, 0.34 + Math.log1p(t.maxAbs) * 0.16)
      : 0.16 + Math.min(0.14, t.maxAbs * 0.35);

    writePose(positions, quaternions, scales, i, px, py, pz, t.isOutlier ? _quat : idQuat, s, s, s);

    const acc = layerSum.get(t.layerIndex) ?? [0, 0, 0, 0];
    // Bias layer center toward its outlier tiles if any exist so clicking a layer flies to its anomalies
    const w = t.isOutlier ? 8 : 1;
    acc[0] += px * w;
    acc[1] += py * w;
    acc[2] += pz * w;
    acc[3] += w;
    layerSum.set(t.layerIndex, acc);
  }

  for (const [l, acc] of layerSum) {
    layerCenters.set(l, [acc[0] / acc[3], acc[1] / acc[3], acc[2] / acc[3]]);
  }

  // Analytical 3D bounding box & axis grid lines for [log(RMS), max|w|, kurtosis]
  const filaments: number[] = [];
  const xMin = -24,
    xMax = 28;
  const yMin = -13,
    yMax = 24;
  const zMin = -20,
    zMax = 22;

  // Main axes
  filaments.push(xMin, yMin, zMin, xMax, yMin, zMin); // X: log(RMS)
  filaments.push(xMin, yMin, zMin, xMin, yMax, zMin); // Y: max|w|
  filaments.push(xMin, yMin, zMin, xMin, yMin, zMax); // Z: kurtosis

  // Floor grid ticks
  for (let gx = xMin; gx <= xMax; gx += 6.5) {
    filaments.push(gx, yMin, zMin, gx, yMin, zMax);
  }
  for (let gz = zMin; gz <= zMax; gz += 7.0) {
    filaments.push(xMin, yMin, gz, xMax, yMin, gz);
  }
  // Outlier elevation threshold plane outline at Y ≈ 0.5
  const yThresh = 0.5;
  filaments.push(xMin, yThresh, zMin, xMax, yThresh, zMin);
  filaments.push(xMax, yThresh, zMin, xMax, yThresh, zMax);
  filaments.push(xMax, yThresh, zMax, xMin, yThresh, zMax);
  filaments.push(xMin, yThresh, zMax, xMin, yThresh, zMin);

  return {
    positions,
    quaternions,
    scales,
    layerCenters,
    defaultCamera: {
      position: [32, 16, 40],
      target: [2, 2, 0],
    },
    filamentPositions: new Float32Array(filaments),
    outlierIndices: new Int32Array(outlierList),
  };
}

export function computeLayout(
  mode: LayoutMode,
  provider: TensorCheckpointProvider,
  expandedLayer: number | null = null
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
      return buildScatterLayout(provider);
  }
}
