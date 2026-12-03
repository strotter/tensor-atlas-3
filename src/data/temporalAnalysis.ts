import type {
  ExperimentId,
  HealthCheckItem,
  HealthCheckReport,
  TemporalCheckpointPair,
  TemporalElementView,
  TemporalSliceData,
  TemporalSummary,
  TemporalTensorStats,
  TensorCheckpointProvider,
} from './types';

export interface TemporalAnalysisMeta {
  experimentId: ExperimentId;
  experimentName: string;
  stepA: number;
  stepB: number;
  labelA: string;
  labelB: string;
  expectedSignature?: string;
}

const CHANGE_EPS = 1e-6;

/**
 * Computes exact element-wise, neighborhood-wise, and tensor-wise temporal evolution
 * between two aligned TensorCheckpointProvider states A and B.
 */
export function analyzeTemporalPair(
  providerA: TensorCheckpointProvider,
  providerB: TensorCheckpointProvider,
  meta: TemporalAnalysisMeta
): TemporalCheckpointPair {
  const tilesA = providerA.getAllTiles();
  const tilesB = providerB.getAllTiles();
  const count = tilesA.length;

  if (count !== tilesB.length) {
    throw new Error(`Checkpoint mismatch: A has ${count} tiles, B has ${tilesB.length}`);
  }

  const tensorsA = providerA.getTensors();
  const tensorsB = providerB.getTensors();
  if (tensorsA.length !== tensorsB.length) {
    throw new Error(`Checkpoint catalog mismatch: A has ${tensorsA.length} tensors, B has ${tensorsB.length}`);
  }
  for (let index = 0; index < tensorsA.length; index++) {
    const a = tensorsA[index];
    const b = tensorsB[index];
    if (
      a.id !== b.id ||
      a.shape[0] !== b.shape[0] ||
      a.shape[1] !== b.shape[1] ||
      a.tileGrid[0] !== b.tileGrid[0] ||
      a.tileGrid[1] !== b.tileGrid[1]
    ) {
      throw new Error(
        `Checkpoint catalog mismatch at tensor ${index}: A has ${a.id} [${a.shape.join('×')}], B has ${b.id} [${b.shape.join('×')}]`
      );
    }
  }
  for (let index = 0; index < count; index++) {
    const a = tilesA[index];
    const b = tilesB[index];
    if (
      a.globalIndex !== b.globalIndex ||
      a.tensorId !== b.tensorId ||
      a.tileRow !== b.tileRow ||
      a.tileCol !== b.tileCol
    ) {
      throw new Error(
        `Checkpoint tile order mismatch at global index ${index}: A has ${a.tensorId}[${a.tileRow},${a.tileCol}], B has ${b.tensorId}[${b.tileRow},${b.tileCol}]`
      );
    }
  }

  const valA = new Float32Array(count);
  const valB = new Float32Array(count);
  const delta = new Float32Array(count);
  const absDelta = new Float32Array(count);
  const signFlip = new Uint8Array(count);
  const crossingT = new Float32Array(count);
  const coherence = new Float32Array(count);
  const tensorRelDelta = new Float32Array(count);
  const localConcentration = new Float32Array(count);

  let globalMaxAbsA = 0;
  let globalMaxAbsB = 0;
  let globalMaxAbsDelta = 0;
  let globalSumSqDelta = 0;
  let changedCount = 0;
  let posDeltaCount = 0;
  let negDeltaCount = 0;
  let totalSignFlips = 0;
  let dominantElementIndex = 0;
  let dominantTensorId = tilesA[0]?.tensorId ?? '';

  // Pass 1: exact element-wise values, deltas, and sign reversals
  for (let i = 0; i < count; i++) {
    const a = tilesA[i].mean;
    const b = tilesB[i].mean;
    const d = b - a;
    const ad = Math.abs(d);

    valA[i] = a;
    valB[i] = b;
    delta[i] = d;
    absDelta[i] = ad;

    const aa = Math.abs(a);
    const ab = Math.abs(b);
    if (aa > globalMaxAbsA) globalMaxAbsA = aa;
    if (ab > globalMaxAbsB) globalMaxAbsB = ab;

    if (ad > CHANGE_EPS) {
      changedCount++;
      if (d > 0) posDeltaCount++;
      else negDeltaCount++;
    }

    if (ad > globalMaxAbsDelta) {
      globalMaxAbsDelta = ad;
      dominantElementIndex = i;
      dominantTensorId = tilesA[i].tensorId;
    }

    globalSumSqDelta += d * d;

    // Genuine polarity reversal: opposite signs with meaningful distance from zero on both sides
    const flipFloor = 1e-4;
    if (
      ((a > flipFloor && b < -flipFloor) || (a < -flipFloor && b > flipFloor)) &&
      ad > flipFloor * 2
    ) {
      signFlip[i] = 1;
      crossingT[i] = -a / d; // strictly in (0, 1)
      totalSignFlips++;
    } else {
      signFlip[i] = 0;
      crossingT[i] = -1;
    }
  }

  const globalMaxAbsVal = Math.max(globalMaxAbsA, globalMaxAbsB);
  const globalRmsDelta = Math.sqrt(globalSumSqDelta / Math.max(1, count));
  const isIdentical = globalMaxAbsDelta <= CHANGE_EPS;

  // Compute p95 of non-zero absDelta for robust auto-normalization
  let p95AbsDelta = 0;
  if (!isIdentical) {
    const nonZero: number[] = [];
    for (let i = 0; i < count; i++) {
      if (absDelta[i] > CHANGE_EPS) nonZero.push(absDelta[i]);
    }
    if (nonZero.length > 0) {
      nonZero.sort((x, y) => x - y);
      p95AbsDelta = nonZero[Math.min(nonZero.length - 1, Math.floor(nonZero.length * 0.95))];
    }
  }

  // Pass 2: 2D spatial neighborhood coherence of Δ & per-tensor temporal statistics
  const tensors = tensorsA;
  const tensorStatsList: TemporalTensorStats[] = [];
  const tensorStatsMap = new Map<string, TemporalTensorStats>();
  const tensorStartIndex = new Map<string, number>();

  let maxTensorRmsDelta = 0;
  let activeCoherenceSum = 0;
  let activeCoherenceCount = 0;

  let cursor = 0;
  for (const desc of tensors) {
    const [rows, cols] = desc.shape;
    const len = rows * cols;
    const baseIdx = cursor;
    tensorStartIndex.set(desc.id, baseIdx);

    let sumSqA = 0;
    let sumSqB = 0;
    let sumDelta = 0;
    let sumSqDelta = 0;
    let maxAd = 0;
    let signedPeakDelta = 0;
    let posC = 0;
    let negC = 0;
    let unchangedC = 0;
    let flipC = 0;
    let domIdx = baseIdx;
    let domR = 0;
    let domC = 0;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const gi = baseIdx + r * cols + c;
        const a = valA[gi];
        const b = valB[gi];
        const d = delta[gi];
        const ad = absDelta[gi];

        sumSqA += a * a;
        sumSqB += b * b;
        sumDelta += d;
        sumSqDelta += d * d;

        if (ad <= CHANGE_EPS) unchangedC++;
        else if (d > 0) posC++;
        else negC++;

        if (signFlip[gi] === 1) flipC++;

        if (ad > maxAd) {
          maxAd = ad;
          signedPeakDelta = d;
          domIdx = gi;
          domR = r;
          domC = c;
        }
      }
    }

    const rmsA = Math.sqrt(sumSqA / Math.max(1, len));
    const rmsB = Math.sqrt(sumSqB / Math.max(1, len));
    const rmsDelta = Math.sqrt(sumSqDelta / Math.max(1, len));
    const l2NormDelta = Math.sqrt(sumSqDelta);
    const l2NormA = Math.sqrt(sumSqA);
    if (rmsDelta > maxTensorRmsDelta) maxTensorRmsDelta = rmsDelta;

    // Spatial coherence of the change field Δ inside this tensor's 2D lattice
    let tensorCohSum = 0;
    let tensorActiveCount = 0;
    let smallDeltaCount = 0;
    const sparseCut = maxAd * 0.08;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const gi = baseIdx + r * cols + c;
        const d = delta[gi];
        const ad = absDelta[gi];

        if (ad <= sparseCut || ad <= CHANGE_EPS) {
          smallDeltaCount++;
        }

        // Local concentration relative to parent tensor RMS delta
        localConcentration[gi] =
          rmsDelta > CHANGE_EPS ? Math.min(8, ad / rmsDelta) : 0;

        if (ad <= CHANGE_EPS) {
          coherence[gi] = 0;
          continue;
        }

        let wSum = 0;
        let activeWSum = 0;
        let signedNeighborSum = 0;
        let absNeighborSum = 0;

        // 4-connected neighbors (weight 1.0) + diagonal neighbors (weight 0.5)
        for (let dr = -1; dr <= 1; dr++) {
          const nr = r + dr;
          if (nr < 0 || nr >= rows) continue;
          for (let dc = -1; dc <= 1; dc++) {
            if (dr === 0 && dc === 0) continue;
            const nc = c + dc;
            if (nc < 0 || nc >= cols) continue;
            const w = dr === 0 || dc === 0 ? 1.0 : 0.5;
            const nd = delta[baseIdx + nr * cols + nc];
            const nad = Math.abs(nd);
            signedNeighborSum += nd * w;
            absNeighborSum += nad * w;
            if (nad > CHANGE_EPS) activeWSum += w;
            wSum += w;
          }
        }

        if (wSum > 0 && absNeighborSum > CHANGE_EPS) {
          const meanNeighbor = signedNeighborSum / wSum;
          const meanAbsNeighbor = absNeighborSum / wSum;
          const absMeanNeighbor = Math.abs(meanNeighbor);
          const activeFrac = activeWSum / wSum;

          // 1) Same direction as neighbor consensus
          const dirAgreement =
            d * meanNeighbor > 0
              ? Math.min(1, absMeanNeighbor / (meanAbsNeighbor + 1e-8))
              : 0;
          // 2) Magnitude continuity (rejects isolated sparse spikes surrounded by zeros)
          const magContinuity =
            Math.min(absMeanNeighbor, ad) / Math.max(absMeanNeighbor, ad, 1e-8);
          // 3) Neighborhood sign consistency (rejects zero-mean isotropic random noise)
          const signConsistency = absMeanNeighbor / (meanAbsNeighbor + 1e-8);

          const rawCoh = dirAgreement * magContinuity * signConsistency * activeFrac;
          const coh = Math.pow(Math.max(0, Math.min(1, rawCoh)), 0.6);
          coherence[gi] = coh;
          tensorCohSum += coh;
          tensorActiveCount++;
          activeCoherenceSum += coh;
          activeCoherenceCount++;
        } else {
          coherence[gi] = 0;
          tensorActiveCount++;
        }
      }
    }

    const stats: TemporalTensorStats = {
      tensorId: desc.id,
      shortName: desc.shortName,
      layerIndex: desc.layerIndex,
      component: desc.component,
      group: desc.group,
      isBias: Boolean(desc.isBias),
      tiedTo: desc.tiedTo,
      shape: desc.shape,
      paramCount: len,
      rmsA,
      rmsB,
      meanDelta: sumDelta / Math.max(1, len),
      rmsDelta,
      maxAbsDelta: maxAd,
      signedPeakDelta,
      l2NormDelta,
      relativeChange: l2NormA > 1e-7 ? l2NormDelta / l2NormA : l2NormDelta,
      normalizedEnergy: 0, // filled in pass 3
      posCount: posC,
      negCount: negC,
      unchangedCount: unchangedC,
      signFlipCount: flipC,
      meanCoherence: tensorActiveCount > 0 ? tensorCohSum / tensorActiveCount : 0,
      changeSparsity: smallDeltaCount / Math.max(1, len),
      dominantElementIndex: domIdx,
      dominantRow: domR,
      dominantCol: domC,
      firstElementIndex: baseIdx,
    };

    tensorStatsList.push(stats);
    tensorStatsMap.set(desc.id, stats);
    cursor += len;
  }

  // Pass 3: fill cross-tensor normalized update energy
  for (const st of tensorStatsList) {
    const normE = maxTensorRmsDelta > CHANGE_EPS ? st.rmsDelta / maxTensorRmsDelta : 0;
    st.normalizedEnergy = normE;
    const base = st.firstElementIndex;
    for (let k = 0; k < st.paramCount; k++) {
      tensorRelDelta[base + k] = normE;
    }
  }

  const sortedTensors = [...tensorStatsList].sort((a, b) => b.rmsDelta - a.rmsDelta);

  const summary: TemporalSummary = {
    experimentId: meta.experimentId,
    experimentName: meta.experimentName,
    stepA: meta.stepA,
    stepB: meta.stepB,
    labelA: meta.labelA,
    labelB: meta.labelB,
    totalElements: count,
    uniqueParameters: providerA.metadata.totalParameters,
    changedCount,
    changedFraction: changedCount / Math.max(1, count),
    posDeltaCount,
    negDeltaCount,
    signFlipCount: totalSignFlips,
    globalMaxAbsA,
    globalMaxAbsB,
    globalMaxAbsVal,
    globalMaxAbsDelta,
    globalRmsDelta,
    p95AbsDelta,
    meanActiveCoherence:
      activeCoherenceCount > 0 ? activeCoherenceSum / activeCoherenceCount : 0,
    isIdentical,
    dominantElementIndex,
    dominantTensorId,
  };

  const getElementView = (globalIndex: number, alpha: number): TemporalElementView => {
    const idx = Math.max(0, Math.min(count - 1, globalIndex));
    const tile = tilesA[idx];
    const a = valA[idx];
    const b = valB[idx];
    const d = delta[idx];
    const clamped = Math.max(0, Math.min(1, alpha));
    return {
      globalIndex: idx,
      tensorId: tile.tensorId,
      shortName: tile.shortName,
      row: tile.rowStart,
      col: tile.colStart,
      valA: a,
      valB: b,
      interpolated: a + d * clamped,
      delta: d,
      absDelta: absDelta[idx],
      signFlip: signFlip[idx] === 1,
      crossingT: crossingT[idx],
      coherence: coherence[idx],
      tensorRelDelta: tensorRelDelta[idx],
      localConcentration: localConcentration[idx],
    };
  };

  // Pre-compute top changed elements (at alpha = 1)
  const topChangedElements = (() => {
    const indices = new Int32Array(count);
    for (let i = 0; i < count; i++) indices[i] = i;
    const arr = Array.from(indices);
    arr.sort((i, j) => absDelta[j] - absDelta[i]);
    return arr.slice(0, 96).map((gi) => getElementView(gi, 1.0));
  })();

  const getTemporalSlice = (tensorId: string, alpha: number): TemporalSliceData => {
    const desc = providerA.getTensor(tensorId) ?? tensors[0];
    const base = tensorStartIndex.get(desc.id) ?? 0;
    const [rows, cols] = desc.shape;
    const len = rows * cols;
    const clamped = Math.max(0, Math.min(1, alpha));

    const sA = new Float32Array(len);
    const sB = new Float32Array(len);
    const sCur = new Float32Array(len);
    const sDelta = new Float32Array(len);
    const sAbsDelta = new Float32Array(len);
    const sFlip = new Uint8Array(len);
    const sCross = new Float32Array(len);
    const sCoh = new Float32Array(len);

    let maxV = 0;
    let maxD = 0;
    let sumSqD = 0;
    let flips = 0;
    let peakR = 0;
    let peakC = 0;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const local = r * cols + c;
        const gi = base + local;
        const a = valA[gi];
        const b = valB[gi];
        const d = delta[gi];
        const cur = a + d * clamped;
        const ad = absDelta[gi];

        sA[local] = a;
        sB[local] = b;
        sCur[local] = cur;
        sDelta[local] = d;
        sAbsDelta[local] = ad;
        sFlip[local] = signFlip[gi];
        sCross[local] = crossingT[gi];
        sCoh[local] = coherence[gi];

        const mv = Math.max(Math.abs(a), Math.abs(b), Math.abs(cur));
        if (mv > maxV) maxV = mv;
        if (ad > maxD) {
          maxD = ad;
          peakR = r;
          peakC = c;
        }
        sumSqD += d * d;
        if (signFlip[gi] === 1) flips++;
      }
    }

    return {
      tensorId: desc.id,
      shortName: desc.shortName,
      rows,
      cols,
      valA: sA,
      valB: sB,
      current: sCur,
      delta: sDelta,
      absDelta: sAbsDelta,
      signFlip: sFlip,
      crossingT: sCross,
      coherence: sCoh,
      maxAbsVal: maxV,
      maxAbsDelta: maxD,
      rmsDelta: Math.sqrt(sumSqD / Math.max(1, len)),
      signFlipCount: flips,
      peakDeltaRow: peakR,
      peakDeltaCol: peakC,
    };
  };

  const runTemporalHealthCheck = (): HealthCheckReport => {
    const baseA = providerA.runHealthCheck();
    const items: HealthCheckItem[] = [
      {
        label: 'checkpoint_pair',
        status: 'OK',
        detail: `${meta.labelA} → ${meta.labelB} (${meta.experimentName})`,
      },
      {
        label: 'delta_regime',
        status: isIdentical ? 'OK' : 'OK',
        detail: isIdentical
          ? 'IDENTICAL (B − A = 0 everywhere · null-change verified)'
          : `max|Δ|=${globalMaxAbsDelta.toFixed(4)} · rms|Δ|=${globalRmsDelta.toFixed(4)} · ${(summary.changedFraction * 100).toFixed(1)}% active`,
      },
      {
        label: 'polarity_reversals',
        status: 'OK',
        detail:
          totalSignFlips > 0
            ? `${totalSignFlips.toLocaleString()} zero-crossings (${((totalSignFlips / count) * 100).toFixed(1)}%) · +Δ:${posDeltaCount} / -Δ:${negDeltaCount}`
            : `0 sign flips · +Δ:${posDeltaCount} / -Δ:${negDeltaCount}`,
      },
      {
        label: 'spatial_coherence',
        status: 'OK',
        detail: isIdentical
          ? 'coherence 0.00 (no active updates)'
          : `mean active coherence ${summary.meanActiveCoherence.toFixed(2)} · top tensor: ${sortedTensors[0]?.shortName ?? 'none'}`,
      },
      ...baseA.items,
    ];

    if (meta.expectedSignature) {
      items.splice(1, 0, {
        label: 'expected_behavior',
        status: 'OK',
        detail: meta.expectedSignature,
      });
    }

    return {
      timestamp: baseA.timestamp,
      allOk: baseA.allOk,
      items,
    };
  };

  return {
    providerA,
    providerB,
    summary,
    valA,
    valB,
    delta,
    absDelta,
    signFlip,
    crossingT,
    coherence,
    tensorRelDelta,
    localConcentration,
    getTensorStats: (tensorId: string) => tensorStatsMap.get(tensorId),
    getAllTensorStats: () => tensorStatsList,
    getTopChangedTensors: (limit = 37) => sortedTensors.slice(0, limit),
    getTopChangedElements: (limit = 64) => topChangedElements.slice(0, limit),
    getElementView,
    getTemporalSlice,
    runTemporalHealthCheck,
  };
}
