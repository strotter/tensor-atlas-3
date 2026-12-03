import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ARITHMETIC_MODEL_CONFIG,
  getExperimentSpec,
  getTemporalExperimentPair,
  fetchRecordedMetadata,
  loadRecordedTemporalPair,
  nearestRecordedStep,
  type RecordedCheckpointMetadata,
  type RecordedTemporalPair,
  type ExperimentId,
  type TemporalElementView,
  type TemporalTensorStats,
} from './data';
import {
  AtlasScene,
  computeLayout,
  SHADE_MODE_META,
  type CameraFlightRequest,
  type CameraTelemetry,
  type DeformMode,
  type DeltaGainMode,
  type LayoutMode,
  type LayoutResult,
  type ShadeMode,
} from './scene';
import {
  BufferOverlays,
  CommandLine,
  HexDumpPane,
  OutliersHealthPane,
  parseCommand,
  TemporalDock,
  TopBar,
  type BufferTab,
  type PlaybackMode,
  type RepresentationMode,
} from './ui';
import {
  ALTITUDE_STOPS,
  computeMlpSnapshot,
  DEFAULT_PLANETARY_CONFIG,
  MlpPlanetControls,
  MlpPlanetScene,
  PLANETARY_VISUAL_PRESETS,
  type AltitudeStopId,
  type MlpProbeSelection,
  type PlanetaryTelemetry,
  type PlanetaryVisualConfig,
} from './experiments/mlpPlanet';

const CONTOUR_PRESETS = [10, 20, 5, 0];
const GAIN_PRESETS: DeltaGainMode[] = ['auto', '1x', '3x'];
const SPEED_PRESETS = [0.5, 1, 2];

function computeCameraForLayer(
  mode: LayoutMode,
  center: [number, number, number],
  isExpandedSpine: boolean
): { position: [number, number, number]; target: [number, number, number] } {
  const [cx, cy, cz] = center;
  switch (mode) {
    case 'wall':
      return {
        position: [cx + 4.5, cy + 16.5, cz + 18.5],
        target: [cx, cy + 0.3, cz],
      };
    case 'spine':
      return isExpandedSpine
        ? {
            position: [22.0, cy + 12.0, 26.0],
            target: [0, cy, 0],
          }
        : {
            position: [15.0, cy + 7.5, 19.0],
            target: [0, cy, 0],
          };
    case 'curtain': {
      const len = Math.max(1, Math.hypot(cx, cz));
      const nx = cx / len;
      const nz = cz / len;
      return {
        position: [cx - nx * 16.0, cy + 3.2, cz - nz * 16.0],
        target: [cx, cy, cz],
      };
    }
    case 'torus': {
      const len = Math.max(1, Math.hypot(cx, cz));
      const nx = cx / len;
      const nz = cz / len;
      return {
        position: [cx + nx * 16.0, cy + 8.0, cz + nz * 16.0],
        target: [cx, cy, cz],
      };
    }
    case 'scatter':
      return {
        position: [cx + 16.0, cy + 9.0, cz + 18.0],
        target: [cx, cy, cz],
      };
  }
}

export const App: React.FC = () => {
  const [sourceMode, setSourceMode] = useState<'synthetic' | 'recorded'>('synthetic');
  const [experimentId, setExperimentId] = useState<ExperimentId>('training-sequence');
  const [stepA, setStepA] = useState<number>(400);
  const [stepB, setStepB] = useState<number>(1600);

  const syntheticPair = useMemo(
    () => getTemporalExperimentPair(experimentId, stepA, stepB),
    [experimentId, stepA, stepB]
  );
  const [recordedPairState, setRecordedPairState] = useState<RecordedTemporalPair | null>(null);
  const pair = sourceMode === 'recorded' && recordedPairState ? recordedPairState.pair : syntheticPair;
  const [recordedMetadata, setRecordedMetadata] = useState<RecordedCheckpointMetadata | null>(null);
  const recordedMetadataRef = useRef<RecordedCheckpointMetadata | null>(null);
  const [recordedLoading, setRecordedLoading] = useState(false);
  const loadGenerationRef = useRef(0);

  const provider = pair.providerA;
  const allTiles = useMemo(() => provider.getAllTiles(), [provider]);
  const tensorStats = useMemo(() => pair.getAllTensorStats(), [pair]);
  const healthReport = useMemo(() => pair.runTemporalHealthCheck(), [pair]);
  const topChanges = useMemo(() => pair.getTopChangedElements(64), [pair]);

  const [activeTab, setActiveTab] = useState<BufferTab>('model');
  const [representation, setRepresentation] = useState<RepresentationMode>('atlas');
  const [planetBlockIndex, setPlanetBlockIndex] = useState<number>(0);
  const [planetConfig, setPlanetConfig] = useState<PlanetaryVisualConfig>(DEFAULT_PLANETARY_CONFIG);
  const [planetProbe, setPlanetProbe] = useState<MlpProbeSelection>({ mode: 'ensemble', tokenIndex: 0 });
  const [planetTelemetry, setPlanetTelemetry] = useState<PlanetaryTelemetry>({
    distance: 40.0,
    yawDeg: 18,
    pitchDeg: 17,
    fps: 60,
    approach: 0.16,
    regimeIndex: 0,
    regimeLabel: 'I · TENSOR UNIVERSE',
  });
  const [layout, setLayout] = useState<LayoutMode>('wall');
  const [shadeMode, setShadeMode] = useState<ShadeMode>('delta-flow');
  const [deformMode, setDeformMode] = useState<DeformMode>('relief');
  const [gainMode, setGainMode] = useState<DeltaGainMode>('auto');
  const [contours, setContours] = useState<number>(10);

  // Temporal scrub state (alphaRef feeds 60fps shader uniform directly without React stalls)
  const [alpha, setAlpha] = useState<number>(0.75);
  const alphaRef = useRef<number>(0.75);
  const [direction, setDirection] = useState<1 | -1>(1);
  const directionRef = useRef<1 | -1>(1);
  const [playbackMode, setPlaybackMode] = useState<PlaybackMode>('paused');
  const [speed, setSpeed] = useState<number>(1);

  const [selectedTileIndex, setSelectedTileIndex] = useState<number>(
    () => pair.summary.dominantElementIndex
  );
  const [hoveredTileIndex, setHoveredTileIndex] = useState<number | null>(null);
  const [focusedLayer, setFocusedLayer] = useState<number | null>(null);
  const [expandedLayer, setExpandedLayer] = useState<number | null>(null);
  const [showLandmarkPins, setShowLandmarkPins] = useState<boolean>(true);
  const [showDeltaVectors, setShowDeltaVectors] = useState<boolean>(false);
  const [showGlimmer, setShowGlimmer] = useState<boolean>(false);
  const [drawersOpen, setDrawersOpen] = useState<boolean>(true);
  const [showHelp, setShowHelp] = useState<boolean>(false);

  const [morphProgress, setMorphProgress] = useState<number>(1.0);
  const [telemetry, setTelemetry] = useState<CameraTelemetry>({
    distance: 54.0,
    yawDeg: 0,
    pitchDeg: 39,
    fps: 60,
  });

  const [status, setStatus] = useState<{ message: string; kind: 'info' | 'ok' | 'error' }>({
    message:
      '2L·2H·d32·mlp64 temporal atlas ready · scrub α (A↔B), switch :exp experiments, or press Space to animate',
    kind: 'info',
  });

  // Fetch selected recorded endpoints as one transaction. Until both providers validate,
  // the currently committed pair remains intact in the scene.
  useEffect(() => {
    if (sourceMode !== 'recorded') {
      setRecordedLoading(false);
      return;
    }

    const controller = new AbortController();
    let active = true;
    const generation = ++loadGenerationRef.current;
    const isCurrent = () => active && generation === loadGenerationRef.current;
    setRecordedLoading(true);

    const load = async () => {
      try {
        let metadata = recordedMetadataRef.current;
        if (!metadata) {
          metadata = await fetchRecordedMetadata(controller.signal);
          if (!isCurrent()) return;
          recordedMetadataRef.current = metadata;
          setRecordedMetadata(metadata);
        }

        const nextA = nearestRecordedStep(stepA, metadata.parameter_steps);
        const nextB = nearestRecordedStep(stepB, metadata.parameter_steps);
        if (nextA !== stepA || nextB !== stepB) {
          setStepA(nextA);
          setStepB(nextB);
          return;
        }

        const loadedPair = await loadRecordedTemporalPair(
          metadata,
          nextA,
          nextB,
          controller.signal
        );
        if (!isCurrent()) return;
        setRecordedPairState(loadedPair);
        setSelectedTileIndex(loadedPair.pair.summary.dominantElementIndex);
        setRecordedLoading(false);
        setStatus({
          message: `recorded checkpoints → step ${nextA} → step ${nextB} · max|Δ|=${loadedPair.pair.summary.globalMaxAbsDelta.toFixed(4)}`,
          kind: 'ok',
        });
      } catch (error) {
        if (!isCurrent() || (error instanceof DOMException && error.name === 'AbortError')) return;
        setRecordedLoading(false);
        setStatus({
          message: `recorded checkpoint load failed · ${error instanceof Error ? error.message : String(error)}`,
          kind: 'error',
        });
      }
    };

    void load();
    return () => {
      active = false;
      controller.abort();
      if (loadGenerationRef.current === generation) loadGenerationRef.current++;
    };
  }, [sourceMode, stepA, stepB]);

  const activeLayoutRef = useRef<LayoutResult | null>(null);
  const flightCounterRef = useRef(1);
  const [cameraFlight, setCameraFlight] = useState<CameraFlightRequest | null>(null);

  const setAlphaImmediate = useCallback((next: number, explicitDir?: 1 | -1) => {
    const clamped = Math.max(0, Math.min(1, next));
    if (explicitDir) {
      directionRef.current = explicitDir;
      setDirection(explicitDir);
    } else if (Math.abs(clamped - alphaRef.current) > 1e-4) {
      const inferred: 1 | -1 = clamped >= alphaRef.current ? 1 : -1;
      directionRef.current = inferred;
      setDirection(inferred);
    }
    alphaRef.current = clamped;
    setAlpha(clamped);
  }, []);

  // Bidirectional 60fps playback loop
  useEffect(() => {
    if (playbackMode === 'paused') return;

    if (playbackMode === 'forward') {
      directionRef.current = 1;
      setDirection(1);
      if (alphaRef.current >= 0.995) {
        alphaRef.current = 0;
        setAlpha(0);
      }
    } else if (playbackMode === 'reverse') {
      directionRef.current = -1;
      setDirection(-1);
      if (alphaRef.current <= 0.005) {
        alphaRef.current = 1;
        setAlpha(1);
      }
    }

    let rafId = 0;
    let lastTime = performance.now();
    let lastUiSync = lastTime;

    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      const rate = 0.38 * speed; // ~2.6s per full A->B sweep at 1x
      let next = alphaRef.current + directionRef.current * rate * dt;

      if (playbackMode === 'forward') {
        if (next >= 1.0) {
          alphaRef.current = 1.0;
          setAlpha(1.0);
          setPlaybackMode('paused');
          return;
        }
      } else if (playbackMode === 'reverse') {
        if (next <= 0.0) {
          alphaRef.current = 0.0;
          setAlpha(0.0);
          setPlaybackMode('paused');
          return;
        }
      } else if (playbackMode === 'pingpong') {
        if (next >= 1.0) {
          next = 1.0 - (next - 1.0);
          directionRef.current = -1;
          setDirection(-1);
        } else if (next <= 0.0) {
          next = -next;
          directionRef.current = 1;
          setDirection(1);
        }
      }

      alphaRef.current = Math.max(0, Math.min(1, next));

      // Throttle React state readout sync to ~30Hz while GPU shader runs at full display refresh rate
      if (now - lastUiSync >= 33) {
        lastUiSync = now;
        setAlpha(alphaRef.current);
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playbackMode, speed]);

  const flyCamera = useCallback(
    (position: [number, number, number], target: [number, number, number], duration = 1.05) => {
      flightCounterRef.current += 1;
      setCameraFlight({ id: flightCounterRef.current, position, target, duration });
    },
    []
  );

  const handleLayoutComputed = useCallback((res: LayoutResult) => {
    activeLayoutRef.current = res;
  }, []);

  const handleSelectSource = useCallback(
    (nextSource: 'synthetic' | 'recorded') => {
      if (nextSource === sourceMode) return;
      setSourceMode(nextSource);
      if (nextSource === 'recorded') {
        setExperimentId('training-sequence');
        const steps = recordedMetadataRef.current?.parameter_steps;
        setStepA(steps ? nearestRecordedStep(400, steps) : 400);
        setStepB(steps ? nearestRecordedStep(1600, steps) : 1600);
        setStatus({ message: 'loading recorded training checkpoints…', kind: 'info' });
      } else {
        const nextPair = getTemporalExperimentPair(experimentId, stepA, stepB);
        setSelectedTileIndex(nextPair.summary.dominantElementIndex);
        setStatus({ message: 'synthetic source selected', kind: 'ok' });
      }
    },
    [experimentId, sourceMode, stepA, stepB]
  );

  const handleSelectExperiment = useCallback(
    (id: ExperimentId) => {
      const spec = getExperimentSpec(id);
      setSourceMode('synthetic');
      setExperimentId(id);
      const nextA = id === 'training-sequence' ? stepA : spec.defaultStepA;
      const nextB = id === 'training-sequence' ? stepB : spec.defaultStepB;
      const nextPair = getTemporalExperimentPair(id, nextA, nextB);
      setSelectedTileIndex(nextPair.summary.dominantElementIndex);
      setShadeMode(spec.recommendedShade);
      setStatus({
        message: `exp → ${spec.name} · ${spec.expectedSignature}`,
        kind: 'ok',
      });
    },
    [stepA, stepB]
  );

  const handleChangeSteps = useCallback((nextA: number, nextB: number) => {
    setExperimentId('training-sequence');
    setStepA(nextA);
    setStepB(nextB);
    if (sourceMode === 'recorded') {
      setStatus({ message: `loading recorded checkpoints → step ${nextA} → step ${nextB}…`, kind: 'info' });
      return;
    }
    const nextPair = getTemporalExperimentPair('training-sequence', nextA, nextB);
    setSelectedTileIndex(nextPair.summary.dominantElementIndex);
    setStatus({
      message: `checkpoint pair → step ${nextA} → step ${nextB} (max|Δ|=${nextPair.summary.globalMaxAbsDelta.toFixed(4)})`,
      kind: 'ok',
    });
  }, [sourceMode]);

  const handleAdvanceSequenceWindow = useCallback(() => {
    const span = Math.max(100, Math.abs(stepB - stepA));
    const stride = Math.min(400, Math.max(100, Math.round(span / 2 / 10) * 10));
    let nextA = stepA + stride;
    let nextB = stepB + stride;
    const availableSteps = sourceMode === 'recorded' ? recordedMetadata?.parameter_steps : undefined;
    const lastStep = availableSteps?.[availableSteps.length - 1] ?? ARITHMETIC_MODEL_CONFIG.maxStep;
    if (nextB > lastStep) {
      nextA = 0;
      nextB = Math.min(ARITHMETIC_MODEL_CONFIG.maxStep, span);
    }
    if (availableSteps?.length) {
      nextA = nearestRecordedStep(nextA, availableSteps);
      nextB = nearestRecordedStep(nextB, availableSteps);
    }
    handleChangeSteps(nextA, nextB);
    setAlphaImmediate(0, 1);
    setPlaybackMode('forward');
  }, [handleChangeSteps, recordedMetadata, setAlphaImmediate, sourceMode, stepA, stepB]);

  const switchLayout = useCallback(
    (nextLayout: LayoutMode) => {
      setRepresentation('atlas');
      setLayout(nextLayout);
      setActiveTab('model');
      setFocusedLayer(null);
      if (nextLayout !== 'spine') setExpandedLayer(null);
      const nextRes = computeLayout(
        nextLayout,
        provider,
        nextLayout === 'spine' ? expandedLayer : null,
        pair
      );
      flyCamera(nextRes.defaultCamera.position, nextRes.defaultCamera.target, 1.15);
      setStatus({
        message: `layout → ${nextLayout}${nextLayout === 'scatter' ? ' [State A, Δ = B−A, Coherence]' : ''}`,
        kind: 'ok',
      });
    },
    [expandedLayer, flyCamera, pair, provider]
  );

  const flyPlanetAltitude = useCallback(
    (stopId: AltitudeStopId) => {
      const stop = ALTITUDE_STOPS.find((s) => s.id === stopId) ?? ALTITUDE_STOPS[0];
      setPlanetConfig((prev) =>
        prev.approachMode === 'manual' ? { ...prev, manualApproach: stop.targetApproach } : prev
      );
      flyCamera(stop.cameraPosition, stop.cameraTarget, 1.25);
      setStatus({
        message: `mlp-planet[B${planetBlockIndex}] → ${stop.label} (${stop.shortDesc})`,
        kind: 'ok',
      });
    },
    [flyCamera, planetBlockIndex]
  );

  const handleSelectRepresentation = useCallback(
    (nextMode: RepresentationMode, blockIdx?: number, altitude?: AltitudeStopId) => {
      setActiveTab('model');
      setRepresentation(nextMode);
      if (nextMode === 'mlp-planet') {
        const targetBlock = blockIdx !== undefined ? blockIdx : planetBlockIndex;
        if (blockIdx !== undefined) setPlanetBlockIndex(targetBlock);
        const stop = altitude ? ALTITUDE_STOPS.find((s) => s.id === altitude) : undefined;
        if (stop) {
          flyCamera(stop.cameraPosition, stop.cameraTarget, 1.25);
        }
        setStatus({
          message: `experimental view → MLP Planet (Block ${targetBlock}) · scroll toward planet to descend from Tensor Universe → Strata → Synapses → Scalar Core`,
          kind: 'ok',
        });
      } else {
        const res = computeLayout(layout, provider, expandedLayer, pair);
        flyCamera(res.defaultCamera.position, res.defaultCamera.target, 1.0);
        setStatus({ message: `returned to Tensor Atlas (${layout})`, kind: 'info' });
      }
    },
    [expandedLayer, flyCamera, layout, pair, planetBlockIndex, provider]
  );

  const handleChangePlanetConfig = useCallback((patch: Partial<PlanetaryVisualConfig>) => {
    setPlanetConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleSelectPlanetPreset = useCallback((presetId: string) => {
    const found = PLANETARY_VISUAL_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    setPlanetConfig((prev) => ({
      ...prev,
      ...found.config,
    }));
    setStatus({
      message: `planet preset → ${found.label} (${found.tagline})`,
      kind: 'ok',
    });
  }, []);

  const handleSwitchPlanetBlock = useCallback(
    (nextBlock: number) => {
      const clamped = Math.max(0, Math.min(provider.metadata.numLayers - 1, nextBlock));
      setPlanetBlockIndex(clamped);
      const mlpStats = tensorStats.find(
        (t) => t.layerIndex === clamped && t.component === 'mlp_in' && !t.isBias
      );
      if (mlpStats) setSelectedTileIndex(mlpStats.dominantElementIndex);
      setStatus({
        message: `mlp-planet target → Block ${clamped} MLP (32 → 64 [GELU] → 32)`,
        kind: 'ok',
      });
    },
    [provider.metadata.numLayers, tensorStats]
  );

  const planetSnapshot = useMemo(() => {
    if (representation !== 'mlp-planet') return null;
    return computeMlpSnapshot(pair, planetBlockIndex, alpha, planetProbe);
  }, [representation, pair, planetBlockIndex, alpha, planetProbe]);

  const zoomToLayer = useCallback(
    (layerIdx: number, preferSpineExpand = false) => {
      const targetLayout: LayoutMode = preferSpineExpand ? 'spine' : layout;
      if (preferSpineExpand && layout !== 'spine') {
        setLayout('spine');
      }
      setActiveTab('model');
      setFocusedLayer(layerIdx);

      const numLayers = provider.metadata.numLayers;
      const willExpand = targetLayout === 'spine' && layerIdx >= 0 && layerIdx < numLayers;
      setExpandedLayer(willExpand ? layerIdx : null);

      const destRes = computeLayout(targetLayout, provider, willExpand ? layerIdx : null, pair);
      const center = destRes.layerCenters.get(layerIdx) ?? [0, 0, 0];
      const cam = computeCameraForLayer(targetLayout, center, willExpand);
      flyCamera(cam.position, cam.target, 1.1);

      const layerTensors = tensorStats.filter((t) => t.layerIndex === layerIdx);
      if (layerTensors.length > 0) {
        const top = layerTensors.reduce((a, b) => (b.maxAbsDelta > a.maxAbsDelta ? b : a));
        setSelectedTileIndex(top.dominantElementIndex);
      }

      const label =
        layerIdx === -1 ? 'embeddings' : layerIdx === numLayers ? 'norm + output' : `Block ${layerIdx}`;
      setStatus({
        message: willExpand
          ? `zoomed ${label} · expanded radial sub-tensors`
          : `focused ${label}`,
        kind: 'ok',
      });
    },
    [flyCamera, layout, pair, provider, tensorStats]
  );

  const handleResetView = useCallback(() => {
    setFocusedLayer(null);
    setExpandedLayer(null);
    setActiveTab('model');
    if (representation === 'mlp-planet') {
      setPlanetConfig((prev) => ({ ...prev, approachMode: 'camera' }));
      flyCamera([11.5, 11.5, 36.5], [0, 0, 0], 1.1);
      setStatus({ message: `camera reset (mlp-planet B${planetBlockIndex})`, kind: 'info' });
      return;
    }
    const res = computeLayout(layout, provider, null, pair);
    flyCamera(res.defaultCamera.position, res.defaultCamera.target, 0.95);
    setStatus({ message: `camera & focus reset (${layout})`, kind: 'info' });
  }, [flyCamera, layout, pair, planetBlockIndex, provider, representation]);

  const handleSelectTile = useCallback(
    (tileIndex: number) => {
      setSelectedTileIndex(tileIndex);
      const ev = pair.getElementView(tileIndex, alphaRef.current);
      setStatus({
        message: `${ev.tensorId}[${ev.row},${ev.col}] · A=${ev.valA.toFixed(4)} → B=${ev.valB.toFixed(4)} · Δ=${ev.delta >= 0 ? '+' : ''}${ev.delta.toFixed(4)}${ev.signFlip ? ' [SIGN FLIP]' : ''}`,
        kind: 'info',
      });
    },
    [pair]
  );

  const handleSelectTensorStats = useCallback(
    (st: TemporalTensorStats) => {
      setActiveTab('model');
      setSelectedTileIndex(st.dominantElementIndex);
      setFocusedLayer(st.layerIndex);
      if (representation === 'mlp-planet') {
        if (st.layerIndex >= 0 && st.layerIndex < provider.metadata.numLayers && st.group === 'mlp') {
          setPlanetBlockIndex(st.layerIndex);
          flyPlanetAltitude('mantle');
        }
        setStatus({
          message: `${st.tensorId} · rms|Δ|=${st.rmsDelta.toFixed(4)} · max|Δ|=${st.maxAbsDelta.toFixed(4)} · coh=${st.meanCoherence.toFixed(2)} · flips=${st.signFlipCount}`,
          kind: 'ok',
        });
        return;
      }
      const res = activeLayoutRef.current ?? computeLayout(layout, provider, expandedLayer, pair);
      const center = res.tensorCenters.get(st.tensorId);
      if (center) {
        flyCamera([center[0] + 4.5, center[1] + 10.5, center[2] + 12.5], center, 1.0);
      }
      setStatus({
        message: `${st.tensorId} · rms|Δ|=${st.rmsDelta.toFixed(4)} · max|Δ|=${st.maxAbsDelta.toFixed(4)} · coh=${st.meanCoherence.toFixed(2)} · flips=${st.signFlipCount}`,
        kind: 'ok',
      });
    },
    [expandedLayer, flyCamera, flyPlanetAltitude, layout, pair, provider, representation]
  );

  const handleJumpToElement = useCallback(
    (el: TemporalElementView) => {
      setActiveTab('model');
      setSelectedTileIndex(el.globalIndex);
      const res = activeLayoutRef.current ?? computeLayout(layout, provider, expandedLayer, pair);
      const i3 = el.globalIndex * 3;
      const tx = res.positions[i3] ?? 0;
      const ty = res.positions[i3 + 1] ?? 0;
      const tz = res.positions[i3 + 2] ?? 0;
      flyCamera([tx + 5.5, ty + 7.5, tz + 9.0], [tx, ty, tz], 1.0);
      setStatus({
        message: `jumped to ${el.tensorId}[${el.row},${el.col}] · Δ=${el.delta >= 0 ? '+' : ''}${el.delta.toFixed(4)}`,
        kind: 'ok',
      });
    },
    [expandedLayer, flyCamera, layout, pair, provider]
  );

  const handleJumpEndpoint = useCallback(
    (ep: 'A' | 'B') => {
      setPlaybackMode('paused');
      setAlphaImmediate(ep === 'A' ? 0 : 1, ep === 'A' ? -1 : 1);
      setStatus({
        message: `snapped to Endpoint ${ep} (${ep === 'A' ? pair.summary.labelA : pair.summary.labelB})`,
        kind: 'info',
      });
    },
    [pair.summary.labelA, pair.summary.labelB, setAlphaImmediate]
  );

  const handleSwapEndpoints = useCallback(() => {
    setPlaybackMode('paused');
    const target = alphaRef.current < 0.5 ? 1 : 0;
    setAlphaImmediate(target, target === 1 ? 1 : -1);
  }, [setAlphaImmediate]);

  const handleExecuteCommand = useCallback(
    (raw: string) => {
      const parsed = parseCommand(raw, provider.metadata.numLayers);
      switch (parsed.type) {
        case 'representation':
          handleSelectRepresentation(parsed.mode, parsed.blockIndex, parsed.altitude);
          break;
        case 'experiment':
          handleSelectExperiment(parsed.id);
          break;
        case 'alpha':
          setPlaybackMode('paused');
          setAlphaImmediate(parsed.value);
          setStatus({ message: `α → ${parsed.value.toFixed(2)}`, kind: 'ok' });
          break;
        case 'play':
          setPlaybackMode(parsed.mode);
          setStatus({ message: `playback → ${parsed.mode}`, kind: 'ok' });
          break;
        case 'steps':
          handleChangeSteps(parsed.stepA, parsed.stepB);
          break;
        case 'deform':
          setDeformMode(parsed.mode);
          setStatus({ message: `deform → ${parsed.mode}`, kind: 'ok' });
          break;
        case 'vectors':
          setShowDeltaVectors((prev) =>
            parsed.value === 'toggle' ? !prev : parsed.value === 'on'
          );
          setStatus({ message: `delta vectors ${parsed.value}`, kind: 'info' });
          break;
        case 'layout':
          switchLayout(parsed.mode);
          break;
        case 'shade':
          setShadeMode(parsed.mode);
          setStatus({ message: `shader → ${parsed.mode}`, kind: 'ok' });
          break;
        case 'contours':
          setContours(parsed.count);
          setStatus({ message: `contours → ${parsed.count}`, kind: 'ok' });
          break;
        case 'zoom_layer':
          zoomToLayer(parsed.layer, layout === 'spine');
          break;
        case 'zoom_reset':
          handleResetView();
          break;
        case 'select_tensor': {
          const q = parsed.query.toLowerCase();
          const found = tensorStats.find(
            (st) => st.shortName.toLowerCase().includes(q) || st.tensorId.toLowerCase().includes(q)
          );
          if (!found) {
            setStatus({ message: `No tensor matching "${parsed.query}"`, kind: 'error' });
          } else {
            handleSelectTensorStats(found);
          }
          break;
        }
        case 'pins':
          setShowLandmarkPins((prev) =>
            parsed.value === 'toggle' ? !prev : parsed.value === 'on'
          );
          break;
        case 'glimmer': {
          const next = parsed.value === 'toggle' ? !showGlimmer : parsed.value === 'on';
          setShowGlimmer(next);
          setStatus({ message: `Glimmer ${next ? 'awakened' : 'dismissed'}`, kind: 'info' });
          break;
        }
        case 'drawer':
          setDrawersOpen((prev) =>
            parsed.value === 'toggle' ? !prev : parsed.value === 'open'
          );
          break;
        case 'buf':
          setActiveTab(parsed.tab);
          break;
        case 'help':
          setShowHelp(true);
          break;
        case 'error':
          setStatus({ message: parsed.message, kind: 'error' });
          break;
      }
    },
    [
      handleChangeSteps,
      handleResetView,
      handleSelectExperiment,
      handleSelectRepresentation,
      handleSelectTensorStats,
      layout,
      provider.metadata.numLayers,
      setAlphaImmediate,
      showGlimmer,
      switchLayout,
      tensorStats,
      zoomToLayer,
    ]
  );

  // Fast keyboard workbench shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === ' ') {
        e.preventDefault();
        if (e.shiftKey) {
          setPlaybackMode((m) => (m === 'reverse' ? 'paused' : 'reverse'));
        } else {
          setPlaybackMode((m) => (m === 'forward' ? 'paused' : 'forward'));
        }
        return;
      }

      switch (e.key) {
        case 'Escape':
          if (showHelp) setShowHelp(false);
          else if (activeTab !== 'model') setActiveTab('model');
          break;
        case 'a':
          handleJumpEndpoint('A');
          break;
        case 'b':
          handleJumpEndpoint('B');
          break;
        case '[':
          setPlaybackMode('paused');
          setAlphaImmediate(alphaRef.current - 0.05, -1);
          break;
        case ']':
          setPlaybackMode('paused');
          setAlphaImmediate(alphaRef.current + 0.05, 1);
          break;
        case '1':
          switchLayout('wall');
          break;
        case '2':
          switchLayout('spine');
          break;
        case '3':
          switchLayout('curtain');
          break;
        case '4':
          switchLayout('torus');
          break;
        case '5':
          switchLayout('scatter');
          break;
        case '6':
          handleSelectRepresentation(representation === 'mlp-planet' ? 'atlas' : 'mlp-planet');
          break;
        case 'd':
          setShadeMode('delta-flow');
          setStatus({ message: 'shader → delta-flow', kind: 'ok' });
          break;
        case 'e':
          setShadeMode('state-echo');
          setStatus({ message: 'shader → state-echo', kind: 'ok' });
          break;
        case 's':
          setShadeMode('sign-crossing');
          setStatus({ message: 'shader → sign-crossing', kind: 'ok' });
          break;
        case 'c':
          setShadeMode('coherence-field');
          setStatus({ message: 'shader → coherence-field', kind: 'ok' });
          break;
        case 't':
          setShadeMode('tensor-energy');
          setStatus({ message: 'shader → tensor-energy', kind: 'ok' });
          break;
        case 'v':
          setShowDeltaVectors((v) => !v);
          break;
        case 'r':
          handleResetView();
          break;
        case '?':
          setShowHelp((v) => !v);
          break;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeTab, handleJumpEndpoint, handleResetView, handleSelectRepresentation, representation, setAlphaImmediate, showHelp, switchLayout]);

  const selectedTile = allTiles[selectedTileIndex] ?? allTiles[0];

  const cycleContours = useCallback(() => {
    setContours((cur) => {
      const idx = CONTOUR_PRESETS.indexOf(cur);
      const next = CONTOUR_PRESETS[(idx + 1) % CONTOUR_PRESETS.length];
      setStatus({ message: `contours → ${next}`, kind: 'info' });
      return next;
    });
  }, []);

  const cycleGain = useCallback(() => {
    setGainMode((cur) => {
      const idx = GAIN_PRESETS.indexOf(cur);
      const next = GAIN_PRESETS[(idx + 1) % GAIN_PRESETS.length];
      setStatus({ message: `Δ visual gain → ${next}`, kind: 'info' });
      return next;
    });
  }, []);

  const cycleSpeed = useCallback(() => {
    setSpeed((cur) => {
      const idx = SPEED_PRESETS.indexOf(cur);
      return SPEED_PRESETS[(idx + 1) % SPEED_PRESETS.length];
    });
  }, []);

  const shadeMeta = SHADE_MODE_META[shadeMode];

  return (
    <div className="workbench">
      <TopBar
        sourceMode={sourceMode}
        recordedLoading={recordedLoading}
        metadata={provider.metadata}
        summary={pair.summary}
        experimentId={experimentId}
        activeTab={activeTab}
        representation={representation}
        planetBlockIndex={planetBlockIndex}
        planetApproach={representation === 'mlp-planet' ? planetTelemetry.approach : undefined}
        layout={layout}
        shadeMode={shadeMode}
        deformMode={deformMode}
        gainMode={gainMode}
        contours={contours}
        morphProgress={morphProgress}
        instanceCount={allTiles.length}
        telemetry={representation === 'mlp-planet' ? planetTelemetry : telemetry}
        showLandmarkPins={showLandmarkPins}
        showDeltaVectors={showDeltaVectors}
        showGlimmer={showGlimmer}
        drawersOpen={drawersOpen}
        expandedLayer={expandedLayer}
        onSelectSource={handleSelectSource}
        onSelectExperiment={handleSelectExperiment}
        onSelectTab={setActiveTab}
        onSelectRepresentation={(m) => handleSelectRepresentation(m)}
        onSelectLayout={switchLayout}
        onSelectShade={(m) => {
          setShadeMode(m);
          setStatus({ message: `shader → ${m} (${SHADE_MODE_META[m].description})`, kind: 'ok' });
        }}
        onSelectDeform={(d) => {
          setDeformMode(d);
          setStatus({ message: `deform → ${d}`, kind: 'ok' });
        }}
        onCycleGain={cycleGain}
        onCycleContours={cycleContours}
        onTogglePins={() => setShowLandmarkPins((v) => !v)}
        onToggleVectors={() => setShowDeltaVectors((v) => !v)}
        onToggleGlimmer={() => setShowGlimmer((v) => !v)}
        onToggleDrawers={() => setDrawersOpen((v) => !v)}
        onResetView={handleResetView}
      />

      <main className="viewport-stage">
        {representation === 'mlp-planet' && planetSnapshot ? (
          <>
            <MlpPlanetScene
              snapshot={planetSnapshot}
              config={planetConfig}
              showLandmarkPins={showLandmarkPins && activeTab === 'model'}
              cameraFlight={cameraFlight}
              selectedTileIndex={selectedTile.globalIndex}
              onSelectElement={(globalIndex, statusText) => {
                setSelectedTileIndex(globalIndex);
                if (statusText) {
                  setStatus({ message: statusText, kind: 'info' });
                } else {
                  handleSelectTile(globalIndex);
                }
              }}
              onSwitchBlock={handleSwitchPlanetBlock}
              onTelemetry={setPlanetTelemetry}
            />
            {activeTab === 'model' && (
              <MlpPlanetControls
                snapshot={planetSnapshot}
                config={planetConfig}
                probe={planetProbe}
                telemetry={planetTelemetry}
                onChangeConfig={handleChangePlanetConfig}
                onSelectPreset={handleSelectPlanetPreset}
                onChangeProbe={setPlanetProbe}
                onSwitchBlock={handleSwitchPlanetBlock}
                onFlyToAltitude={flyPlanetAltitude}
              />
            )}
          </>
        ) : (
          <AtlasScene
            pair={pair}
            layoutSourceKey={sourceMode === 'recorded' ? 'recorded' : `synthetic:${experimentId}`}
            layout={layout}
            shadeMode={shadeMode}
            deformMode={deformMode}
            gainMode={gainMode}
            alpha={alpha}
            alphaRef={alphaRef}
            direction={direction}
            contours={contours}
            selectedTileIndex={selectedTile.globalIndex}
            hoveredTileIndex={hoveredTileIndex}
            focusedLayer={focusedLayer}
            expandedLayer={expandedLayer}
            showLandmarkPins={showLandmarkPins && activeTab === 'model'}
            showDeltaVectors={showDeltaVectors}
            showGlimmer={showGlimmer}
            cameraFlight={cameraFlight}
            onSelectTile={handleSelectTile}
            onHoverTile={setHoveredTileIndex}
            onLayoutComputed={handleLayoutComputed}
            onMorphProgress={setMorphProgress}
            onCameraTelemetry={setTelemetry}
          />
        )}

        {/* Floating Temporal Transport & Scrubber Dock */}
        {activeTab === 'model' && (
          <TemporalDock
            sourceMode={sourceMode}
            availableSteps={recordedMetadata?.parameter_steps ?? []}
            lossSeries={sourceMode === 'recorded' ? recordedMetadata?.training_loss : undefined}
            experimentId={experimentId}
            summary={pair.summary}
            alpha={alpha}
            direction={direction}
            playbackMode={playbackMode}
            speed={speed}
            stepA={stepA}
            stepB={stepB}
            onChangeAlpha={(v) => {
              setPlaybackMode('paused');
              setAlphaImmediate(v);
            }}
            onJumpEndpoint={handleJumpEndpoint}
            onSwapEndpoints={handleSwapEndpoints}
            onSetPlayback={setPlaybackMode}
            onCycleSpeed={cycleSpeed}
            onChangeSteps={handleChangeSteps}
            onAdvanceSequenceWindow={handleAdvanceSequenceWindow}
          />
        )}

        {/* Bottom-right Shader Legend & Spine Quick Expand */}
        {activeTab === 'model' && representation === 'atlas' && (
          <div className="viewport-hud-corner">
            {layout === 'spine' && (
              <div className="spine-quick-chip">
                {Array.from({ length: provider.metadata.numLayers }, (_, idx) => (
                  <button
                    key={idx}
                    type="button"
                    className={`mini-btn ${expandedLayer === idx ? 'mini-btn--accent' : ''}`}
                    onClick={() => zoomToLayer(idx, true)}
                  >
                    expand B{idx}
                  </button>
                ))}
                {expandedLayer !== null && (
                  <button type="button" className="mini-btn" onClick={handleResetView}>
                    collapse
                  </button>
                )}
              </div>
            )}
            <div className="shader-legend">
              <span className="legend-title">{shadeMeta.label}</span>
              <span className={`legend-bar legend-bar--${shadeMode}`} />
              <span className="legend-ticks">{shadeMeta.legendTicks}</span>
            </div>
          </div>
        )}

        <BufferOverlays
          activeTab={activeTab}
          representation={representation}
          shadeMode={shadeMode}
          deformMode={deformMode}
          alpha={alpha}
          direction={direction}
          contours={contours}
          morphProgress={morphProgress}
          selectedTileIndex={selectedTile.globalIndex}
          focusedLayer={focusedLayer}
          summary={pair.summary}
          topChanges={topChanges}
          showHelp={showHelp}
          onCloseOverlay={() => setActiveTab('model')}
          onCloseHelp={() => setShowHelp(false)}
          onSelectShade={(m) => setShadeMode(m)}
          onJumpToElement={handleJumpToElement}
        />
      </main>

      {drawersOpen && (
        <div className="bottom-drawers">
          <HexDumpPane
            pair={pair}
            tile={selectedTile}
            alpha={alpha}
            onSelectElement={handleSelectTile}
          />
          <OutliersHealthPane
            tensorStats={tensorStats}
            healthReport={healthReport}
            selectedTensorId={selectedTile.tensorId}
            onSelectTensor={handleSelectTensorStats}
          />
        </div>
      )}

      <CommandLine
        statusMessage={status.message}
        statusKind={status.kind}
        onExecute={handleExecuteCommand}
      />
    </div>
  );
};
