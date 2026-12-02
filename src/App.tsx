import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  getDefaultCheckpointProvider,
  type LayerOutlierSummary,
  type TileSummary,
} from './data';
import {
  AtlasScene,
  computeLayout,
  type CameraFlightRequest,
  type CameraTelemetry,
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
  TopBar,
  type BufferTab,
} from './ui';

const CONTOUR_PRESETS = [10, 20, 5, 0];

function computeCameraForLayer(
  mode: LayoutMode,
  center: [number, number, number],
  isExpandedSpine: boolean
): { position: [number, number, number]; target: [number, number, number] } {
  const [cx, cy, cz] = center;
  switch (mode) {
    case 'wall':
      return {
        position: [cx + 5.5, cy + 9.5, cz + 11.5],
        target: [cx, cy + 0.4, cz],
      };
    case 'spine':
      return isExpandedSpine
        ? {
            position: [13.5, cy + 5.8, 16.5],
            target: [0, cy, 0],
          }
        : {
            position: [7.5, cy + 2.2, 9.5],
            target: [0, cy, 0],
          };
    case 'curtain': {
      // Position camera inward looking toward the curved curtain segment
      const len = Math.max(1, Math.hypot(cx, cz));
      const nx = cx / len;
      const nz = cz / len;
      return {
        position: [cx - nx * 13.5, cy + 2.8, cz - nz * 13.5],
        target: [cx, cy, cz],
      };
    }
    case 'torus': {
      const len = Math.max(1, Math.hypot(cx, cz));
      const nx = cx / len;
      const nz = cz / len;
      return {
        position: [cx + nx * 16.0, cy + 7.5, cz + nz * 16.0],
        target: [cx, cy, cz],
      };
    }
    case 'scatter':
      return {
        position: [cx + 12.0, cy + 6.5, cz + 14.0],
        target: [cx, cy, cz],
      };
  }
}

function findInitialSignatureTile(tiles: readonly TileSummary[]): number {
  // Prefer the signature L27.gate[2176:2304, 256:384] hotspot tile
  const exact = tiles.find(
    (t) =>
      t.layerIndex === 27 &&
      t.component === 'gate_proj' &&
      t.rowStart <= 2208 &&
      2208 < t.rowEnd &&
      t.colStart <= 292 &&
      292 < t.colEnd
  );
  if (exact) return exact.globalIndex;
  const fallback = tiles.find((t) => t.layerIndex === 27 && t.isOutlier);
  return fallback?.globalIndex ?? 0;
}

export const App: React.FC = () => {
  const provider = useMemo(() => getDefaultCheckpointProvider(), []);
  const allTiles = useMemo(() => provider.getAllTiles(), [provider]);
  const layerSummaries = useMemo(() => provider.getLayerOutlierSummaries(), [provider]);
  const healthReport = useMemo(() => provider.runHealthCheck(), [provider]);
  const topOutliers = useMemo(() => provider.getTopOutlierTiles(64), [provider]);

  const [activeTab, setActiveTab] = useState<BufferTab>('model');
  const [layout, setLayout] = useState<LayoutMode>('wall');
  const [shadeMode, setShadeMode] = useState<ShadeMode>('hypso');
  const [contours, setContours] = useState<number>(10);
  const [selectedTileIndex, setSelectedTileIndex] = useState<number>(() =>
    findInitialSignatureTile(allTiles)
  );
  const [hoveredTileIndex, setHoveredTileIndex] = useState<number | null>(null);
  const [focusedLayer, setFocusedLayer] = useState<number | null>(null);
  const [expandedLayer, setExpandedLayer] = useState<number | null>(null);
  const [showLandmarkPins, setShowLandmarkPins] = useState<boolean>(true);
  const [drawersOpen, setDrawersOpen] = useState<boolean>(true);
  const [showHelp, setShowHelp] = useState<boolean>(false);

  const [morphProgress, setMorphProgress] = useState<number>(1.0);
  const [telemetry, setTelemetry] = useState<CameraTelemetry>({
    distance: 53.0,
    yawDeg: 31,
    pitchDeg: 34,
    fps: 60,
  });

  const [status, setStatus] = useState<{ message: string; kind: 'info' | 'ok' | 'error' }>({
    message: 'Qwen3-0.6B ready · press `:` for commands (e.g. :layout spine, :zoom layer 27)',
    kind: 'info',
  });

  const activeLayoutRef = useRef<LayoutResult | null>(null);
  const flightCounterRef = useRef(1);
  const [cameraFlight, setCameraFlight] = useState<CameraFlightRequest | null>(null);

  const flyCamera = useCallback(
    (position: [number, number, number], target: [number, number, number], duration = 1.15) => {
      flightCounterRef.current += 1;
      setCameraFlight({ id: flightCounterRef.current, position, target, duration });
    },
    []
  );

  const handleLayoutComputed = useCallback((res: LayoutResult) => {
    activeLayoutRef.current = res;
  }, []);

  const switchLayout = useCallback(
    (nextLayout: LayoutMode) => {
      setLayout(nextLayout);
      setActiveTab('model');
      setFocusedLayer(null);
      if (nextLayout !== 'spine') {
        setExpandedLayer(null);
      }
      const nextRes = computeLayout(nextLayout, provider, nextLayout === 'spine' ? expandedLayer : null);
      flyCamera(nextRes.defaultCamera.position, nextRes.defaultCamera.target, 1.25);
      setStatus({
        message: `layout → ${nextLayout}${nextLayout === 'scatter' ? ' [log(RMS), max|w|, kurtosis]' : ''}`,
        kind: 'ok',
      });
    },
    [expandedLayer, flyCamera, provider]
  );

  const zoomToLayer = useCallback(
    (layerIdx: number, preferSpineExpand = false) => {
      const targetLayout: LayoutMode = preferSpineExpand ? 'spine' : layout;
      if (preferSpineExpand && layout !== 'spine') {
        setLayout('spine');
      }
      setActiveTab('model');
      setFocusedLayer(layerIdx);

      const willExpand = targetLayout === 'spine' && layerIdx >= 0 && layerIdx < 28;
      if (willExpand) {
        setExpandedLayer(layerIdx);
      } else {
        setExpandedLayer(null);
      }

      // Compute destination center cleanly (including expanded spine coordinates!)
      const destRes = computeLayout(targetLayout, provider, willExpand ? layerIdx : null);
      const center = destRes.layerCenters.get(layerIdx) ?? [0, 0, 0];
      const cam = computeCameraForLayer(targetLayout, center, willExpand);
      flyCamera(cam.position, cam.target, 1.2);

      // Sync selected tile & :hexdump to this layer's dominant outlier tile
      const summary = layerSummaries.find((s) => s.layerIndex === layerIdx);
      if (summary) {
        setSelectedTileIndex(summary.dominantTileIndex);
      }

      const label =
        layerIdx === -1 ? 'embed_tokens' : layerIdx === 28 ? 'lm_head' : `L${String(layerIdx).padStart(2, '0')}`;
      setStatus({
        message: willExpand
          ? `zoomed ${label} · expanded 9 orbiting sub-shells`
          : `focused ${label} · synced :hexdump to peak tile`,
        kind: 'ok',
      });
    },
    [flyCamera, layerSummaries, layout, provider]
  );

  const handleResetView = useCallback(() => {
    setFocusedLayer(null);
    setExpandedLayer(null);
    setActiveTab('model');
    const res = computeLayout(layout, provider, null);
    flyCamera(res.defaultCamera.position, res.defaultCamera.target, 1.0);
    setStatus({ message: `camera & focus reset (${layout})`, kind: 'info' });
  }, [flyCamera, layout, provider]);

  const handleSelectTile = useCallback(
    (tileIndex: number) => {
      setSelectedTileIndex(tileIndex);
      const t = allTiles[tileIndex];
      if (t) {
        setStatus({
          message: `:hexdump ${t.shortName}[${t.rowStart}:${t.rowEnd}, ${t.colStart}:${t.colEnd}] · max|w|=${t.maxAbs.toFixed(t.maxAbs >= 10 ? 1 : 3)}`,
          kind: 'info',
        });
      }
    },
    [allTiles]
  );

  const handleClickLayerSummary = useCallback(
    (summary: LayerOutlierSummary) => {
      zoomToLayer(summary.layerIndex, false);
    },
    [zoomToLayer]
  );

  const handleJumpToOutlierTile = useCallback(
    (tile: TileSummary) => {
      setActiveTab('model');
      setSelectedTileIndex(tile.globalIndex);
      setFocusedLayer(tile.layerIndex);
      const res = activeLayoutRef.current ?? computeLayout(layout, provider, expandedLayer);
      const i3 = tile.globalIndex * 3;
      const tx = res.positions[i3] ?? 0;
      const ty = res.positions[i3 + 1] ?? 0;
      const tz = res.positions[i3 + 2] ?? 0;
      flyCamera([tx + 5.5, ty + 4.8, tz + 7.2], [tx, ty, tz], 1.1);
      setStatus({
        message: `jumped to ${tile.shortName}[${tile.rowStart}:${tile.rowEnd}, ${tile.colStart}:${tile.colEnd}]`,
        kind: 'ok',
      });
    },
    [expandedLayer, flyCamera, layout, provider]
  );

  const handleExecuteCommand = useCallback(
    (raw: string) => {
      const parsed = parseCommand(raw);
      switch (parsed.type) {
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
          const matchingTiles = allTiles.filter(
            (t) =>
              t.shortName.toLowerCase().includes(q) || t.tensorId.toLowerCase().includes(q)
          );
          if (matchingTiles.length === 0) {
            setStatus({ message: `No tensor matching "${parsed.query}"`, kind: 'error' });
          } else {
            // Pick highest-magnitude tile in that tensor
            let best = matchingTiles[0];
            for (const cand of matchingTiles) {
              if (cand.maxAbs > best.maxAbs) best = cand;
            }
            handleJumpToOutlierTile(best);
          }
          break;
        }
        case 'pins':
          setShowLandmarkPins((prev) =>
            parsed.value === 'toggle' ? !prev : parsed.value === 'on'
          );
          setStatus({ message: `landmark pins ${parsed.value}`, kind: 'info' });
          break;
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
    [allTiles, handleJumpToOutlierTile, handleResetView, layout, switchLayout, zoomToLayer]
  );

  // Fast single-key Vi/workbench shortcuts when command input is not focused
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      switch (e.key) {
        case 'Escape':
          if (showHelp) setShowHelp(false);
          else if (activeTab !== 'model') setActiveTab('model');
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
        case 'h':
          setShadeMode('hypso');
          setStatus({ message: 'shader → hypso', kind: 'ok' });
          break;
        case 'b':
          setShadeMode('bf16-lattice');
          setStatus({ message: 'shader → bf16-lattice', kind: 'ok' });
          break;
        case 'x':
          setShadeMode('outlier-xray');
          setStatus({ message: 'shader → outlier-xray', kind: 'ok' });
          break;
        case 'p':
          setShadeMode('sign-polarity');
          setStatus({ message: 'shader → sign-polarity', kind: 'ok' });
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
  }, [activeTab, handleResetView, showHelp, switchLayout]);

  const selectedTile = allTiles[selectedTileIndex] ?? allTiles[0];
  const selectedSlice = useMemo(
    () => provider.getTileSlice(selectedTile.globalIndex),
    [provider, selectedTile.globalIndex]
  );

  const cycleContours = useCallback(() => {
    setContours((cur) => {
      const idx = CONTOUR_PRESETS.indexOf(cur);
      const next = CONTOUR_PRESETS[(idx + 1) % CONTOUR_PRESETS.length];
      setStatus({ message: `contours → ${next}`, kind: 'info' });
      return next;
    });
  }, []);

  return (
    <div className="workbench">
      <TopBar
        metadata={provider.metadata}
        activeTab={activeTab}
        layout={layout}
        shadeMode={shadeMode}
        contours={contours}
        morphProgress={morphProgress}
        instanceCount={allTiles.length}
        telemetry={telemetry}
        showLandmarkPins={showLandmarkPins}
        drawersOpen={drawersOpen}
        expandedLayer={expandedLayer}
        onSelectTab={setActiveTab}
        onSelectLayout={switchLayout}
        onSelectShade={(m) => {
          setShadeMode(m);
          setStatus({ message: `shader → ${m}`, kind: 'ok' });
        }}
        onCycleContours={cycleContours}
        onTogglePins={() => setShowLandmarkPins((v) => !v)}
        onToggleDrawers={() => setDrawersOpen((v) => !v)}
        onResetView={handleResetView}
      />

      <main className="viewport-stage">
        <AtlasScene
          provider={provider}
          layout={layout}
          shadeMode={shadeMode}
          contours={contours}
          selectedTileIndex={selectedTile.globalIndex}
          hoveredTileIndex={hoveredTileIndex}
          focusedLayer={focusedLayer}
          expandedLayer={expandedLayer}
          showLandmarkPins={showLandmarkPins && activeTab === 'model'}
          cameraFlight={cameraFlight}
          onSelectTile={handleSelectTile}
          onHoverTile={setHoveredTileIndex}
          onLayoutComputed={handleLayoutComputed}
          onMorphProgress={setMorphProgress}
          onCameraTelemetry={setTelemetry}
        />

        {/* Compact floating legend & quick spine-zoom chip */}
        {activeTab === 'model' && (
          <div className="viewport-hud-corner">
            {layout === 'spine' && (
              <div className="spine-quick-chip">
                <button
                  type="button"
                  className="mini-btn mini-btn--accent"
                  onClick={() => zoomToLayer(27, true)}
                >
                  :zoom layer 27
                </button>
                {expandedLayer !== null && (
                  <button type="button" className="mini-btn" onClick={handleResetView}>
                    collapse
                  </button>
                )}
              </div>
            )}
            <div className="shader-legend">
              <span className="legend-title">{shadeMode}</span>
              {shadeMode === 'hypso' && (
                <>
                  <span className="legend-bar legend-bar--hypso" />
                  <span className="legend-ticks">low → ridge → outlier</span>
                </>
              )}
              {shadeMode === 'bf16-lattice' && (
                <>
                  <span className="legend-bar legend-bar--lattice" />
                  <span className="legend-ticks">alloy → gold → spike</span>
                </>
              )}
              {shadeMode === 'outlier-xray' && (
                <>
                  <span className="legend-bar legend-bar--xray" />
                  <span className="legend-ticks">|w|&lt;3σ glass · &gt;3σ neon</span>
                </>
              )}
              {shadeMode === 'sign-polarity' && (
                <>
                  <span className="legend-bar legend-bar--sign" />
                  <span className="legend-ticks">-cyan | 0 | +amber</span>
                </>
              )}
            </div>
          </div>
        )}

        <BufferOverlays
          activeTab={activeTab}
          shadeMode={shadeMode}
          contours={contours}
          morphProgress={morphProgress}
          selectedTileIndex={selectedTile.globalIndex}
          focusedLayer={focusedLayer}
          topOutliers={topOutliers}
          showHelp={showHelp}
          onCloseOverlay={() => setActiveTab('model')}
          onCloseHelp={() => setShowHelp(false)}
          onSelectShade={(m) => setShadeMode(m)}
          onJumpToOutlierTile={handleJumpToOutlierTile}
        />
      </main>

      {drawersOpen && (
        <div className="bottom-drawers">
          <HexDumpPane tile={selectedTile} slice={selectedSlice} />
          <OutliersHealthPane
            layerSummaries={layerSummaries}
            healthReport={healthReport}
            focusedLayer={focusedLayer}
            selectedLayer={selectedTile.layerIndex}
            onClickLayer={handleClickLayerSummary}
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
