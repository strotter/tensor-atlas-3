import React from 'react';
import type { ModelMetadata } from '../data';
import type { CameraTelemetry, LayoutMode, ShadeMode } from '../scene';
import type { BufferTab } from './commands';

export interface TopBarProps {
  metadata: ModelMetadata;
  activeTab: BufferTab;
  layout: LayoutMode;
  shadeMode: ShadeMode;
  contours: number;
  morphProgress: number;
  instanceCount: number;
  telemetry: CameraTelemetry;
  showLandmarkPins: boolean;
  drawersOpen: boolean;
  expandedLayer: number | null;
  onSelectTab: (tab: BufferTab) => void;
  onSelectLayout: (mode: LayoutMode) => void;
  onSelectShade: (mode: ShadeMode) => void;
  onCycleContours: () => void;
  onTogglePins: () => void;
  onToggleDrawers: () => void;
  onResetView: () => void;
}

const LAYOUT_OPTIONS: { id: LayoutMode; label: string }[] = [
  { id: 'wall', label: 'wall' },
  { id: 'spine', label: 'spine' },
  { id: 'curtain', label: 'curtain' },
  { id: 'torus', label: 'torus' },
  { id: 'scatter', label: 'scatter' },
];

const SHADE_OPTIONS: { id: ShadeMode; label: string }[] = [
  { id: 'hypso', label: 'hypso' },
  { id: 'bf16-lattice', label: 'bf16-lattice' },
  { id: 'outlier-xray', label: 'outlier-xray' },
  { id: 'sign-polarity', label: 'sign-polarity' },
];

export const TopBar: React.FC<TopBarProps> = ({
  metadata,
  activeTab,
  layout,
  shadeMode,
  contours,
  morphProgress,
  instanceCount,
  telemetry,
  showLandmarkPins,
  drawersOpen,
  expandedLayer,
  onSelectTab,
  onSelectLayout,
  onSelectShade,
  onCycleContours,
  onTogglePins,
  onToggleDrawers,
  onResetView,
}) => {
  const vertexCount = instanceCount * 24;
  const instK = `${(instanceCount / 1000).toFixed(1)}k`;
  const vertK = `${(vertexCount / 1000).toFixed(0)}k`;

  return (
    <header className="topbar">
      {/* Row 1: Buffer Tabs + GPU & Camera Telemetry */}
      <div className="topbar-row topbar-row--primary">
        <div className="topbar-left">
          <div className="brand-badge">
            <span className="brand-dot" />
            <span className="brand-title">WEIGHT ATLAS</span>
            <span className="brand-sub">
              {metadata.name} · {metadata.numLayers}L · {metadata.dtype}
            </span>
          </div>

          <nav className="buffer-tabs" aria-label="Workbench buffers">
            <button
              type="button"
              className={`buf-tab ${activeTab === 'model' ? 'buf-tab--active' : ''}`}
              onClick={() => onSelectTab('model')}
            >
              <span className="buf-idx">1:</span>model.safetensors
            </button>
            <button
              type="button"
              className={`buf-tab ${activeTab === 'shader' ? 'buf-tab--active' : ''}`}
              onClick={() => onSelectTab('shader')}
            >
              <span className="buf-idx">2:</span>atlas.glsl
            </button>
            <button
              type="button"
              className={`buf-tab ${activeTab === 'outliers' ? 'buf-tab--active' : ''}`}
              onClick={() => onSelectTab('outliers')}
            >
              <span className="buf-idx">3:</span>outliers.log
            </button>
          </nav>
        </div>

        <div className="topbar-telemetry">
          <span className="tele-group">
            <span className="tele-k">inst</span>
            <span className="tele-v">{instK}</span>
            <span className="tele-k">verts</span>
            <span className="tele-v">{vertK}</span>
            <span className="tele-tag">MSAA 4x</span>
            <span className="tele-v tele-v--fps">{telemetry.fps}fps</span>
          </span>
          <span className="tele-divider">|</span>
          <span className="tele-group">
            <span className="tele-k">layout</span>
            <span className="tele-v tele-v--accent">
              {layout}
              {layout === 'spine' && expandedLayer !== null
                ? `[L${String(expandedLayer).padStart(2, '0')}]`
                : ''}
            </span>
            <span className="tele-k">morph</span>
            <span className={`tele-v ${morphProgress < 0.99 ? 'tele-v--warn' : ''}`}>
              {morphProgress.toFixed(2)}
            </span>
            <span className="tele-k">d</span>
            <span className="tele-v">{telemetry.distance.toFixed(1)}</span>
            <span className="tele-k">yaw</span>
            <span className="tele-v">{Math.round(telemetry.yawDeg)}°</span>
            <span className="tele-k">pit</span>
            <span className="tele-v">{Math.round(telemetry.pitchDeg)}°</span>
          </span>
        </div>
      </div>

      {/* Row 2: Quick Action Chips (Layouts, Shaders, Contours, View Toggles) */}
      <div className="topbar-row topbar-row--controls">
        <div className="chip-strip">
          <span className="strip-label">:layout</span>
          {LAYOUT_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`hud-chip ${layout === opt.id ? 'hud-chip--active' : ''}`}
              onClick={() => onSelectLayout(opt.id)}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <span className="ctrl-divider" />

        <div className="chip-strip">
          <span className="strip-label">:shade</span>
          {SHADE_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`hud-chip hud-chip--shade ${shadeMode === opt.id ? 'hud-chip--active-amber' : ''}`}
              onClick={() => onSelectShade(opt.id)}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <span className="ctrl-divider" />

        <div className="chip-strip chip-strip--right">
          <button
            type="button"
            className="hud-chip"
            onClick={onCycleContours}
            title="Cycle contour line density (or run :contours N)"
          >
            contours <span className="chip-num">{contours}</span>
          </button>
          <button
            type="button"
            className={`hud-chip ${showLandmarkPins ? 'hud-chip--active' : ''}`}
            onClick={onTogglePins}
            title="Toggle 3D landmark outlier pins"
          >
            pins:{showLandmarkPins ? 'on' : 'off'}
          </button>
          <button
            type="button"
            className={`hud-chip ${drawersOpen ? 'hud-chip--active' : ''}`}
            onClick={onToggleDrawers}
            title="Toggle bottom inspector drawers"
          >
            drawers:{drawersOpen ? 'on' : 'off'}
          </button>
          <button
            type="button"
            className="hud-chip"
            onClick={onResetView}
            title="Reset camera and clear layer focus (:reset)"
          >
            :reset
          </button>
        </div>
      </div>
    </header>
  );
};
