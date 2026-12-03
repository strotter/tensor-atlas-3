import React from 'react';
import {
  SYNTHETIC_EXPERIMENTS,
  type ExperimentId,
  type ModelMetadata,
  type TemporalSummary,
} from '../data';
import type { CameraTelemetry, DeformMode, DeltaGainMode, LayoutMode, ShadeMode } from '../scene';
import type { BufferTab, RepresentationMode } from './commands';

export interface TopBarProps {
  sourceMode: 'synthetic' | 'recorded';
  recordedLoading: boolean;
  metadata: ModelMetadata;
  summary: TemporalSummary;
  experimentId: ExperimentId;
  activeTab: BufferTab;
  representation: RepresentationMode;
  planetBlockIndex: number;
  planetApproach?: number;
  layout: LayoutMode;
  shadeMode: ShadeMode;
  deformMode: DeformMode;
  gainMode: DeltaGainMode;
  contours: number;
  morphProgress: number;
  instanceCount: number;
  telemetry: CameraTelemetry;
  showLandmarkPins: boolean;
  showDeltaVectors: boolean;
  showGlimmer: boolean;
  drawersOpen: boolean;
  expandedLayer: number | null;
  onSelectSource: (source: 'synthetic' | 'recorded') => void;
  onSelectExperiment: (id: ExperimentId) => void;
  onSelectTab: (tab: BufferTab) => void;
  onSelectRepresentation: (mode: RepresentationMode) => void;
  onSelectLayout: (mode: LayoutMode) => void;
  onSelectShade: (mode: ShadeMode) => void;
  onSelectDeform: (mode: DeformMode) => void;
  onCycleGain: () => void;
  onCycleContours: () => void;
  onTogglePins: () => void;
  onToggleVectors: () => void;
  onToggleGlimmer: () => void;
  onToggleDrawers: () => void;
  onResetView: () => void;
}

const LAYOUT_OPTIONS: { id: LayoutMode; label: string }[] = [
  { id: 'wall', label: 'wall' },
  { id: 'spine', label: 'spine' },
  { id: 'curtain', label: 'curtain' },
  { id: 'torus', label: 'torus' },
  { id: 'scatter', label: 'phase-scatter' },
];

const SHADE_OPTIONS: { id: ShadeMode; label: string }[] = [
  { id: 'delta-flow', label: 'delta-flow' },
  { id: 'state-echo', label: 'state-echo' },
  { id: 'sign-crossing', label: 'sign-crossing' },
  { id: 'coherence-field', label: 'coherence' },
  { id: 'tensor-energy', label: 'tensor-energy' },
];

const DEFORM_OPTIONS: { id: DeformMode; label: string }[] = [
  { id: 'relief', label: 'relief' },
  { id: 'bipolar-delta', label: 'bipolar-Δ' },
  { id: 'state-height', label: 'state-w(t)' },
];

export const TopBar: React.FC<TopBarProps> = ({
  sourceMode,
  recordedLoading,
  metadata,
  summary,
  experimentId,
  activeTab,
  representation,
  planetBlockIndex,
  planetApproach,
  layout,
  shadeMode,
  deformMode,
  gainMode,
  contours,
  morphProgress,
  instanceCount,
  telemetry,
  showLandmarkPins,
  showDeltaVectors,
  showGlimmer,
  drawersOpen,
  expandedLayer,
  onSelectSource,
  onSelectExperiment,
  onSelectTab,
  onSelectRepresentation,
  onSelectLayout,
  onSelectShade,
  onSelectDeform,
  onCycleGain,
  onCycleContours,
  onTogglePins,
  onToggleVectors,
  onToggleGlimmer,
  onToggleDrawers,
  onResetView,
}) => {
  const instK = `${(instanceCount / 1000).toFixed(1)}k`;

  return (
    <header className="topbar">
      {/* Row 1: Identity + Buffer Tabs + Live Telemetry */}
      <div className="topbar-row topbar-row--primary">
        <div className="topbar-left">
          <div className="brand-badge">
            <span className="brand-dot" />
            <span className="brand-title">TENSOR ATLAS</span>
            <span className="brand-sub">
              {metadata.numLayers}L · {metadata.numAttentionHeads}H · d{metadata.hiddenSize} · mlp
              {metadata.intermediateSize} · {metadata.dtype} · {metadata.totalCheckpoints ?? 301} ckpts
            </span>
          </div>

          <nav className="buffer-tabs" aria-label="Workbench buffers">
            <button
              type="button"
              className={`buf-tab ${activeTab === 'model' ? 'buf-tab--active' : ''}`}
              onClick={() => onSelectTab('model')}
            >
              <span className="buf-idx">1:</span>temporal.atlas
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
              <span className="buf-idx">3:</span>deltas.log
            </button>
          </nav>
        </div>

        <div className="topbar-telemetry">
          <span className="tele-group">
            <span className="tele-k">elems</span>
            <span className="tele-v">{instK}</span>
            <span className="tele-k">max|Δ|</span>
            <span className={`tele-v ${summary.isIdentical ? 'tele-v--muted' : 'tele-v--amber'}`}>
              {summary.isIdentical ? '0.0000' : summary.globalMaxAbsDelta.toFixed(4)}
            </span>
            <span className="tele-k">flips</span>
            <span className={`tele-v ${summary.signFlipCount > 0 ? 'tele-v--magenta' : ''}`}>
              {summary.signFlipCount}
            </span>
            <span className="tele-v tele-v--fps">{telemetry.fps}fps</span>
          </span>
          <span className="tele-divider">|</span>
          <span className="tele-group">
            <span className="tele-k">{representation === 'mlp-planet' ? 'view' : 'layout'}</span>
            <span className="tele-v tele-v--accent">
              {representation === 'mlp-planet'
                ? `mlp-planet[B${planetBlockIndex}]`
                : `${layout}${layout === 'spine' && expandedLayer !== null ? `[B${expandedLayer}]` : ''}`}
            </span>
            {representation === 'mlp-planet' && planetApproach !== undefined && (
              <>
                <span className="tele-k">depth</span>
                <span className="tele-v tele-v--warn">{Math.round(planetApproach * 100)}%</span>
              </>
            )}
            {representation === 'atlas' && morphProgress < 0.99 && (
              <>
                <span className="tele-k">morph</span>
                <span className="tele-v tele-v--warn">{morphProgress.toFixed(2)}</span>
              </>
            )}
            <span className="tele-k">d</span>
            <span className="tele-v">{telemetry.distance.toFixed(1)}</span>
          </span>
        </div>
      </div>

      {/* Row 2: Visual Language Controls (Layouts, Shaders, Geometry Deformation, Overlays) */}
      <div className="topbar-row topbar-row--controls">
        <div className="chip-strip">
          <span className="strip-label">:layout</span>
          {LAYOUT_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`hud-chip ${representation === 'atlas' && layout === opt.id ? 'hud-chip--active' : ''}`}
              onClick={() => onSelectLayout(opt.id)}
            >
              {opt.label}
            </button>
          ))}
          <button
            type="button"
            className={`hud-chip hud-chip--planet ${representation === 'mlp-planet' ? 'hud-chip--active-planet' : ''}`}
            onClick={() =>
              onSelectRepresentation(representation === 'mlp-planet' ? 'atlas' : 'mlp-planet')
            }
            title="Isolated experimental planetary MLP representation (key: 6 · :planet)"
          >
            ◉ mlp-planet
          </button>
        </div>

        <span className="ctrl-divider" />

        <div className="chip-strip">
          <span className="strip-label">:shade</span>
          {SHADE_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`hud-chip ${shadeMode === opt.id ? 'hud-chip--active-amber' : ''}`}
              onClick={() => onSelectShade(opt.id)}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <span className="ctrl-divider" />

        <div className="chip-strip">
          <span className="strip-label">:deform</span>
          {DEFORM_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`hud-chip ${deformMode === opt.id ? 'hud-chip--active-emerald' : ''}`}
              onClick={() => onSelectDeform(opt.id)}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className="chip-strip chip-strip--right">
          <button
            type="button"
            className={`hud-chip ${showGlimmer ? 'hud-chip--active-glimmer' : ''}`}
            onClick={onToggleGlimmer}
            title="Wake or dismiss Glimmer, the tensor atlas companion (:glimmer toggle)"
            aria-pressed={showGlimmer}
          >
            ✦ Glimmer:{showGlimmer ? 'on' : 'off'}
          </button>
          <button
            type="button"
            className="hud-chip"
            onClick={onCycleGain}
            title="Cycle Δ visual sensitivity gain (auto / 1x true scale / 3x boost)"
          >
            gain:<span className="chip-num">{gainMode}</span>
          </button>
          <button
            type="button"
            className={`hud-chip ${showDeltaVectors ? 'hud-chip--active-magenta' : ''}`}
            onClick={onToggleVectors}
            title="Toggle 3D A→B delta displacement stems (key: v)"
          >
            vec:{showDeltaVectors ? 'on' : 'off'}
          </button>
          <button
            type="button"
            className="hud-chip"
            onClick={onCycleContours}
            title="Cycle contour line density"
          >
            iso:<span className="chip-num">{contours}</span>
          </button>
          <button
            type="button"
            className={`hud-chip ${showLandmarkPins ? 'hud-chip--active' : ''}`}
            onClick={onTogglePins}
            title="Toggle 3D stage & peak-change callout pins"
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
            title="Reset camera and focus (:reset)"
          >
            :reset
          </button>
        </div>
      </div>

      {/* Row 3: Data source and synthetic experiments */}
      <div className="topbar-row topbar-row--experiments">
        <div className="chip-strip">
          <span className="strip-label">:source</span>
          <button
            type="button"
            className={`hud-chip ${sourceMode === 'synthetic' ? 'hud-chip--active' : ''}`}
            onClick={() => onSelectSource('synthetic')}
          >
            synthetic
          </button>
          <button
            type="button"
            className={`hud-chip ${sourceMode === 'recorded' ? 'hud-chip--active-amber' : ''}`}
            onClick={() => onSelectSource('recorded')}
          >
            recorded{recordedLoading ? ' · loading' : ''}
          </button>
        </div>
        {sourceMode === 'synthetic' ? (
          <div className="chip-strip">
            <span className="strip-label">:exp</span>
            {SYNTHETIC_EXPERIMENTS.map((exp) => (
              <button
                key={exp.id}
                type="button"
                className={`hud-chip hud-chip--exp ${experimentId === exp.id ? 'hud-chip--active' : ''}`}
                onClick={() => onSelectExperiment(exp.id)}
                title={`${exp.name}: ${exp.description}`}
              >
                {exp.shortLabel}
              </button>
            ))}
          </div>
        ) : (
          <div className="exp-tagline" title="Recorded arithmetic-motif parameter checkpoints and training loss">
            RECORDED · arithmetic-motif-v32 · select A → B checkpoint steps
          </div>
        )}
        {sourceMode === 'synthetic' && (
          <div className="exp-tagline" title={summary.experimentName}>
            {SYNTHETIC_EXPERIMENTS.find((e) => e.id === experimentId)?.tagline}
          </div>
        )}
      </div>
    </header>
  );
};
