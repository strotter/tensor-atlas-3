import React, { useState } from 'react';
import type { MlpComputationSnapshot, MlpProbeSelection, SignalBasis } from './mlpComputation';
import type { PlanetaryTelemetry } from './MlpPlanetScene';
import {
  ALTITUDE_STOPS,
  PLANETARY_VISUAL_PRESETS,
  type AltitudeStopId,
  type FilamentStyle,
  type NeuronArrangement,
  type PlanetaryShaderTheme,
  type PlanetaryVisualConfig,
  type SpatialTopology,
  type TransitionCurve,
} from './visualConfig';

export interface MlpPlanetControlsProps {
  snapshot: MlpComputationSnapshot;
  config: PlanetaryVisualConfig;
  probe: MlpProbeSelection;
  telemetry: PlanetaryTelemetry;
  onChangeConfig: (patch: Partial<PlanetaryVisualConfig>) => void;
  onSelectPreset: (presetId: string) => void;
  onChangeProbe: (nextProbe: MlpProbeSelection) => void;
  onSwitchBlock: (blockIndex: number) => void;
  onFlyToAltitude: (stopId: AltitudeStopId) => void;
  onEnterCinematic: () => void;
}

const BASIS_OPTIONS: { id: SignalBasis; label: string }[] = [
  { id: 'activation-flow', label: 'act-flow' },
  { id: 'weight-coupling', label: 'weight' },
  { id: 'temporal-delta', label: 'Δ-change' },
];

const TOPOLOGY_OPTIONS: { id: SpatialTopology; label: string }[] = [
  { id: 'concentric-shells', label: 'concentric' },
  { id: 'bipolar-axis', label: 'bipolar' },
  { id: 'helical-astrolabe', label: 'astrolabe' },
];

const ARRANGEMENT_OPTIONS: { id: NeuronArrangement; label: string }[] = [
  { id: 'functional-affinity', label: 'affinity' },
  { id: 'index-canonical', label: 'canonical' },
];

const FILAMENT_OPTIONS: { id: FilamentStyle; label: string }[] = [
  { id: 'geodesic-arc', label: 'geodesic' },
  { id: 'crystalline-chord', label: 'chord' },
  { id: 'orbital-stream', label: 'stream' },
];

const THEME_OPTIONS: { id: PlanetaryShaderTheme; label: string }[] = [
  { id: 'celestial-plasma', label: 'plasma' },
  { id: 'thermal-forge', label: 'forge' },
  { id: 'spectral-glass', label: 'spectral' },
];

const CURVE_OPTIONS: { id: TransitionCurve; label: string }[] = [
  { id: 'smooth-organic', label: 'organic' },
  { id: 'staged-orbital', label: 'staged' },
  { id: 'elastic-bloom', label: 'elastic' },
];

export const MlpPlanetControls: React.FC<MlpPlanetControlsProps> = ({
  snapshot,
  config,
  probe,
  telemetry,
  onChangeConfig,
  onSelectPreset,
  onChangeProbe,
  onSwitchBlock,
  onFlyToAltitude,
  onEnterCinematic,
}) => {
  const [labOpen, setLabOpen] = useState(true);

  const activePct = Math.round(snapshot.metrics.activeNeuronFraction * 100);
  const approachPct = Math.round(telemetry.approach * 100);

  return (
    <>
      {/* Top-Left Approach Altitude & Computational Regime Strip */}
      <aside className="planet-hud-top-left" aria-label="MLP Planet Approach Telemetry">
        <div className="planet-hud-header">
          <div className="planet-hud-title-row">
            <span className="planet-orb-dot" />
            <span className="planet-hud-title">MLP PLANET · EXP</span>
            <button type="button" className="planet-cinematic-btn" onClick={onEnterCinematic}>
              CINEMA
            </button>
            <div className="planet-block-tabs">
              {Array.from({ length: snapshot.numLayers }, (_, idx) => (
                <button
                  key={idx}
                  type="button"
                  className={`mini-btn ${snapshot.blockIndex === idx ? 'mini-btn--accent' : ''}`}
                  onClick={() => onSwitchBlock(idx)}
                >
                  B{idx}
                </button>
              ))}
            </div>
          </div>
          <span className="planet-regime-badge">{telemetry.regimeLabel}</span>
        </div>

        <div className="planet-approach-meter">
          <div className="planet-approach-track">
            <div className="planet-approach-fill" style={{ width: `${approachPct}%` }} />
          </div>
          <div className="planet-altitude-stops">
            {ALTITUDE_STOPS.map((stop, idx) => (
              <button
                key={stop.id}
                type="button"
                className={`planet-stop-btn ${telemetry.regimeIndex === idx ? 'planet-stop-btn--active' : ''}`}
                onClick={() => onFlyToAltitude(stop.id)}
                title={stop.shortDesc}
              >
                {stop.label}
              </button>
            ))}
          </div>
        </div>

        <div className="planet-metrics-strip">
          <span>
            {snapshot.inputDim}→{snapshot.hiddenDim}→{snapshot.outputDim}
          </span>
          <span className="metric-sep">·</span>
          <span>GELU open {activePct}%</span>
          <span className="metric-sep">·</span>
          <span>outRMS {snapshot.metrics.outputRms.toFixed(3)}</span>
          <span className="metric-sep">·</span>
          <span>flips {snapshot.metrics.totalSignFlips}</span>
        </div>
      </aside>

      {/* Top-Right Collapsible Visual Representation Lab Panel */}
      <aside className={`planet-lab-panel ${labOpen ? 'planet-lab-panel--open' : ''}`} aria-label="Planetary Visual Representation Lab">
        <button
          type="button"
          className="planet-lab-toggle"
          onClick={() => setLabOpen((v) => !v)}
        >
          <span className="planet-lab-toggle-title">
            visual transition lab
          </span>
          <span className="planet-lab-toggle-meta">
            {config.spatialTopology.split('-')[0]} · {config.shaderTheme.split('-')[0]} {labOpen ? '▴' : '▾'}
          </span>
        </button>

        {labOpen && (
          <div className="planet-lab-body">
            {/* Curated Visual Representation Presets */}
            <div className="plab-section">
              <div className="plab-label">presets</div>
              <div className="plab-grid-2">
                {PLANETARY_VISUAL_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className={`mini-btn plab-preset-btn ${config.presetId === preset.id ? 'mini-btn--accent' : ''}`}
                    onClick={() => onSelectPreset(preset.id)}
                    title={preset.tagline}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Underlying Computational Basis & Probe Input */}
            <div className="plab-section">
              <div className="plab-label">computational basis</div>
              <div className="plab-chip-row">
                {BASIS_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`mini-btn ${config.signalBasis === opt.id ? 'mini-btn--amber' : ''}`}
                    onClick={() => onChangeConfig({ signalBasis: opt.id, presetId: 'custom' })}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-section">
              <div className="plab-label-row">
                <span className="plab-label">probe signal</span>
                <span className="plab-val">
                  {probe.mode === 'ensemble' ? '32-token RMS' : `token #${probe.tokenIndex}`}
                </span>
              </div>
              <div className="plab-chip-row">
                <button
                  type="button"
                  className={`mini-btn ${probe.mode === 'ensemble' ? 'mini-btn--accent' : ''}`}
                  onClick={() => onChangeProbe({ ...probe, mode: 'ensemble' })}
                >
                  ensemble
                </button>
                <button
                  type="button"
                  className={`mini-btn ${probe.mode === 'token' ? 'mini-btn--accent' : ''}`}
                  onClick={() => onChangeProbe({ ...probe, mode: 'token' })}
                >
                  single token
                </button>
                {probe.mode === 'token' && (
                  <input
                    type="range"
                    className="plab-slider plab-slider--inline"
                    min={0}
                    max={31}
                    step={1}
                    value={probe.tokenIndex}
                    onChange={(e) =>
                      onChangeProbe({ mode: 'token', tokenIndex: Number(e.target.value) })
                    }
                    aria-label="Select input token probe index"
                  />
                )}
              </div>
            </div>

            {/* Independent Visual Architecture */}
            <div className="plab-section">
              <div className="plab-label">spatial topology</div>
              <div className="plab-chip-row">
                {TOPOLOGY_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`mini-btn ${config.spatialTopology === opt.id ? 'mini-btn--accent' : ''}`}
                    onClick={() => onChangeConfig({ spatialTopology: opt.id, presetId: 'custom' })}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-section">
              <div className="plab-label">ordering · filaments</div>
              <div className="plab-chip-row">
                {ARRANGEMENT_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`mini-btn ${config.neuronArrangement === opt.id ? 'mini-btn--accent' : ''}`}
                    onClick={() => onChangeConfig({ neuronArrangement: opt.id, presetId: 'custom' })}
                  >
                    {opt.label}
                  </button>
                ))}
                <span className="plab-sep">|</span>
                {FILAMENT_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`mini-btn ${config.filamentStyle === opt.id ? 'mini-btn--accent' : ''}`}
                    onClick={() => onChangeConfig({ filamentStyle: opt.id, presetId: 'custom' })}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-section">
              <div className="plab-label">shader theme · transition curve</div>
              <div className="plab-chip-row">
                {THEME_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`mini-btn ${config.shaderTheme === opt.id ? 'mini-btn--amber' : ''}`}
                    onClick={() => onChangeConfig({ shaderTheme: opt.id, presetId: 'custom' })}
                  >
                    {opt.label}
                  </button>
                ))}
                <span className="plab-sep">|</span>
                {CURVE_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`mini-btn ${config.transitionCurve === opt.id ? 'mini-btn--accent' : ''}`}
                    onClick={() => onChangeConfig({ transitionCurve: opt.id, presetId: 'custom' })}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Continuous Visual Parameters */}
            <div className="plab-section plab-sliders">
              <label className="plab-slider-row">
                <span className="plab-label">relevance floor</span>
                <input
                  type="range"
                  className="plab-slider"
                  min={0.05}
                  max={0.82}
                  step={0.01}
                  value={config.relevanceThreshold}
                  onChange={(e) =>
                    onChangeConfig({ relevanceThreshold: Number(e.target.value), presetId: 'custom' })
                  }
                />
                <span className="plab-val">{config.relevanceThreshold.toFixed(2)}</span>
              </label>

              <label className="plab-slider-row">
                <span className="plab-label">shell expansion</span>
                <input
                  type="range"
                  className="plab-slider"
                  min={0.68}
                  max={1.75}
                  step={0.02}
                  value={config.shellExpansion}
                  onChange={(e) =>
                    onChangeConfig({ shellExpansion: Number(e.target.value), presetId: 'custom' })
                  }
                />
                <span className="plab-val">{config.shellExpansion.toFixed(2)}×</span>
              </label>

              <label className="plab-slider-row">
                <span className="plab-label">motion &amp; flow</span>
                <input
                  type="range"
                  className="plab-slider"
                  min={0}
                  max={2}
                  step={0.05}
                  value={config.motionScale}
                  onChange={(e) =>
                    onChangeConfig({ motionScale: Number(e.target.value), presetId: 'custom' })
                  }
                />
                <span className="plab-val">{config.motionScale.toFixed(1)}×</span>
              </label>

              <div className="plab-approach-override">
                <div className="plab-chip-row">
                  <span className="plab-label">driver</span>
                  <button
                    type="button"
                    className={`mini-btn ${config.approachMode === 'camera' ? 'mini-btn--accent' : ''}`}
                    onClick={() => onChangeConfig({ approachMode: 'camera' })}
                  >
                    camera zoom
                  </button>
                  <button
                    type="button"
                    className={`mini-btn ${config.approachMode === 'manual' ? 'mini-btn--amber' : ''}`}
                    onClick={() =>
                      onChangeConfig({
                        approachMode: 'manual',
                        manualApproach: telemetry.approach,
                      })
                    }
                  >
                    manual scrub
                  </button>
                </div>
                {config.approachMode === 'manual' && (
                  <label className="plab-slider-row">
                    <span className="plab-label">depth p</span>
                    <input
                      type="range"
                      className="plab-slider"
                      min={0}
                      max={1}
                      step={0.005}
                      value={config.manualApproach}
                      onChange={(e) => onChangeConfig({ manualApproach: Number(e.target.value) })}
                    />
                    <span className="plab-val">{config.manualApproach.toFixed(2)}</span>
                  </label>
                )}
              </div>
            </div>
          </div>
        )}
      </aside>
    </>
  );
};
