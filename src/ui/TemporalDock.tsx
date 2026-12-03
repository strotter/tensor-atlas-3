import React, { useMemo } from 'react';
import {
  ARITHMETIC_MODEL_CONFIG,
  syntheticLossAtStep,
  TRAINING_PHASE_PRESETS,
  type ExperimentId,
  type TemporalSummary,
} from '../data';
import type { PlaybackMode } from './commands';

export interface TemporalDockProps {
  experimentId: ExperimentId;
  summary: TemporalSummary;
  alpha: number;
  direction: 1 | -1;
  playbackMode: PlaybackMode;
  speed: number;
  stepA: number;
  stepB: number;
  onChangeAlpha: (nextAlpha: number) => void;
  onJumpEndpoint: (endpoint: 'A' | 'B') => void;
  onSwapEndpoints: () => void;
  onSetPlayback: (mode: PlaybackMode) => void;
  onCycleSpeed: () => void;
  onChangeSteps: (nextA: number, nextB: number) => void;
  onAdvanceSequenceWindow: () => void;
}

export const TemporalDock: React.FC<TemporalDockProps> = ({
  experimentId,
  summary,
  alpha,
  direction,
  playbackMode,
  speed,
  stepA,
  stepB,
  onChangeAlpha,
  onJumpEndpoint,
  onSwapEndpoints,
  onSetPlayback,
  onCycleSpeed,
  onChangeSteps,
  onAdvanceSequenceWindow,
}) => {
  const isTrajectory = experimentId === 'training-sequence';
  const atA = alpha <= 0.005;
  const atB = alpha >= 0.995;

  // Mini SVG sparkline for the 301-step synthetic loss curve (0..3000)
  const sparklinePath = useMemo(() => {
    const pts: string[] = [];
    const w = 132;
    const h = 22;
    const samples = 44;
    for (let i = 0; i <= samples; i++) {
      const s = (i / samples) * ARITHMETIC_MODEL_CONFIG.maxStep;
      const loss = syntheticLossAtStep(s);
      const x = (i / samples) * w;
      const y = h - 2 - (Math.min(3.4, loss) / 3.4) * (h - 4);
      pts.push(`${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`);
    }
    return pts.join(' ');
  }, []);

  const markerAX = (stepA / ARITHMETIC_MODEL_CONFIG.maxStep) * 132;
  const markerBX = (stepB / ARITHMETIC_MODEL_CONFIG.maxStep) * 132;
  const markerCurX = markerAX + (markerBX - markerAX) * alpha;

  const stateBadgeText = atA
    ? 'ENDPOINT A'
    : atB
      ? 'ENDPOINT B'
      : direction > 0
        ? 'A → B'
        : 'B → A';

  return (
    <div className="temporal-dock">
      {/* Optional trajectory step-pair bar when exploring the 301-checkpoint sequence */}
      {isTrajectory && (
        <div className="temporal-row temporal-row--trajectory">
          <div className="traj-presets">
            <span className="strip-label">301 ckpts:</span>
            {TRAINING_PHASE_PRESETS.map((preset) => {
              const active = stepA === preset.stepA && stepB === preset.stepB;
              return (
                <button
                  key={preset.id}
                  type="button"
                  className={`mini-btn ${active ? 'mini-btn--accent' : ''}`}
                  onClick={() => onChangeSteps(preset.stepA, preset.stepB)}
                  title={preset.summary}
                >
                  {preset.label}
                </button>
              );
            })}
            <button
              type="button"
              className="mini-btn"
              onClick={onAdvanceSequenceWindow}
              title="Advance [A, B] window forward along the 301-step trajectory"
            >
              next window →
            </button>
          </div>

          <div className="traj-selectors">
            <label className="step-input-wrap" title="Checkpoint A step (0..3000, stride 10)">
              <span className="step-tag step-tag--a">A</span>
              <input
                type="number"
                className="step-num-input"
                min={0}
                max={3000}
                step={10}
                value={stepA}
                onChange={(e) => {
                  const v = Math.max(0, Math.min(3000, Math.round(Number(e.target.value) / 10) * 10));
                  if (Number.isFinite(v)) onChangeSteps(v, stepB);
                }}
              />
            </label>
            <span className="step-arrow">→</span>
            <label className="step-input-wrap" title="Checkpoint B step (0..3000, stride 10)">
              <span className="step-tag step-tag--b">B</span>
              <input
                type="number"
                className="step-num-input"
                min={0}
                max={3000}
                step={10}
                value={stepB}
                onChange={(e) => {
                  const v = Math.max(0, Math.min(3000, Math.round(Number(e.target.value) / 10) * 10));
                  if (Number.isFinite(v)) onChangeSteps(stepA, v);
                }}
              />
            </label>

            <svg
              className="loss-sparkline"
              width="132"
              height="22"
              viewBox="0 0 132 22"
              aria-label="Synthetic training loss trajectory"
            >
              <path d={sparklinePath} fill="none" stroke="#3b5a78" strokeWidth="1.25" />
              <rect
                x={Math.min(markerAX, markerBX)}
                y={1}
                width={Math.max(1.5, Math.abs(markerBX - markerAX))}
                height={20}
                fill="rgba(56, 226, 255, 0.14)"
              />
              <line x1={markerAX} y1={1} x2={markerAX} y2={21} stroke="#38e2ff" strokeWidth="1.3" />
              <line x1={markerBX} y1={1} x2={markerBX} y2={21} stroke="#f5b342" strokeWidth="1.3" />
              <circle cx={markerCurX} cy={11} r={2.5} fill="#ff4cd2" />
            </svg>
          </div>
        </div>
      )}

      {/* Primary Temporal Scrubber & Bidirectional Playback Controls */}
      <div className="temporal-row temporal-row--transport">
        <button
          type="button"
          className={`endpoint-btn endpoint-btn--a ${atA ? 'endpoint-btn--active' : ''}`}
          onClick={() => onJumpEndpoint('A')}
          title="Snap to Checkpoint State A (key: a)"
        >
          <span className="ep-tag">A</span>
          <span className="ep-label">{summary.labelA}</span>
        </button>

        <div className="transport-btns">
          <button
            type="button"
            className={`mini-btn ${playbackMode === 'reverse' ? 'mini-btn--accent' : ''}`}
            onClick={() => onSetPlayback(playbackMode === 'reverse' ? 'paused' : 'reverse')}
            title="Play in reverse B → A (Shift+Space)"
          >
            {playbackMode === 'reverse' ? '⏸ rev' : '◀ rev'}
          </button>
          <button
            type="button"
            className={`mini-btn ${playbackMode === 'forward' ? 'mini-btn--accent' : ''}`}
            onClick={() => onSetPlayback(playbackMode === 'forward' ? 'paused' : 'forward')}
            title="Play forward A → B (Space)"
          >
            {playbackMode === 'forward' ? '⏸ fwd' : '▶ fwd'}
          </button>
          <button
            type="button"
            className={`mini-btn ${playbackMode === 'pingpong' ? 'mini-btn--amber' : ''}`}
            onClick={() => onSetPlayback(playbackMode === 'pingpong' ? 'paused' : 'pingpong')}
            title="Continuous bidirectional ping-pong oscillation A ↔ B"
          >
            ⇄ loop
          </button>
          <button
            type="button"
            className="mini-btn"
            onClick={onSwapEndpoints}
            title="Toggle immediately between A (α=0) and B (α=1)"
          >
            A↔B
          </button>
        </div>

        <div className="scrubber-wrap">
          <input
            type="range"
            className="temporal-slider"
            min={0}
            max={1}
            step={0.002}
            value={alpha}
            onChange={(e) => onChangeAlpha(Number(e.target.value))}
            aria-label="Temporal transition scrub from Checkpoint A to Checkpoint B"
          />
          <div className="scrubber-meta">
            <span className={`state-pill ${atA ? 'state-pill--a' : atB ? 'state-pill--b' : 'state-pill--mid'}`}>
              {stateBadgeText}
            </span>
            <span className="alpha-readout">α = {alpha.toFixed(2)}</span>
            {summary.isIdentical && <span className="identical-pill">Δ = 0 IDENTICAL</span>}
          </div>
        </div>

        <button
          type="button"
          className={`endpoint-btn endpoint-btn--b ${atB ? 'endpoint-btn--active' : ''}`}
          onClick={() => onJumpEndpoint('B')}
          title="Snap to Checkpoint State B (key: b)"
        >
          <span className="ep-tag">B</span>
          <span className="ep-label">{summary.labelB}</span>
        </button>

        <button
          type="button"
          className="mini-btn speed-btn"
          onClick={onCycleSpeed}
          title="Cycle playback speed"
        >
          {speed}×
        </button>
      </div>
    </div>
  );
};
