import React from 'react';
import {
  PLANETARY_CAPTURE_SHOTS,
  type PlanetaryCaptureShotId,
} from './visualConfig';
import type { CaptureWidth } from './PlanetaryCaptureBridge';
import type { PlaybackMode } from '../../ui';

export interface CinematicCapturePanelProps {
  resolution: CaptureWidth;
  shotDuration: number;
  bpm: number;
  animationRate: number;
  approach: number;
  alpha: number;
  playbackMode: PlaybackMode;
  selectedShot: PlanetaryCaptureShotId;
  showGlimmer: boolean;
  recording: boolean;
  controlsVisible: boolean;
  pathActive: boolean;
  errorMessage: string;
  onResolutionChange: (resolution: CaptureWidth) => void;
  onShotDurationChange: (seconds: number) => void;
  onBpmChange: (bpm: number) => void;
  onAnimationRateChange: (rate: number) => void;
  onApproachChange: (approach: number) => void;
  onAlphaChange: (alpha: number) => void;
  onSetPlayback: (mode: PlaybackMode) => void;
  onGoToShot: (shot: PlanetaryCaptureShotId) => void;
  onRunPath: (direction: 1 | -1) => void;
  onStopPath: () => void;
  onCaptureFrame: () => void;
  onToggleRecording: () => void;
  onToggleGlimmer: () => void;
  onToggleControls: () => void;
  onFullscreen: () => void;
  onExit: () => void;
}

export const CinematicCapturePanel: React.FC<CinematicCapturePanelProps> = ({
  resolution,
  shotDuration,
  bpm,
  animationRate,
  approach,
  alpha,
  playbackMode,
  selectedShot,
  showGlimmer,
  recording,
  controlsVisible,
  pathActive,
  errorMessage,
  onResolutionChange,
  onShotDurationChange,
  onBpmChange,
  onAnimationRateChange,
  onApproachChange,
  onAlphaChange,
  onSetPlayback,
  onGoToShot,
  onRunPath,
  onStopPath,
  onCaptureFrame,
  onToggleRecording,
  onToggleGlimmer,
  onToggleControls,
  onFullscreen,
  onExit,
}) => {
  if (!controlsVisible) return null;

  const beatsPerShot = ((shotDuration * bpm) / 60).toFixed(1).replace(/\.0$/, '');

  return (
    <aside className="cinematic-capture-panel" aria-label="Cinematic capture controls">
      <header className="cinematic-capture-header">
        <div>
          <div className="cinematic-capture-eyebrow">TENSOR ATLAS · CINEMATIC CAPTURE</div>
          <strong>MLP Planet · Celestial Atlas</strong>
        </div>
        <button type="button" className="cinematic-close-btn" onClick={onExit} aria-label="Exit cinematic mode">
          ×
        </button>
      </header>

      <section className="cinematic-capture-section">
        <div className="cinematic-section-label">REFERENCE SHOTS</div>
        <div className="cinematic-shot-grid">
          {PLANETARY_CAPTURE_SHOTS.map((shot) => (
            <button
              key={shot.id}
              type="button"
              className={`cinematic-shot-btn ${selectedShot === shot.id ? 'cinematic-shot-btn--active' : ''}`}
              onClick={() => onGoToShot(shot.id)}
              title={shot.shortDesc}
            >
              {shot.label}
            </button>
          ))}
        </div>
        <div className="cinematic-button-row">
          <button type="button" className="cinematic-action-btn" onClick={() => onRunPath(1)}>
            PLAY DESCENT
          </button>
          <button type="button" className="cinematic-action-btn" onClick={() => onRunPath(-1)}>
            PLAY RETURN
          </button>
          {pathActive && <button type="button" className="cinematic-action-btn" onClick={onStopPath}>STOP PATH</button>}
        </div>
      </section>

      <section className="cinematic-capture-section cinematic-control-grid">
        <label className="cinematic-range-label">
          <span>Camera approach <b>{Math.round(approach * 100)}%</b></span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={approach}
            onChange={(event) => onApproachChange(Number(event.target.value))}
          />
        </label>
        <label className="cinematic-range-label">
          <span>Checkpoint α <b>{alpha.toFixed(2)}</b></span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.005}
            value={alpha}
            onChange={(event) => onAlphaChange(Number(event.target.value))}
          />
        </label>
        <label className="cinematic-range-label">
          <span>Animation rate <b>{animationRate.toFixed(2)}×</b></span>
          <input
            type="range"
            min={0}
            max={2}
            step={0.05}
            value={animationRate}
            onChange={(event) => onAnimationRateChange(Number(event.target.value))}
          />
        </label>
        <div className="cinematic-button-row cinematic-playback-row">
          <button type="button" className="cinematic-action-btn" onClick={() => onSetPlayback('reverse')}>
            ALPHA ← A
          </button>
          <button type="button" className="cinematic-action-btn" onClick={() => onSetPlayback('paused')}>
            {playbackMode === 'paused' ? 'PAUSED' : 'PAUSE α'}
          </button>
          <button type="button" className="cinematic-action-btn" onClick={() => onSetPlayback('forward')}>
            ALPHA → B
          </button>
        </div>
      </section>

      <section className="cinematic-capture-section cinematic-timing-row">
        <label>
          Shot seconds
          <input
            type="number"
            min={1}
            max={30}
            step={0.5}
            value={shotDuration}
            onChange={(event) => onShotDurationChange(Math.max(1, Math.min(30, Number(event.target.value) || 1)))}
          />
        </label>
        <label>
          BPM
          <input
            type="number"
            min={40}
            max={240}
            step={1}
            value={bpm}
            onChange={(event) => onBpmChange(Math.max(40, Math.min(240, Number(event.target.value) || 120)))}
          />
        </label>
        <span className="cinematic-beat-readout">{beatsPerShot} beats / shot</span>
      </section>

      <section className="cinematic-capture-section">
        <div className="cinematic-button-row">
          <label className="cinematic-select-label">
            PNG / video size
            <select
              value={resolution}
              onChange={(event) => onResolutionChange(Number(event.target.value) as CaptureWidth)}
              disabled={recording}
            >
              <option value={1920}>1920 × 1080</option>
              <option value={3840}>3840 × 2160</option>
            </select>
          </label>
          <button type="button" className="cinematic-action-btn" onClick={onToggleGlimmer}>
            Glimmer {showGlimmer ? 'ON' : 'OFF'}
          </button>
        </div>
        <div className="cinematic-button-row">
          <button type="button" className="cinematic-save-btn" onClick={onCaptureFrame} disabled={recording}>
            SAVE PNG
          </button>
          <button
            type="button"
            className={`cinematic-record-btn ${recording ? 'cinematic-record-btn--active' : ''}`}
            onClick={onToggleRecording}
          >
            {recording ? 'STOP WEBM' : 'RECORD 60 FPS'}
          </button>
        </div>
        <div className="cinematic-capture-footnote">
          16:9 · scene-only export · {shotDuration}s at {bpm} BPM ({beatsPerShot} beats)
        </div>
        {errorMessage && <div className="cinematic-error">{errorMessage}</div>}
      </section>

      <footer className="cinematic-capture-footer">
        <button type="button" className="cinematic-action-btn" onClick={onFullscreen}>
          FULLSCREEN
        </button>
        <button type="button" className="cinematic-action-btn" onClick={onToggleControls}>
          HIDE PANEL · H
        </button>
        <span>PNG: still frame · WEBM: native canvas video, no audio</span>
      </footer>
    </aside>
  );
};
