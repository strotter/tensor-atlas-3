import React, { useMemo } from 'react';
import type { TemporalElementView, TemporalSummary } from '../data';
import { ATLAS_GLSL_SOURCE, type DeformMode, type ShadeMode } from '../scene';
import { PLANETARY_GLSL_SOURCE } from '../experiments/mlpPlanet';
import type { BufferTab, RepresentationMode } from './commands';

export interface BufferOverlaysProps {
  activeTab: BufferTab;
  representation: RepresentationMode;
  shadeMode: ShadeMode;
  deformMode: DeformMode;
  alpha: number;
  direction: 1 | -1;
  contours: number;
  morphProgress: number;
  selectedTileIndex: number;
  focusedLayer: number | null;
  summary: TemporalSummary;
  topChanges: readonly TemporalElementView[];
  showHelp: boolean;
  onCloseOverlay: () => void;
  onCloseHelp: () => void;
  onSelectShade: (mode: ShadeMode) => void;
  onJumpToElement: (elem: TemporalElementView) => void;
}

function fmtS(v: number): string {
  const s = v >= 0 ? '+' : '-';
  return `${s}${Math.abs(v).toFixed(4)}`;
}

export const BufferOverlays: React.FC<BufferOverlaysProps> = ({
  activeTab,
  representation,
  shadeMode,
  deformMode,
  alpha,
  direction,
  contours,
  morphProgress,
  selectedTileIndex,
  focusedLayer,
  summary,
  topChanges,
  showHelp,
  onCloseOverlay,
  onCloseHelp,
  onSelectShade,
  onJumpToElement,
}) => {
  const glslLines = useMemo(
    () => (representation === 'mlp-planet' ? PLANETARY_GLSL_SOURCE : ATLAS_GLSL_SOURCE).split('\n'),
    [representation]
  );

  return (
    <>
      {activeTab === 'shader' && (
        <div className="buffer-overlay">
          <div className="overlay-header">
            <div className="overlay-title-group">
              <span className="pane-cmd">
                {representation === 'mlp-planet' ? '2:mlp-planet.glsl' : '2:atlas.glsl'}
              </span>
              <span className="overlay-meta">
                uShadeMode={shadeMode} · uDeformMode={deformMode} · uAlpha={alpha.toFixed(2)} ·
                uDir={direction > 0 ? '+1' : '-1'} · uContours={contours} · uMorph=
                {morphProgress.toFixed(2)} · uFocused={focusedLayer ?? 'all'}
              </span>
            </div>
            <div className="overlay-actions">
              {(
                [
                  'delta-flow',
                  'state-echo',
                  'sign-crossing',
                  'coherence-field',
                  'tensor-energy',
                ] as ShadeMode[]
              ).map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`mini-btn ${shadeMode === m ? 'mini-btn--accent' : ''}`}
                  onClick={() => onSelectShade(m)}
                >
                  {m}
                </button>
              ))}
              <button type="button" className="mini-btn" onClick={onCloseOverlay}>
                [1:3D]
              </button>
            </div>
          </div>
          <div className="code-viewer">
            {glslLines.map((line, i) => {
              const trimmed = line.trim();
              const isComment = trimmed.startsWith('//');
              const isPragma = trimmed.startsWith('#pragma');
              const isUniform = trimmed.startsWith('uniform ') || trimmed.startsWith('attribute ');
              return (
                <div key={i} className="code-line">
                  <span className="code-ln">{String(i + 1).padStart(3, ' ')}</span>
                  <span
                    className={`code-text ${isComment ? 'code-text--comment' : ''} ${isPragma ? 'code-text--pragma' : ''} ${isUniform ? 'code-text--uniform' : ''}`}
                  >
                    {line || ' '}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {activeTab === 'outliers' && (
        <div className="buffer-overlay">
          <div className="overlay-header">
            <div className="overlay-title-group">
              <span className="pane-cmd">3:deltas.log</span>
              <span className="overlay-meta">
                {summary.experimentName} ({summary.labelA} → {summary.labelB}) · top{' '}
                {topChanges.length} elements sorted by |B − A|
              </span>
            </div>
            <div className="overlay-actions">
              <button type="button" className="mini-btn" onClick={onCloseOverlay}>
                [1:3D]
              </button>
            </div>
          </div>

          <div className="log-table-wrap">
            <table className="log-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>parameter coordinate</th>
                  <th>State A</th>
                  <th>State B</th>
                  <th>Δ = B − A</th>
                  <th>|Δ|</th>
                  <th>polarity</th>
                  <th>coherence</th>
                  <th>action</th>
                </tr>
              </thead>
              <tbody>
                {topChanges.map((el, i) => (
                  <tr
                    key={el.globalIndex}
                    className={el.globalIndex === selectedTileIndex ? 'log-row--active' : ''}
                  >
                    <td className="log-idx">{String(i + 1).padStart(2, '0')}</td>
                    <td className="log-coord">
                      {el.tensorId}[{el.row}, {el.col}]
                    </td>
                    <td>{fmtS(el.valA)}</td>
                    <td>{fmtS(el.valB)}</td>
                    <td className={el.delta >= 0 ? 'log-pos' : 'log-neg'}>{fmtS(el.delta)}</td>
                    <td className="log-hot">{el.absDelta.toFixed(4)}</td>
                    <td>
                      {el.signFlip ? (
                        <span className="ol-tag ol-tag--flip">
                          FLIP @ α={el.crossingT.toFixed(2)}
                        </span>
                      ) : (
                        <span className="ol-tag">
                          {Math.abs(el.valB) >= Math.abs(el.valA) ? 'grow' : 'decay'}
                        </span>
                      )}
                    </td>
                    <td>{el.coherence.toFixed(2)}</td>
                    <td>
                      <button
                        type="button"
                        className="mini-btn mini-btn--accent"
                        onClick={() => onJumpToElement(el)}
                      >
                        fly →
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {showHelp && (
        <div className="help-modal" onClick={onCloseHelp}>
          <div className="help-card" onClick={(e) => e.stopPropagation()}>
            <div className="overlay-header">
              <span className="pane-cmd">:help tensor-atlas (temporal prototype)</span>
              <button type="button" className="mini-btn" onClick={onCloseHelp}>
                [Esc]
              </button>
            </div>
            <div className="help-grid">
              <div>
                <div className="help-section">Vi Command Bar (press `:` anywhere)</div>
                <ul>
                  <li>
                    <code>:exp uniform | localized | sign | sparse | distributed | coherent | identical | trajectory</code>
                  </li>
                  <li>
                    <code>:shade delta-flow | state-echo | sign-crossing | coherence-field | tensor-energy</code>
                  </li>
                  <li>
                    <code>:deform relief | bipolar-delta | state-height</code> — change 3D extrusion
                  </li>
                  <li>
                    <code>:alpha 0.5</code> / <code>:play forward | reverse | pingpong | stop</code>
                  </li>
                  <li>
                    <code>:step 400 1600</code> — choose any pair from 301 checkpoints (0..3000)
                  </li>
                  <li>
                    <code>:layout wall | spine | curtain | torus | scatter</code> — morph 3D topology
                  </li>
                  <li>
                    <code>:planet [B0|B1] [universe|orbit|mantle|core]</code> — experimental planetary MLP view
                  </li>
                  <li>
                    <code>:zoom layer 0 | 1 | embed | output</code> · <code>:select B1.mlp0.w</code>
                  </li>
                  <li>
                    <code>:glimmer on | off | toggle</code> — wake or dismiss Glimmer, the curious tensor companion
                  </li>
                </ul>
              </div>
              <div>
                <div className="help-section">Direct Keyboard Shortcuts</div>
                <ul>
                  <li>
                    <code>Space</code> / <code>Shift+Space</code> — play forward (A→B) / reverse (B→A)
                  </li>
                  <li>
                    <code>a</code> / <code>b</code> — snap directly to State A (α=0) or State B (α=1)
                  </li>
                  <li>
                    <code>[</code> / <code>]</code> — step α backward / forward by 0.05
                  </li>
                  <li>
                    <code>1..5</code> — instant layout morph (wall, spine, curtain, torus, scatter) · <code>6</code> — MLP Planet
                  </li>
                  <li>
                    <code>d / e / s / c / t</code> — delta-flow / state-echo / sign-crossing / coherence / tensor-energy
                  </li>
                  <li>
                    <code>v</code> — toggle 3D A→B delta displacement stems · <code>r</code> — reset view
                  </li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
