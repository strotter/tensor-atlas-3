import React, { useMemo } from 'react';
import type { TileSummary } from '../data';
import { ATLAS_GLSL_SOURCE, type ShadeMode } from '../scene';
import type { BufferTab } from './commands';

export interface BufferOverlaysProps {
  activeTab: BufferTab;
  shadeMode: ShadeMode;
  contours: number;
  morphProgress: number;
  selectedTileIndex: number;
  focusedLayer: number | null;
  topOutliers: readonly TileSummary[];
  showHelp: boolean;
  onCloseOverlay: () => void;
  onCloseHelp: () => void;
  onSelectShade: (mode: ShadeMode) => void;
  onJumpToOutlierTile: (tile: TileSummary) => void;
}

export const BufferOverlays: React.FC<BufferOverlaysProps> = ({
  activeTab,
  shadeMode,
  contours,
  morphProgress,
  selectedTileIndex,
  focusedLayer,
  topOutliers,
  showHelp,
  onCloseOverlay,
  onCloseHelp,
  onSelectShade,
  onJumpToOutlierTile,
}) => {
  const glslLines = useMemo(() => ATLAS_GLSL_SOURCE.split('\n'), []);

  return (
    <>
      {activeTab === 'shader' && (
        <div className="buffer-overlay">
          <div className="overlay-header">
            <div className="overlay-title-group">
              <span className="pane-cmd">2:atlas.glsl</span>
              <span className="overlay-meta">
                uniforms: uShadeMode={shadeMode} · uContours={contours} · uMorph={morphProgress.toFixed(2)} · uSelectedId={selectedTileIndex} · uFocusedLayer={focusedLayer ?? 'none'}
              </span>
            </div>
            <div className="overlay-actions">
              {(['hypso', 'bf16-lattice', 'outlier-xray', 'sign-polarity'] as ShadeMode[]).map((m) => (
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
              <span className="pane-cmd">3:outliers.log</span>
              <span className="overlay-meta">
                top {topOutliers.length} anomalous tiles &amp; LayerNorm spikes sorted by severity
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
                  <th>tensor slice</th>
                  <th>group</th>
                  <th>max|w|</th>
                  <th>signedPeak</th>
                  <th>rmsRatio</th>
                  <th>kurtosis</th>
                  <th>outliers</th>
                  <th>action</th>
                </tr>
              </thead>
              <tbody>
                {topOutliers.map((t, i) => (
                  <tr key={t.globalIndex} className={t.globalIndex === selectedTileIndex ? 'log-row--active' : ''}>
                    <td className="log-idx">{String(i + 1).padStart(2, '0')}</td>
                    <td className="log-coord">
                      {t.shortName}[{t.rowStart}:{t.rowEnd}, {t.colStart}:{t.colEnd}]
                    </td>
                    <td>
                      <span className={`ol-tag ${t.group === 'layernorm' ? 'ol-tag--ln' : 'ol-tag--mlp'}`}>
                        {t.group}
                      </span>
                    </td>
                    <td className="log-hot">{t.maxAbs.toFixed(t.maxAbs >= 10 ? 2 : 4)}</td>
                    <td className={t.signedPeak >= 0 ? 'log-pos' : 'log-neg'}>
                      {t.signedPeak >= 0 ? '+' : ''}
                      {t.signedPeak.toFixed(t.maxAbs >= 10 ? 2 : 4)}
                    </td>
                    <td>{t.rmsRatio.toFixed(2)}x</td>
                    <td>{t.kurtosis.toFixed(1)}</td>
                    <td className="log-hot">{t.outlierCount}</td>
                    <td>
                      <button
                        type="button"
                        className="mini-btn mini-btn--accent"
                        onClick={() => onJumpToOutlierTile(t)}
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
              <span className="pane-cmd">:help weight-atlas</span>
              <button type="button" className="mini-btn" onClick={onCloseHelp}>
                [Esc]
              </button>
            </div>
            <div className="help-grid">
              <div>
                <div className="help-section">Vi Command Bar (press `:` anywhere)</div>
                <ul>
                  <li><code>:layout wall | spine | curtain | torus | scatter</code> — morph 3D topology</li>
                  <li><code>:shade hypso | bf16-lattice | outlier-xray | sign-polarity</code> — switch GLSL shader</li>
                  <li><code>:contours 10</code> — set topographic contour density (0–60)</li>
                  <li><code>:zoom layer 27</code> — fly to layer (expands orbiting sub-shells in spine mode)</li>
                  <li><code>:select L27.gate</code> — jump to tensor &amp; sync :hexdump</li>
                  <li><code>:buf 1 | 2 | 3</code> — switch model / atlas.glsl / outliers.log</li>
                  <li><code>:reset</code> — reset camera &amp; collapse expanded layer</li>
                </ul>
              </div>
              <div>
                <div className="help-section">Direct Shortcuts</div>
                <ul>
                  <li><code>1..5</code> — instant layout morph (wall, spine, curtain, torus, scatter)</li>
                  <li><code>h / b / x / p</code> — hypso / bf16-lattice / outlier-xray / sign-polarity</li>
                  <li><code>Click 3D tile</code> — inspect exact bf16 slice in :hexdump</li>
                  <li><code>Click layer row</code> — GSAP fly camera to layer &amp; outlier hotspot</li>
                  <li><code>r</code> — reset view</li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
