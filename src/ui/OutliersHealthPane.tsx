import React, { useMemo, useState } from 'react';
import type { HealthCheckReport, TemporalTensorStats } from '../data';

export interface OutliersHealthPaneProps {
  tensorStats: readonly TemporalTensorStats[];
  healthReport: HealthCheckReport;
  selectedTensorId: string;
  onSelectTensor: (stats: TemporalTensorStats) => void;
}

export const OutliersHealthPane: React.FC<OutliersHealthPaneProps> = ({
  tensorStats,
  healthReport,
  selectedTensorId,
  onSelectTensor,
}) => {
  const [sortBy, setSortBy] = useState<'energy' | 'arch'>('energy');

  const rows = useMemo(() => {
    if (sortBy === 'arch') return tensorStats;
    return [...tensorStats].sort((a, b) => b.rmsDelta - a.rmsDelta);
  }, [tensorStats, sortBy]);

  return (
    <section className="drawer-pane drawer-pane--right">
      {/* Left sub-pane: Per-Tensor Temporal Update Leaderboard */}
      <div className="subpane subpane--outliers">
        <div className="pane-header">
          <div className="pane-title-group">
            <span className="pane-cmd">:tensors Δ</span>
            <span className="pane-sub-hint">click → fly &amp; inspect</span>
          </div>
          <div className="pane-actions">
            <button
              type="button"
              className={`mini-btn ${sortBy === 'energy' ? 'mini-btn--accent' : ''}`}
              onClick={() => setSortBy('energy')}
            >
              by |Δ|
            </button>
            <button
              type="button"
              className={`mini-btn ${sortBy === 'arch' ? 'mini-btn--accent' : ''}`}
              onClick={() => setSortBy('arch')}
            >
              arch
            </button>
          </div>
        </div>

        <div className="outlier-list">
          {rows.map((st) => {
            const pct = Math.min(100, st.normalizedEnergy * 100);
            const isSelected = st.tensorId === selectedTensorId;
            const netPos = st.meanDelta >= 0;

            return (
              <button
                key={st.tensorId}
                type="button"
                className={`outlier-row tensor-row ${isSelected ? 'outlier-row--focused' : ''}`}
                onClick={() => onSelectTensor(st)}
                title={`${st.tensorId} [${st.shape[0]}×${st.shape[1]}] · rms|Δ|=${st.rmsDelta.toFixed(4)} · max|Δ|=${st.maxAbsDelta.toFixed(4)} · flips=${st.signFlipCount} · coh=${st.meanCoherence.toFixed(2)}`}
              >
                <span className="ol-label">{st.shortName}</span>
                <div className="ol-bar-track">
                  <div
                    className={`ol-bar-fill ${st.maxAbsDelta < 1e-6 ? 'ol-bar-fill--zero' : netPos ? 'ol-bar-fill--pos' : 'ol-bar-fill--neg'}`}
                    style={{ width: `${st.maxAbsDelta > 1e-6 ? Math.max(4, pct) : 0}%` }}
                  />
                </div>
                <span className="ol-rms" title="RMS |Δ|">
                  {st.rmsDelta.toFixed(3)}
                </span>
                <span className="ol-coh" title="Mean spatial coherence">
                  c{st.meanCoherence.toFixed(2)}
                </span>
                <span className="ol-tags">
                  {st.signFlipCount > 0 && (
                    <span className="ol-tag ol-tag--flip">⇄{st.signFlipCount}</span>
                  )}
                  {st.tiedTo && <span className="ol-tag ol-tag--tied">tied</span>}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Right sub-pane: :checkhealth Temporal Diagnostics */}
      <div className="subpane subpane--health">
        <div className="pane-header">
          <div className="pane-title-group">
            <span className="pane-cmd">:checkhealth</span>
          </div>
          <span
            className={`health-pill ${healthReport.allOk ? 'health-pill--ok' : 'health-pill--err'}`}
          >
            {healthReport.allOk ? 'VERIFIED' : 'CHECK'}
          </span>
        </div>

        <div className="health-body">
          {healthReport.items.map((item) => (
            <div key={item.label} className="health-item">
              <div className="health-item-top">
                <span
                  className={`health-status ${item.status === 'OK' ? 'health-status--ok' : 'health-status--err'}`}
                >
                  [{item.status}]
                </span>
                <span className="health-key">{item.label}</span>
              </div>
              <div className="health-detail">{item.detail}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};
