import React, { useMemo } from 'react';
import type { HealthCheckReport, LayerOutlierSummary } from '../data';

export interface OutliersHealthPaneProps {
  layerSummaries: readonly LayerOutlierSummary[];
  healthReport: HealthCheckReport;
  focusedLayer: number | null;
  selectedLayer: number;
  onClickLayer: (summary: LayerOutlierSummary) => void;
}

export const OutliersHealthPane: React.FC<OutliersHealthPaneProps> = ({
  layerSummaries,
  healthReport,
  focusedLayer,
  selectedLayer,
  onClickLayer,
}) => {
  const maxOutliers = useMemo(() => {
    let m = 1;
    for (const s of layerSummaries) {
      if (s.outlierCount > m) m = s.outlierCount;
    }
    return m;
  }, [layerSummaries]);

  return (
    <section className="drawer-pane drawer-pane--right">
      {/* Left sub-pane: :copen outliers */}
      <div className="subpane subpane--outliers">
        <div className="pane-header">
          <div className="pane-title-group">
            <span className="pane-cmd">:copen outliers</span>
            <span className="pane-sub-hint">click layer → fly camera</span>
          </div>
          <span className="pane-stat">{layerSummaries.length} bands</span>
        </div>

        <div className="outlier-list">
          {layerSummaries.map((item) => {
            const pct = Math.min(100, (item.outlierCount / maxOutliers) * 100);
            const isFocused = focusedLayer === item.layerIndex;
            const isSelected = selectedLayer === item.layerIndex;
            const isHot = item.layerIndex >= 25 || item.hasLayerNormSpike;

            return (
              <button
                key={item.layerIndex}
                type="button"
                className={`outlier-row ${isFocused ? 'outlier-row--focused' : ''} ${isSelected ? 'outlier-row--selected' : ''}`}
                onClick={() => onClickLayer(item)}
              >
                <span className="ol-label">{item.label}</span>
                <div className="ol-bar-track">
                  <div
                    className={`ol-bar-fill ${isHot ? 'ol-bar-fill--hot' : ''}`}
                    style={{ width: `${Math.max(item.outlierCount > 0 ? 4 : 0, pct)}%` }}
                  />
                </div>
                <span className={`ol-count ${item.outlierCount > 20 ? 'ol-count--hot' : ''}`}>
                  {String(item.outlierCount).padStart(3, ' ')}
                </span>
                <span className={`ol-max ${item.maxAbs >= 10 ? 'ol-max--spike' : ''}`}>
                  {item.maxAbs >= 10 ? item.maxAbs.toFixed(1) : item.maxAbs.toFixed(2)}
                </span>
                <span className="ol-tags">
                  {item.hasLayerNormSpike && <span className="ol-tag ol-tag--ln">LN!</span>}
                  {item.hasMlpCluster && <span className="ol-tag ol-tag--mlp">MLP</span>}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Right sub-pane: :checkhealth */}
      <div className="subpane subpane--health">
        <div className="pane-header">
          <div className="pane-title-group">
            <span className="pane-cmd">:checkhealth</span>
          </div>
          <span className={`health-pill ${healthReport.allOk ? 'health-pill--ok' : 'health-pill--err'}`}>
            {healthReport.allOk ? 'ALL OK' : 'CHECK'}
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
