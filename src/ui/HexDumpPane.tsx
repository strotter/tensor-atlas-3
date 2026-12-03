import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  decodeFp32Bits,
  type TemporalCheckpointPair,
  type TemporalSliceData,
  type TileSummary,
} from '../data';

export interface HexDumpPaneProps {
  pair: TemporalCheckpointPair;
  tile: TileSummary;
  alpha: number;
  onSelectElement: (globalIndex: number) => void;
}

type CellDisplayMode = 'delta' | 'current' | 'ab';

const ROW_HEIGHT = 24;
const COLS_PER_PAGE = 8;

function fmt(v: number, digits = 4): string {
  const s = v >= 0 ? '+' : '-';
  const a = Math.abs(v);
  if (a >= 10) return `${s}${a.toFixed(2)}`;
  if (a >= 1) return `${s}${a.toFixed(3)}`;
  return `${s}${a.toFixed(digits)}`;
}

export const HexDumpPane: React.FC<HexDumpPaneProps> = ({
  pair,
  tile,
  alpha,
  onSelectElement,
}) => {
  const scrollRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportH, setViewportH] = useState(140);
  const [colOffset, setColOffset] = useState(0);
  const [cellMode, setCellMode] = useState<CellDisplayMode>('delta');

  const slice: TemporalSliceData = useMemo(
    () => pair.getTemporalSlice(tile.tensorId, alpha),
    [pair, tile.tensorId, alpha]
  );

  const tensorStats = pair.getTensorStats(tile.tensorId);
  const firstGlobalIndex = tensorStats?.firstElementIndex ?? 0;

  const selectedRow = Math.max(0, Math.min(slice.rows - 1, tile.rowStart));
  const selectedCol = Math.max(0, Math.min(slice.cols - 1, tile.colStart));

  const maxColOffset = Math.max(0, slice.cols - COLS_PER_PAGE);
  const visibleCols = Math.min(COLS_PER_PAGE, slice.cols - colOffset);

  const centerOnCell = (r: number, c: number) => {
    const colPage = Math.floor(c / COLS_PER_PAGE) * COLS_PER_PAGE;
    setColOffset(Math.min(maxColOffset, colPage));
    if (scrollRef.current) {
      const targetScroll = Math.max(0, r * ROW_HEIGHT - viewportH * 0.35);
      scrollRef.current.scrollTop = targetScroll;
      setScrollTop(targetScroll);
    }
  };

  useEffect(() => {
    centerOnCell(selectedRow, selectedCol);
  }, [tile.globalIndex, tile.tensorId]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setViewportH(entry.contentRect.height);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const totalHeight = slice.rows * ROW_HEIGHT;
  const overscan = 4;
  const startRow = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - overscan);
  const endRow = Math.min(
    slice.rows,
    Math.ceil((scrollTop + viewportH) / ROW_HEIGHT) + overscan
  );

  const visibleRowIndices = useMemo(() => {
    const arr: number[] = [];
    for (let r = startRow; r < endRow; r++) arr.push(r);
    return arr;
  }, [startRow, endRow]);

  const activeLocalIdx = selectedRow * slice.cols + selectedCol;
  const activeA = slice.valA[activeLocalIdx] ?? 0;
  const activeB = slice.valB[activeLocalIdx] ?? 0;
  const activeCur = slice.current[activeLocalIdx] ?? 0;
  const activeDelta = slice.delta[activeLocalIdx] ?? 0;
  const activeFlip = slice.signFlip[activeLocalIdx] === 1;
  const activeCross = slice.crossingT[activeLocalIdx] ?? -1;
  const activeCoh = slice.coherence[activeLocalIdx] ?? 0;
  const activeFp32 = useMemo(() => decodeFp32Bits(activeCur), [activeCur]);

  const jumpToPeakDelta = () => {
    const peakGlobal = firstGlobalIndex + slice.peakDeltaRow * slice.cols + slice.peakDeltaCol;
    onSelectElement(peakGlobal);
    centerOnCell(slice.peakDeltaRow, slice.peakDeltaCol);
  };

  return (
    <section className="drawer-pane drawer-pane--hex">
      <div className="pane-header">
        <div className="pane-title-group">
          <span className="pane-cmd">:inspect</span>
          <span className="pane-coord">
            {tile.tensorId} [{slice.rows}×{slice.cols}]
          </span>
          <span className="pane-stat">max|Δ| {slice.maxAbsDelta.toFixed(4)}</span>
          <span className="pane-stat">rms|Δ| {slice.rmsDelta.toFixed(4)}</span>
          {slice.signFlipCount > 0 && (
            <span className="pane-badge pane-badge--flip">{slice.signFlipCount} flips</span>
          )}
        </div>

        <div className="pane-actions">
          <button
            type="button"
            className={`mini-btn ${cellMode === 'delta' ? 'mini-btn--accent' : ''}`}
            onClick={() => setCellMode('delta')}
            title="Show signed change Δ = B − A"
          >
            Δ
          </button>
          <button
            type="button"
            className={`mini-btn ${cellMode === 'current' ? 'mini-btn--accent' : ''}`}
            onClick={() => setCellMode('current')}
            title="Show interpolated value w(α)"
          >
            w(α)
          </button>
          <button
            type="button"
            className={`mini-btn ${cellMode === 'ab' ? 'mini-btn--accent' : ''}`}
            onClick={() => setCellMode('ab')}
            title="Show compact A→B endpoints"
          >
            A→B
          </button>
          <span className="ctrl-divider" />
          <button
            type="button"
            className="mini-btn"
            disabled={colOffset <= 0}
            onClick={() => setColOffset((c) => Math.max(0, c - COLS_PER_PAGE))}
          >
            ◀
          </button>
          <span className="col-range-label">
            c[{colOffset}..{colOffset + visibleCols - 1}]
          </span>
          <button
            type="button"
            className="mini-btn"
            disabled={colOffset >= maxColOffset}
            onClick={() => setColOffset((c) => Math.min(maxColOffset, c + COLS_PER_PAGE))}
          >
            ▶
          </button>
          <button
            type="button"
            className="mini-btn mini-btn--accent"
            onClick={jumpToPeakDelta}
            title="Jump to maximum |Δ| element in this tensor"
          >
            ⌖ peak Δ
          </button>
        </div>
      </div>

      {/* Column header */}
      <div className="hex-col-header">
        <span className="hex-row-addr">r\c</span>
        <div
          className="hex-cells-grid"
          style={{ gridTemplateColumns: `repeat(${visibleCols}, minmax(0, 1fr))` }}
        >
          {Array.from({ length: visibleCols }, (_, ci) => (
            <span key={ci} className="hex-col-label">
              {colOffset + ci}
            </span>
          ))}
        </div>
      </div>

      {/* Virtualized tensor rows */}
      <div
        ref={scrollRef}
        className="hex-scroll-body"
        onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
      >
        <div style={{ height: totalHeight, position: 'relative' }}>
          {visibleRowIndices.map((r) => (
            <div
              key={r}
              className="hex-row"
              style={{
                position: 'absolute',
                top: r * ROW_HEIGHT,
                left: 0,
                right: 0,
                height: ROW_HEIGHT,
              }}
            >
              <span className="hex-row-addr">{String(r).padStart(3, '0')}</span>
              <div
                className="hex-cells-grid"
                style={{ gridTemplateColumns: `repeat(${visibleCols}, minmax(0, 1fr))` }}
              >
                {Array.from({ length: visibleCols }, (_, ci) => {
                  const c = colOffset + ci;
                  const idx = r * slice.cols + c;
                  const a = slice.valA[idx];
                  const b = slice.valB[idx];
                  const cur = slice.current[idx];
                  const d = slice.delta[idx];
                  const ad = slice.absDelta[idx];
                  const isFlip = slice.signFlip[idx] === 1;
                  const isSelected = selectedRow === r && selectedCol === c;

                  const relIntensity =
                    slice.maxAbsDelta > 1e-6 ? Math.min(1, ad / slice.maxAbsDelta) : 0;
                  const polarityClass =
                    ad <= 1e-6 ? '' : d > 0 ? 'hex-cell--pos' : 'hex-cell--neg';

                  return (
                    <button
                      key={ci}
                      type="button"
                      className={`hex-cell ${polarityClass} ${isFlip ? 'hex-cell--flip' : ''} ${isSelected ? 'hex-cell--selected' : ''}`}
                      style={
                        relIntensity > 0.08 && !isFlip
                          ? {
                              background:
                                d > 0
                                  ? `rgba(245, 165, 45, ${(0.07 + relIntensity * 0.2).toFixed(2)})`
                                  : `rgba(38, 210, 255, ${(0.07 + relIntensity * 0.2).toFixed(2)})`,
                            }
                          : undefined
                      }
                      onClick={() => onSelectElement(firstGlobalIndex + idx)}
                      title={`[${r},${c}] A=${fmt(a)} B=${fmt(b)} w(α)=${fmt(cur)} Δ=${fmt(d)} coh=${slice.coherence[idx].toFixed(2)}`}
                    >
                      {cellMode === 'delta' && (
                        <>
                          <span className="hex-tag">{isFlip ? '⇄' : ad <= 1e-6 ? '·' : d > 0 ? '▲' : '▼'}</span>
                          <span className="hex-float">{fmt(d, 4)}</span>
                        </>
                      )}
                      {cellMode === 'current' && (
                        <>
                          <span className="hex-tag">{isFlip ? '⇄' : 'w'}</span>
                          <span className="hex-float">{fmt(cur, 4)}</span>
                        </>
                      )}
                      {cellMode === 'ab' && (
                        <span className="hex-ab">
                          {fmt(a, 2)}→{fmt(b, 2)}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Exact Lossless FP32 + Temporal Element Detail Footer */}
      <div className="hex-footer">
        <span className="bit-coord">
          [{selectedRow},{selectedCol}]
        </span>
        <span className="bit-val">A:{fmt(activeA)}</span>
        <span className="bit-val bit-val--cur">w(α):{fmt(activeCur)}</span>
        <span className="bit-val">B:{fmt(activeB)}</span>
        <span className={activeDelta >= 0 ? 'bit-pos' : 'bit-neg'}>
          Δ:{fmt(activeDelta)}
        </span>
        {activeFlip && (
          <span className="bit-flip">FLIP@α={activeCross.toFixed(2)}</span>
        )}
        <span className="bit-coh">coh:{activeCoh.toFixed(2)}</span>
        <span className="bit-sep">|</span>
        <span className="bit-hex" title={`IEEE-754 fp32 S:${activeFp32.sign} E:${activeFp32.exponentBits} M:${activeFp32.mantissaBits}`}>
          fp32 0x{activeFp32.hex}
        </span>
      </div>
    </section>
  );
};
