import React, { useEffect, useMemo, useRef, useState } from 'react';
import { bf16ToHex, decodeBf16Bits, type TensorSliceData, type TileSummary } from '../data';

export interface HexDumpPaneProps {
  tile: TileSummary;
  slice: TensorSliceData;
}

const ROW_HEIGHT = 24;
const COLS_PER_PAGE = 8;

function formatSignedFloat(v: number): string {
  const abs = Math.abs(v);
  const sign = v >= 0 ? '+' : '-';
  if (abs >= 100) return `${sign}${abs.toFixed(1)}`;
  if (abs >= 10) return `${sign}${abs.toFixed(2)}`;
  if (abs >= 1) return `${sign}${abs.toFixed(3)}`;
  return `${sign}${abs.toFixed(4)}`;
}

export const HexDumpPane: React.FC<HexDumpPaneProps> = ({ tile, slice }) => {
  const scrollRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportH, setViewportH] = useState(148);
  const [colOffset, setColOffset] = useState(0);
  const [selectedCell, setSelectedCell] = useState<{ lr: number; lc: number }>({
    lr: slice.peakLocalRow,
    lc: slice.peakLocalCol,
  });

  const maxColOffset = Math.max(0, slice.cols - COLS_PER_PAGE);
  const visibleCols = Math.min(COLS_PER_PAGE, slice.cols - colOffset);

  // Jump automatically to the tile's peak outlier cell whenever a new tile is selected
  const jumpToPeak = () => {
    const peakColPage = Math.floor(slice.peakLocalCol / COLS_PER_PAGE) * COLS_PER_PAGE;
    setColOffset(Math.min(maxColOffset, peakColPage));
    setSelectedCell({ lr: slice.peakLocalRow, lc: slice.peakLocalCol });
    if (scrollRef.current) {
      const targetScroll = Math.max(0, slice.peakLocalRow * ROW_HEIGHT - viewportH * 0.35);
      scrollRef.current.scrollTop = targetScroll;
      setScrollTop(targetScroll);
    }
  };

  useEffect(() => {
    jumpToPeak();
  }, [tile.globalIndex, slice.rowStart, slice.colStart]);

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

  const activeCellIndex =
    Math.min(slice.rows - 1, selectedCell.lr) * slice.cols +
    Math.min(slice.cols - 1, selectedCell.lc);
  const activeWord = slice.bf16[activeCellIndex] ?? 0;
  const activeBits = useMemo(() => decodeBf16Bits(activeWord), [activeWord]);

  const handleScroll = (e: React.UIEvent<HTMLDivElement>) => {
    setScrollTop(e.currentTarget.scrollTop);
  };

  return (
    <section className="drawer-pane drawer-pane--hex">
      <div className="pane-header">
        <div className="pane-title-group">
          <span className="pane-cmd">:hexdump</span>
          <span className="pane-coord">
            {tile.shortName}[{slice.rowStart}:{slice.rowEnd}, {slice.colStart}:{slice.colEnd}]
          </span>
          <span className={`pane-stat ${slice.outlierCount > 0 ? 'pane-stat--hot' : ''}`}>
            max|w| {slice.maxAbs.toFixed(slice.maxAbs >= 10 ? 1 : 3)}
          </span>
          <span className="pane-stat">rms {tile.rmsRatio.toFixed(2)}x</span>
          {slice.outlierCount > 0 && (
            <span className="pane-badge pane-badge--hot">{slice.outlierCount} outliers</span>
          )}
        </div>

        <div className="pane-actions">
          <button
            type="button"
            className="mini-btn"
            disabled={colOffset <= 0}
            onClick={() => setColOffset((c) => Math.max(0, c - COLS_PER_PAGE))}
            title="Previous column window"
          >
            ◀ cols
          </button>
          <span className="col-range-label">
            c[{slice.colStart + colOffset}..{slice.colStart + colOffset + visibleCols - 1}]
          </span>
          <button
            type="button"
            className="mini-btn"
            disabled={colOffset >= maxColOffset}
            onClick={() => setColOffset((c) => Math.min(maxColOffset, c + COLS_PER_PAGE))}
            title="Next column window"
          >
            cols ▶
          </button>
          <button
            type="button"
            className="mini-btn mini-btn--accent"
            onClick={jumpToPeak}
            title="Jump to maximum |w| cell in this tile"
          >
            ⌖ peak
          </button>
        </div>
      </div>

      {/* Column offset header */}
      <div className="hex-col-header">
        <span className="hex-row-addr">row\col</span>
        <div
          className="hex-cells-grid"
          style={{ gridTemplateColumns: `repeat(${visibleCols}, minmax(0, 1fr))` }}
        >
          {Array.from({ length: visibleCols }, (_, ci) => (
            <span key={ci} className="hex-col-label">
              +{slice.colStart + colOffset + ci}
            </span>
          ))}
        </div>
      </div>

      {/* Virtualized matrix rows */}
      <div ref={scrollRef} className="hex-scroll-body" onScroll={handleScroll}>
        <div style={{ height: totalHeight, position: 'relative' }}>
          {visibleRowIndices.map((lr) => {
            const absRow = slice.rowStart + lr;
            return (
              <div
                key={lr}
                className="hex-row"
                style={{
                  position: 'absolute',
                  top: lr * ROW_HEIGHT,
                  left: 0,
                  right: 0,
                  height: ROW_HEIGHT,
                }}
              >
                <span className="hex-row-addr">{String(absRow).padStart(5, '0')}</span>
                <div
                  className="hex-cells-grid"
                  style={{ gridTemplateColumns: `repeat(${visibleCols}, minmax(0, 1fr))` }}
                >
                  {Array.from({ length: visibleCols }, (_, ci) => {
                    const lc = colOffset + ci;
                    const idx = lr * slice.cols + lc;
                    const word = slice.bf16[idx];
                    const fval = slice.floats[idx];
                    const isOut = slice.outlierMask[idx] === 1;
                    const isSelected = selectedCell.lr === lr && selectedCell.lc === lc;
                    const polarityClass =
                      fval < -0.0005 ? 'hex-cell--neg' : fval > 0.0005 ? 'hex-cell--pos' : '';

                    return (
                      <button
                        key={ci}
                        type="button"
                        className={`hex-cell ${polarityClass} ${isOut ? 'hex-cell--outlier' : ''} ${isSelected ? 'hex-cell--selected' : ''}`}
                        onClick={() => setSelectedCell({ lr, lc })}
                        title={`[${absRow}, ${slice.colStart + lc}] bf16=0x${bf16ToHex(word)} val=${fval}`}
                      >
                        <span className="hex-word">{bf16ToHex(word)}</span>
                        <span className="hex-float">{formatSignedFloat(fval)}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* BF16 Bit-Level Footer */}
      <div className="hex-footer">
        <span className="bit-coord">
          cell[{slice.rowStart + selectedCell.lr}, {slice.colStart + selectedCell.lc}]
        </span>
        <span className="bit-hex">0x{activeBits.hex}</span>
        <span className="bit-val">{formatSignedFloat(activeBits.value)}</span>
        <span className="bit-sep">|</span>
        <span className="bit-fields">
          <span className="bit-s">S:{activeBits.sign}</span>{' '}
          <span className="bit-e">E:{activeBits.exponentBits}</span>{' '}
          <span className="bit-m">M:{activeBits.mantissaBits}</span>
        </span>
        <span className="bit-thresh">
          thresh |w|≥{slice.outlierThreshold.toFixed(2)}
        </span>
      </div>
    </section>
  );
};
