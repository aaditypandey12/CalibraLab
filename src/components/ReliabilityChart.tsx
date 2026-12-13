import React, { useMemo, useState } from 'react';
import {
  CalibrationMethod,
  ExperimentResults,
  ModelId,
  ReliabilityBin,
} from '../ml/types';

interface ReliabilityChartProps {
  results: ExperimentResults;
  activeModel: ModelId;
  activeCalibration: CalibrationMethod;
}

type ViewMode = 'calibration_methods' | 'model_comparison';

interface SeriesSpec {
  id: string;
  label: string;
  color: string;
  strokeDasharray?: string;
  bins: ReliabilityBin[];
  ece: number;
  brier: number;
}

export const ReliabilityChart: React.FC<ReliabilityChartProps> = ({
  results,
  activeModel,
  activeCalibration,
}) => {
  const [viewMode, setViewMode] = useState<ViewMode>('calibration_methods');
  const [showGapBars, setShowGapBars] = useState<boolean>(true);
  const [hoveredBinIndex, setHoveredBinIndex] = useState<number | null>(null);

  const modelResult = results.models[activeModel];

  const seriesList: SeriesSpec[] = useMemo(() => {
    if (viewMode === 'calibration_methods') {
      return [
        {
          id: 'uncalibrated',
          label: 'Uncalibrated',
          color: '#D97706', // Amber
          strokeDasharray: '5 4',
          bins: modelResult.metrics.uncalibrated.bins,
          ece: modelResult.metrics.uncalibrated.ece,
          brier: modelResult.metrics.uncalibrated.brier,
        },
        {
          id: 'platt',
          label: 'Platt Scaling',
          color: '#2563EB', // Cobalt
          bins: modelResult.metrics.platt.bins,
          ece: modelResult.metrics.platt.ece,
          brier: modelResult.metrics.platt.brier,
        },
        {
          id: 'isotonic',
          label: 'Isotonic (PAVA)',
          color: '#059669', // Emerald
          bins: modelResult.metrics.isotonic.bins,
          ece: modelResult.metrics.isotonic.ece,
          brier: modelResult.metrics.isotonic.brier,
        },
      ];
    }

    const calLabel =
      activeCalibration === 'uncalibrated'
        ? 'Uncalibrated'
        : activeCalibration === 'platt'
          ? 'Platt'
          : 'Isotonic';

    return [
      {
        id: 'logistic',
        label: `Logistic Reg (${calLabel})`,
        color: '#2563EB',
        bins: results.models.logistic.metrics[activeCalibration].bins,
        ece: results.models.logistic.metrics[activeCalibration].ece,
        brier: results.models.logistic.metrics[activeCalibration].brier,
      },
      {
        id: 'random_forest',
        label: `Random Forest (${calLabel})`,
        color: '#059669',
        bins: results.models.random_forest.metrics[activeCalibration].bins,
        ece: results.models.random_forest.metrics[activeCalibration].ece,
        brier: results.models.random_forest.metrics[activeCalibration].brier,
      },
      {
        id: 'naive_bayes',
        label: `Naive Bayes (${calLabel})`,
        color: '#E11D48',
        bins: results.models.naive_bayes.metrics[activeCalibration].bins,
        ece: results.models.naive_bayes.metrics[activeCalibration].ece,
        brier: results.models.naive_bayes.metrics[activeCalibration].brier,
      },
    ];
  }, [viewMode, modelResult, results.models, activeCalibration]);

  // Primary series for gap bars and sample histogram
  const focusSeries = useMemo(() => {
    if (viewMode === 'calibration_methods') {
      return (
        seriesList.find((s) => s.id === activeCalibration) ?? seriesList[0]
      );
    }
    return seriesList.find((s) => s.id === activeModel) ?? seriesList[0];
  }, [viewMode, seriesList, activeCalibration, activeModel]);

  const uncalSeries = seriesList[0];

  // SVG Geometry
  const width = 680;
  const mainHeight = 360;
  const histHeight = 96;
  const padLeft = 56;
  const padRight = 24;
  const padTop = 20;
  const padBottom = 34;
  const plotW = width - padLeft - padRight;
  const plotH = mainHeight - padTop - padBottom;

  const toX = (p: number) => padLeft + p * plotW;
  const toY = (f: number) => padTop + (1 - f) * plotH;

  const maxBinCount = useMemo(() => {
    let maxC = 1;
    for (const s of seriesList) {
      for (const b of s.bins) {
        if (b.count > maxC) maxC = b.count;
      }
    }
    return maxC;
  }, [seriesList]);

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const hoveredBins = useMemo(() => {
    if (hoveredBinIndex === null) return null;
    return seriesList.map((s) => ({
      series: s,
      bin: s.bins[hoveredBinIndex],
    }));
  }, [hoveredBinIndex, seriesList]);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      {/* Header Row */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Reliability Diagram &amp; Calibration Gap
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {viewMode === 'calibration_methods'
              ? `${modelResult.modelName} · Comparing uncalibrated scores against Platt Scaling and Isotonic Regression`
              : `Cross-model comparison under ${
                  activeCalibration === 'uncalibrated'
                    ? 'Uncalibrated'
                    : activeCalibration === 'platt'
                      ? 'Platt Scaling'
                      : 'Isotonic Regression'
                }`}
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
            <button
              type="button"
              onClick={() => setViewMode('calibration_methods')}
              className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap shrink-0 transition-colors ${
                viewMode === 'calibration_methods'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Calibration Methods
            </button>
            <button
              type="button"
              onClick={() => setViewMode('model_comparison')}
              className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap shrink-0 transition-colors ${
                viewMode === 'model_comparison'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Compare All Models
            </button>
          </div>

          <button
            type="button"
            onClick={() => setShowGapBars((v) => !v)}
            className={`px-2.5 py-1.5 text-xs font-medium rounded-md border whitespace-nowrap shrink-0 transition-colors ${
              showGapBars
                ? 'bg-rose-50 text-rose-700 border-rose-200'
                : 'bg-white text-slate-600 border-slate-200 hover:text-slate-900'
            }`}
          >
            {showGapBars ? 'Hide Gap Vectors' : 'Show Gap Vectors'}
          </button>
        </div>
      </div>

      {/* Legend Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 py-3 text-xs">
        <div className="flex flex-wrap items-center gap-5">
          <div className="flex items-center gap-1.5 text-slate-500">
            <svg width="18" height="8" aria-hidden="true">
              <line
                x1="0"
                y1="4"
                x2="18"
                y2="4"
                stroke="#94A3B8"
                strokeWidth="1.5"
                strokeDasharray="3 3"
              />
            </svg>
            <span>Perfect Calibration (y = x)</span>
          </div>

          {seriesList.map((s) => (
            <div key={s.id} className="flex items-center gap-1.5 text-slate-700">
              <svg width="18" height="8" aria-hidden="true">
                <line
                  x1="0"
                  y1="4"
                  x2="18"
                  y2="4"
                  stroke={s.color}
                  strokeWidth="2.2"
                  strokeDasharray={s.strokeDasharray}
                />
              </svg>
              <span className="font-medium">{s.label}</span>
              <span className="font-mono tabular-nums text-slate-500">
                ECE {(s.ece * 100).toFixed(2)}%
              </span>
            </div>
          ))}
        </div>

        <span className="text-slate-400 font-mono text-[11px]">
          Test n = {results.split.test.length}
        </span>
      </div>

      {/* Main SVG Canvas */}
      <div className="relative">
        <svg
          viewBox={`0 0 ${width} ${mainHeight + histHeight}`}
          className="w-full h-auto select-none cursor-crosshair"
          role="img"
          aria-label="Reliability diagram and bin sample counts"
          onMouseLeave={() => setHoveredBinIndex(null)}
        >
          {/* Background plot grid */}
          {ticks.map((t) => (
            <g key={`grid-${t}`}>
              <line
                x1={toX(t)}
                y1={padTop}
                x2={toX(t)}
                y2={padTop + plotH}
                stroke="#F1F5F9"
                strokeWidth="1"
              />
              <line
                x1={padLeft}
                y1={toY(t)}
                x2={padLeft + plotW}
                y2={toY(t)}
                stroke="#F1F5F9"
                strokeWidth="1"
              />
              <text
                x={padLeft - 8}
                y={toY(t) + 3.5}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[10px] tabular-nums"
              >
                {t.toFixed(1)}
              </text>
            </g>
          ))}

          {/* Overconfident / Underconfident shaded quadrant annotations */}
          <text
            x={padLeft + 10}
            y={padTop + 18}
            className="fill-slate-400 text-[10px] font-medium"
          >
            Underconfident (Observed &gt; Predicted)
          </text>
          <text
            x={padLeft + plotW - 10}
            y={padTop + plotH - 10}
            textAnchor="end"
            className="fill-slate-400 text-[10px] font-medium"
          >
            Overconfident (Observed &lt; Predicted)
          </text>

          {/* Outer frame */}
          <rect
            x={padLeft}
            y={padTop}
            width={plotW}
            height={plotH}
            fill="none"
            stroke="#CBD5E1"
            strokeWidth="1"
          />

          {/* Perfect Calibration Diagonal */}
          <line
            x1={toX(0)}
            y1={toY(0)}
            x2={toX(1)}
            y2={toY(1)}
            stroke="#94A3B8"
            strokeWidth="1.5"
            strokeDasharray="4 4"
          />

          {/* Hovered bin vertical highlight */}
          {hoveredBinIndex !== null && focusSeries.bins[hoveredBinIndex] && (
            <rect
              x={toX(focusSeries.bins[hoveredBinIndex].lower)}
              y={padTop}
              width={Math.max(
                4,
                toX(focusSeries.bins[hoveredBinIndex].upper) -
                  toX(focusSeries.bins[hoveredBinIndex].lower)
              )}
              height={plotH}
              fill="#EFF6FF"
              opacity={0.7}
            />
          )}

          {/* Calibration Gap Vectors (vertical error bars from diagonal to empirical freq) */}
          {showGapBars &&
            (viewMode === 'calibration_methods' ? focusSeries : uncalSeries).bins.map(
              (bin) => {
                if (bin.count === 0) return null;
                const x = toX(bin.avgPred);
                const yDiag = toY(bin.avgPred);
                const yEmp = toY(bin.empFreq);
                return (
                  <g key={`gap-${bin.index}`}>
                    <line
                      x1={x}
                      y1={yDiag}
                      x2={x}
                      y2={yEmp}
                      stroke="#F43F5E"
                      strokeWidth="2.5"
                      strokeOpacity="0.45"
                    />
                    <circle
                      cx={x}
                      cy={yDiag}
                      r={2.5}
                      fill="#94A3B8"
                    />
                  </g>
                );
              }
            )}

          {/* Series Polylines & Markers */}
          {seriesList.map((s) => {
            const validBins = s.bins.filter((b) => b.count > 0);
            const pathD = validBins
              .map(
                (b, idx) =>
                  `${idx === 0 ? 'M' : 'L'} ${toX(b.avgPred).toFixed(2)} ${toY(b.empFreq).toFixed(2)}`
              )
              .join(' ');

            return (
              <g key={`series-${s.id}`}>
                {validBins.length > 1 && (
                  <path
                    d={pathD}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={s.id === focusSeries.id ? 2.5 : 1.9}
                    strokeDasharray={s.strokeDasharray}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />
                )}
                {validBins.map((b) => {
                  const isHovered = hoveredBinIndex === b.index;
                  return (
                    <circle
                      key={`pt-${s.id}-${b.index}`}
                      cx={toX(b.avgPred)}
                      cy={toY(b.empFreq)}
                      r={isHovered ? 5.5 : 3.8}
                      fill="#FFFFFF"
                      stroke={s.color}
                      strokeWidth={isHovered ? 2.5 : 2}
                    />
                  );
                })}
              </g>
            );
          })}

          {/* Axis Labels */}
          <text
            x={16}
            y={padTop + plotH / 2}
            textAnchor="middle"
            transform={`rotate(-90, 16, ${padTop + plotH / 2})`}
            className="fill-slate-600 text-[11px] font-medium"
          >
            Observed Positive Fraction
          </text>

          {/* Lower Sub-Chart: Bin Sample Distribution */}
          {(() => {
            const histTop = mainHeight + 4;
            const histPlotH = histHeight - 30;
            return (
              <g>
                <line
                  x1={padLeft}
                  y1={histTop}
                  x2={padLeft + plotW}
                  y2={histTop}
                  stroke="#E2E8F0"
                  strokeWidth="1"
                />
                <line
                  x1={padLeft}
                  y1={histTop + histPlotH}
                  x2={padLeft + plotW}
                  y2={histTop + histPlotH}
                  stroke="#CBD5E1"
                  strokeWidth="1"
                />
                <text
                  x={16}
                  y={histTop + histPlotH / 2}
                  textAnchor="middle"
                  transform={`rotate(-90, 16, ${histTop + histPlotH / 2})`}
                  className="fill-slate-500 text-[10px] font-medium"
                >
                  Bin Count
                </text>

                {focusSeries.bins.map((b) => {
                  const x1 = toX(b.lower) + 1.5;
                  const x2 = toX(b.upper) - 1.5;
                  const barW = Math.max(4, x2 - x1);
                  const barH = (b.count / maxBinCount) * (histPlotH - 6);
                  const posH =
                    b.count > 0 ? (b.posCount / b.count) * barH : 0;
                  const isHovered = hoveredBinIndex === b.index;

                  return (
                    <g key={`hist-${b.index}`}>
                      <rect
                        x={x1}
                        y={histTop + histPlotH - barH}
                        width={barW}
                        height={barH}
                        fill={isHovered ? '#CBD5E1' : '#E2E8F0'}
                        rx={1.5}
                      />
                      {posH > 0 && (
                        <rect
                          x={x1}
                          y={histTop + histPlotH - posH}
                          width={barW}
                          height={posH}
                          fill={focusSeries.color}
                          fillOpacity={isHovered ? 0.85 : 0.6}
                          rx={1.5}
                        />
                      )}
                    </g>
                  );
                })}

                {ticks.map((t) => (
                  <text
                    key={`xtick-${t}`}
                    x={toX(t)}
                    y={histTop + histPlotH + 13}
                    textAnchor="middle"
                    className="fill-slate-500 font-mono text-[10px] tabular-nums"
                  >
                    {t.toFixed(1)}
                  </text>
                ))}
                <text
                  x={padLeft + plotW / 2}
                  y={histTop + histPlotH + 25}
                  textAnchor="middle"
                  className="fill-slate-600 text-[11px] font-medium"
                >
                  Mean Predicted Probability
                </text>
              </g>
            );
          })()}

          {/* Invisible Interactive Hover Columns */}
          {focusSeries.bins.map((b) => {
            const x1 = toX(b.lower);
            const x2 = toX(b.upper);
            return (
              <rect
                key={`hover-${b.index}`}
                x={x1}
                y={padTop}
                width={Math.max(8, x2 - x1)}
                height={plotH + histHeight}
                fill="transparent"
                onMouseEnter={() => setHoveredBinIndex(b.index)}
              />
            );
          })}
        </svg>

        {/* Precision Bin Inspector Strip */}
        <div className="mt-3 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs min-h-[38px]">
          {hoveredBins && hoveredBinIndex !== null ? (
            <div className="flex flex-wrap items-center gap-4">
              <span className="font-mono tabular-nums font-medium text-slate-900">
                Bin [{focusSeries.bins[hoveredBinIndex].lower.toFixed(2)},{' '}
                {focusSeries.bins[hoveredBinIndex].upper.toFixed(2)}]
              </span>
              {hoveredBins.map(({ series, bin }) => (
                <div
                  key={series.id}
                  className="flex items-center gap-1.5 font-mono tabular-nums"
                >
                  <span
                    className="inline-block w-2 h-2 rounded-full"
                    style={{ backgroundColor: series.color }}
                  />
                  <span className="text-slate-600 font-sans">{series.label}:</span>
                  {bin && bin.count > 0 ? (
                    <span className="text-slate-900">
                      p̄={(bin.avgPred * 100).toFixed(1)}% · ȳ=
                      {(bin.empFreq * 100).toFixed(1)}% · Δ=
                      {(bin.gap * 100).toFixed(1)}% (n={bin.count})
                    </span>
                  ) : (
                    <span className="text-slate-400">empty</span>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <span className="text-slate-400">
              Hover over any probability bin column to inspect predicted vs. empirical positive rates and sample counts.
            </span>
          )}
        </div>
      </div>
    </div>
  );
};
