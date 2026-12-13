import React, { useMemo, useState } from 'react';
import { CalibrationMethod, ExperimentResults, ModelId } from '../ml/types';

interface DistributionAndMappingChartProps {
  results: ExperimentResults;
  activeModel: ModelId;
  activeCalibration: CalibrationMethod;
}

export const DistributionAndMappingChart: React.FC<
  DistributionAndMappingChartProps
> = ({ results, activeModel, activeCalibration }) => {
  const [hoveredCurveRaw, setHoveredCurveRaw] = useState<number | null>(null);
  const modelResult = results.models[activeModel];

  // Compare Uncalibrated vs chosen Calibrated method (default to Platt if uncalibrated selected)
  const targetCal: 'platt' | 'isotonic' =
    activeCalibration === 'isotonic' ? 'isotonic' : 'platt';

  const uncalHist = modelResult.metrics.uncalibrated.histogram;
  const calHist = modelResult.metrics[targetCal].histogram;

  const maxHistCount = useMemo(() => {
    let m = 1;
    for (const b of uncalHist) if (b.totalCount > m) m = b.totalCount;
    for (const b of calHist) if (b.totalCount > m) m = b.totalCount;
    return m;
  }, [uncalHist, calHist]);

  // SVG dimensions for Histogram Panel
  const hW = 460;
  const hH = 220;
  const hPadL = 42;
  const hPadR = 16;
  const hPadT = 18;
  const hPadB = 34;
  const hPlotW = hW - hPadL - hPadR;
  const hPlotH = hH - hPadT - hPadB;

  // SVG dimensions for Mapping Curve Panel
  const mW = 440;
  const mH = 260;
  const mPadL = 48;
  const mPadR = 18;
  const mPadT = 18;
  const mPadB = 38;
  const mPlotW = mW - mPadL - mPadR;
  const mPlotH = mH - mPadT - mPadB;

  const toMX = (v: number) => mPadL + v * mPlotW;
  const toMY = (v: number) => mPadT + (1 - v) * mPlotH;

  const plattPath = useMemo(() => {
    return modelResult.mappingCurve
      .map(
        (pt, i) =>
          `${i === 0 ? 'M' : 'L'} ${toMX(pt.raw).toFixed(2)} ${toMY(pt.platt).toFixed(2)}`
      )
      .join(' ');
  }, [modelResult.mappingCurve]);

  const isotonicPath = useMemo(() => {
    return modelResult.mappingCurve
      .map(
        (pt, i) =>
          `${i === 0 ? 'M' : 'L'} ${toMX(pt.raw).toFixed(2)} ${toMY(pt.isotonic).toFixed(2)}`
      )
      .join(' ');
  }, [modelResult.mappingCurve]);

  const hoveredMappingPt = useMemo(() => {
    if (hoveredCurveRaw === null) return null;
    let closest = modelResult.mappingCurve[0];
    let minDiff = Infinity;
    for (const pt of modelResult.mappingCurve) {
      const diff = Math.abs(pt.raw - hoveredCurveRaw);
      if (diff < minDiff) {
        minDiff = diff;
        closest = pt;
      }
    }
    return closest;
  }, [hoveredCurveRaw, modelResult.mappingCurve]);

  const renderHistSvg = (
    title: string,
    hist: typeof uncalHist,
    accentColor: string,
    meanPred: number
  ) => (
    <div>
      <div className="flex items-center justify-between mb-1.5">
        <span className="text-xs font-semibold text-slate-800">{title}</span>
        <span className="text-[11px] font-mono tabular-nums text-slate-500">
          Mean p̂ = {(meanPred * 100).toFixed(1)}%
        </span>
      </div>
      <svg viewBox={`0 0 ${hW} ${hH}`} className="w-full h-auto select-none">
        {[0, 0.5, 1].map((frac) => {
          const y = hPadT + (1 - frac) * hPlotH;
          const val = Math.round(frac * maxHistCount);
          return (
            <g key={`hg-${frac}`}>
              <line
                x1={hPadL}
                y1={y}
                x2={hPadL + hPlotW}
                y2={y}
                stroke="#F1F5F9"
                strokeWidth="1"
              />
              <text
                x={hPadL - 6}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[10px] tabular-nums"
              >
                {val}
              </text>
            </g>
          );
        })}

        <rect
          x={hPadL}
          y={hPadT}
          width={hPlotW}
          height={hPlotH}
          fill="none"
          stroke="#E2E8F0"
          strokeWidth="1"
        />

        {hist.map((b, idx) => {
          const slotW = hPlotW / hist.length;
          const x = hPadL + idx * slotW + 2;
          const barW = Math.max(4, slotW - 4);
          const totalH = (b.totalCount / maxHistCount) * (hPlotH - 4);
          const posH =
            b.totalCount > 0 ? (b.posCount / b.totalCount) * totalH : 0;

          return (
            <g key={`hb-${idx}`}>
              {/* Negative class bar portion */}
              <rect
                x={x}
                y={hPadT + hPlotH - totalH}
                width={barW}
                height={totalH}
                fill="#CBD5E1"
                rx={1.5}
              />
              {/* Positive class stacked bottom */}
              {posH > 0 && (
                <rect
                  x={x}
                  y={hPadT + hPlotH - posH}
                  width={barW}
                  height={posH}
                  fill={accentColor}
                  fillOpacity={0.82}
                  rx={1.5}
                />
              )}
            </g>
          );
        })}

        {/* Base rate / mean prediction vertical reference */}
        <line
          x1={hPadL + meanPred * hPlotW}
          y1={hPadT}
          x2={hPadL + meanPred * hPlotW}
          y2={hPadT + hPlotH}
          stroke="#0F172A"
          strokeWidth="1.2"
          strokeDasharray="3 3"
        />

        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <text
            key={`hx-${t}`}
            x={hPadL + t * hPlotW}
            y={hPadT + hPlotH + 14}
            textAnchor="middle"
            className="fill-slate-500 font-mono text-[10px] tabular-nums"
          >
            {t.toFixed(2)}
          </text>
        ))}
        <text
          x={hPadL + hPlotW / 2}
          y={hH - 4}
          textAnchor="middle"
          className="fill-slate-500 text-[10px]"
        >
          Predicted Probability Bin
        </text>
      </svg>
    </div>
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      {/* Left 7 cols: Uncalibrated vs Calibrated Probability Distribution */}
      <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 pb-4 border-b border-slate-100">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Uncalibrated vs. Calibrated Probability Distributions
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Score density stacked by true outcome ({results.split.positiveLabel} vs.{' '}
              {results.split.negativeLabel})
            </p>
          </div>
          <div className="flex items-center gap-3 text-[11px] text-slate-600 shrink-0">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-xs bg-slate-300 inline-block" />
              Negative (y=0)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="w-2.5 h-2.5 rounded-xs inline-block"
                style={{
                  backgroundColor:
                    targetCal === 'platt' ? '#2563EB' : '#059669',
                }}
              />
              Positive (y=1)
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-4">
          {renderHistSvg(
            `Uncalibrated ${modelResult.shortName}`,
            uncalHist,
            '#D97706',
            modelResult.metrics.uncalibrated.meanPred
          )}
          {renderHistSvg(
            `${targetCal === 'platt' ? 'Platt Scaled' : 'Isotonic Calibrated'} ${modelResult.shortName}`,
            calHist,
            targetCal === 'platt' ? '#2563EB' : '#059669',
            modelResult.metrics[targetCal].meanPred
          )}
        </div>
      </div>

      {/* Right 5 cols: Learned Calibration Mapping Curve */}
      <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between">
        <div>
          <div className="pb-3 border-b border-slate-100">
            <h3 className="text-base font-semibold text-slate-900">
              Learned Calibration Transform
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Mapping raw probability p_raw → calibrated probability p_cal
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-4 py-2.5 text-xs">
            <span className="inline-flex items-center gap-1.5 text-slate-700">
              <span className="w-3 h-0.5 bg-blue-600 inline-block" />
              Platt (A={modelResult.plattParams.a.toFixed(2)}, B=
              {modelResult.plattParams.b.toFixed(2)})
            </span>
            <span className="inline-flex items-center gap-1.5 text-slate-700">
              <span className="w-3 h-0.5 bg-emerald-600 inline-block" />
              Isotonic ({modelResult.isotonicBlocks.length} PAVA blocks)
            </span>
          </div>

          <svg
            viewBox={`0 0 ${mW} ${mH}`}
            className="w-full h-auto select-none cursor-crosshair"
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const svgX = ((e.clientX - rect.left) / rect.width) * mW;
              const raw = Math.min(1, Math.max(0, (svgX - mPadL) / mPlotW));
              setHoveredCurveRaw(raw);
            }}
            onMouseLeave={() => setHoveredCurveRaw(null)}
          >
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <g key={`mg-${t}`}>
                <line
                  x1={toMX(t)}
                  y1={mPadT}
                  x2={toMX(t)}
                  y2={mPadT + mPlotH}
                  stroke="#F1F5F9"
                  strokeWidth="1"
                />
                <line
                  x1={mPadL}
                  y1={toMY(t)}
                  x2={mPadL + mPlotW}
                  y2={toMY(t)}
                  stroke="#F1F5F9"
                  strokeWidth="1"
                />
                <text
                  x={mPadL - 6}
                  y={toMY(t) + 3.5}
                  textAnchor="end"
                  className="fill-slate-400 font-mono text-[10px] tabular-nums"
                >
                  {t.toFixed(2)}
                </text>
                <text
                  x={toMX(t)}
                  y={mPadT + mPlotH + 14}
                  textAnchor="middle"
                  className="fill-slate-400 font-mono text-[10px] tabular-nums"
                >
                  {t.toFixed(2)}
                </text>
              </g>
            ))}

            <rect
              x={mPadL}
              y={mPadT}
              width={mPlotW}
              height={mPlotH}
              fill="none"
              stroke="#CBD5E1"
              strokeWidth="1"
            />

            {/* Identity line */}
            <line
              x1={toMX(0)}
              y1={toMY(0)}
              x2={toMX(1)}
              y2={toMY(1)}
              stroke="#94A3B8"
              strokeWidth="1.25"
              strokeDasharray="4 4"
            />

            {/* Isotonic Curve */}
            <path
              d={isotonicPath}
              fill="none"
              stroke="#059669"
              strokeWidth="2.2"
            />

            {/* Platt Curve */}
            <path
              d={plattPath}
              fill="none"
              stroke="#2563EB"
              strokeWidth="2.2"
            />

            {hoveredMappingPt && (
              <g>
                <line
                  x1={toMX(hoveredMappingPt.raw)}
                  y1={mPadT}
                  x2={toMX(hoveredMappingPt.raw)}
                  y2={mPadT + mPlotH}
                  stroke="#94A3B8"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                />
                <circle
                  cx={toMX(hoveredMappingPt.raw)}
                  cy={toMY(hoveredMappingPt.platt)}
                  r={4}
                  fill="#2563EB"
                  stroke="#FFFFFF"
                  strokeWidth="1.5"
                />
                <circle
                  cx={toMX(hoveredMappingPt.raw)}
                  cy={toMY(hoveredMappingPt.isotonic)}
                  r={4}
                  fill="#059669"
                  stroke="#FFFFFF"
                  strokeWidth="1.5"
                />
              </g>
            )}

            <text
              x={mPadL + mPlotW / 2}
              y={mH - 5}
              textAnchor="middle"
              className="fill-slate-600 text-[10.5px] font-medium"
            >
              Raw Uncalibrated Score
            </text>
            <text
              x={13}
              y={mPadT + mPlotH / 2}
              textAnchor="middle"
              transform={`rotate(-90, 13, ${mPadT + mPlotH / 2})`}
              className="fill-slate-600 text-[10.5px] font-medium"
            >
              Calibrated Probability
            </text>
          </svg>
        </div>

        <div className="pt-2 border-t border-slate-100 text-xs font-mono tabular-nums text-slate-600 min-h-[24px]">
          {hoveredMappingPt ? (
            <span>
              Raw {(hoveredMappingPt.raw * 100).toFixed(1)}% → Platt{' '}
              <strong className="text-blue-700">
                {(hoveredMappingPt.platt * 100).toFixed(1)}%
              </strong>{' '}
              · Isotonic{' '}
              <strong className="text-emerald-700">
                {(hoveredMappingPt.isotonic * 100).toFixed(1)}%
              </strong>
            </span>
          ) : (
            <span className="font-sans text-slate-400">
              Hover curve to inspect the exact score transformation.
            </span>
          )}
        </div>
      </div>
    </div>
  );
};
