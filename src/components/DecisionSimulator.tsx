import React, { useMemo, useState } from 'react';
import { CalibrationMethod, DomainId, ExperimentResults, ModelId } from '../ml/types';

interface DecisionSimulatorProps {
  results: ExperimentResults;
  domain: DomainId;
  activeModel: ModelId;
  activeCalibration: CalibrationMethod;
}

const DOMAIN_COST_DEFAULTS: Record<
  DomainId,
  { fpLabel: string; fnLabel: string; fpDefault: number; fnDefault: number }
> = {
  clinical: {
    fpLabel: 'False Positive (Follow-up Biopsy / Screen)',
    fnLabel: 'False Negative (Missed Diagnosis)',
    fpDefault: 300,
    fnDefault: 2400,
  },
  fraud: {
    fpLabel: 'False Positive (Declined Legitimate Card)',
    fnLabel: 'False Negative (Uncaught Fraud Loss)',
    fpDefault: 45,
    fnDefault: 450,
  },
  churn: {
    fpLabel: 'False Positive (Unnecessary Retention Offer)',
    fnLabel: 'False Negative (Lost Enterprise Account)',
    fpDefault: 200,
    fnDefault: 1400,
  },
};

function computeDecisionCost(
  probs: number[],
  labels: (0 | 1)[],
  threshold: number,
  fpCost: number,
  fnCost: number
) {
  let fp = 0;
  let fn = 0;
  let tp = 0;
  let tn = 0;
  for (let i = 0; i < probs.length; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    const y = labels[i];
    if (pred === 1 && y === 0) fp++;
    else if (pred === 0 && y === 1) fn++;
    else if (pred === 1 && y === 1) tp++;
    else tn++;
  }
  const totalCost = fp * fpCost + fn * fnCost;
  const costPer1000 = (totalCost / probs.length) * 1000;
  return { fp, fn, tp, tn, costPer1000 };
}

export const DecisionSimulator: React.FC<DecisionSimulatorProps> = ({
  results,
  domain,
  activeModel,
}) => {
  const defaults = DOMAIN_COST_DEFAULTS[domain];
  const [fpCost, setFpCost] = useState<number>(defaults.fpDefault);
  const [fnCost, setFnCost] = useState<number>(defaults.fnDefault);
  const [prevDomain, setPrevDomain] = useState<DomainId>(domain);

  if (domain !== prevDomain) {
    setPrevDomain(domain);
    setFpCost(DOMAIN_COST_DEFAULTS[domain].fpDefault);
    setFnCost(DOMAIN_COST_DEFAULTS[domain].fnDefault);
  }

  const bayesThreshold = useMemo(() => {
    return fpCost / Math.max(1, fpCost + fnCost);
  }, [fpCost, fnCost]);

  const modelResult = results.models[activeModel];
  const testLabels = useMemo(
    () => results.split.test.map((d) => d.label),
    [results.split.test]
  );

  const operatingStats = useMemo(() => {
    const uncal = computeDecisionCost(
      modelResult.rawProbs,
      testLabels,
      bayesThreshold,
      fpCost,
      fnCost
    );
    const platt = computeDecisionCost(
      modelResult.plattProbs,
      testLabels,
      bayesThreshold,
      fpCost,
      fnCost
    );
    const isotonic = computeDecisionCost(
      modelResult.isotonicProbs,
      testLabels,
      bayesThreshold,
      fpCost,
      fnCost
    );
    return { uncal, platt, isotonic };
  }, [modelResult, testLabels, bayesThreshold, fpCost, fnCost]);

  // Sweep threshold from 0.05 to 0.95 for cost curve
  const costSweep = useMemo(() => {
    const points: { t: number; uncal: number; platt: number; isotonic: number }[] = [];
    for (let k = 5; k <= 95; k += 3) {
      const t = k / 100;
      points.push({
        t,
        uncal: computeDecisionCost(modelResult.rawProbs, testLabels, t, fpCost, fnCost).costPer1000,
        platt: computeDecisionCost(modelResult.plattProbs, testLabels, t, fpCost, fnCost).costPer1000,
        isotonic: computeDecisionCost(modelResult.isotonicProbs, testLabels, t, fpCost, fnCost).costPer1000,
      });
    }
    return points;
  }, [modelResult, testLabels, fpCost, fnCost]);

  // Top 8 illustrative test instances sorted by largest calibration correction
  const sampleRows = useMemo(() => {
    return results.split.test
      .map((pt, idx) => {
        const raw = modelResult.rawProbs[idx];
        const platt = modelResult.plattProbs[idx];
        const iso = modelResult.isotonicProbs[idx];
        const shift = Math.max(Math.abs(platt - raw), Math.abs(iso - raw));
        return {
          id: pt.id,
          label: pt.label,
          raw,
          platt,
          iso,
          shift,
        };
      })
      .sort((a, b) => b.shift - a.shift)
      .slice(0, 8);
  }, [results.split.test, modelResult]);

  // SVG Geometry for Cost Sweep Curve
  const w = 540;
  const h = 230;
  const padL = 62;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const { minCost, maxCost } = useMemo(() => {
    let minC = Infinity;
    let maxC = 1;
    for (const pt of costSweep) {
      minC = Math.min(minC, pt.uncal, pt.platt, pt.isotonic);
      maxC = Math.max(maxC, pt.uncal, pt.platt, pt.isotonic);
    }
    const pad = Math.max(100, (maxC - minC) * 0.12);
    return { minCost: Math.max(0, minC - pad), maxCost: maxC + pad };
  }, [costSweep]);

  const toX = (t: number) => padL + ((t - 0.05) / 0.9) * plotW;
  const toY = (c: number) =>
    padT + (1 - (c - minCost) / Math.max(1, maxCost - minCost)) * plotH;

  const buildPath = (key: 'uncal' | 'platt' | 'isotonic') =>
    costSweep
      .map(
        (pt, i) =>
          `${i === 0 ? 'M' : 'L'} ${toX(pt.t).toFixed(2)} ${toY(pt[key]).toFixed(2)}`
      )
      .join(' ');

  const bestCalCost = Math.min(
    operatingStats.platt.costPer1000,
    operatingStats.isotonic.costPer1000
  );
  const savings = operatingStats.uncal.costPer1000 - bestCalCost;

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 pb-4 border-b border-slate-100">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Risk-Based Decision Threshold Simulator
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Bayes-optimal decision threshold τ* = C_FP / (C_FP + C_FN) evaluated on {modelResult.modelName}
          </p>
        </div>

        <div className="text-xs font-mono tabular-nums text-slate-700 bg-slate-50 border border-slate-200 rounded px-3 py-1.5 shrink-0">
          Bayes Threshold τ* = <strong className="text-blue-700">{(bayesThreshold * 100).toFixed(1)}%</strong>
        </div>
      </div>

      {/* Cost Controls + Savings Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 pt-4">
        <div className="lg:col-span-5 space-y-4">
          <div className="space-y-3 bg-slate-50 border border-slate-200 rounded-md p-4">
            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <label htmlFor="fp-cost" className="font-medium text-slate-700">
                  {defaults.fpLabel}
                </label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  ${fpCost.toLocaleString()}
                </span>
              </div>
              <input
                id="fp-cost"
                type="range"
                min={25}
                max={1500}
                step={25}
                value={fpCost}
                onChange={(e) => setFpCost(Number(e.target.value))}
                className="precision-slider w-full"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <label htmlFor="fn-cost" className="font-medium text-slate-700">
                  {defaults.fnLabel}
                </label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  ${fnCost.toLocaleString()}
                </span>
              </div>
              <input
                id="fn-cost"
                type="range"
                min={100}
                max={5000}
                step={50}
                value={fnCost}
                onChange={(e) => setFnCost(Number(e.target.value))}
                className="precision-slider w-full"
              />
            </div>
          </div>

          {/* Expected Cost Comparison Table at Bayes Threshold */}
          <div className="border border-slate-200 rounded-md overflow-hidden">
            <table className="w-full text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <tr>
                  <th className="text-left font-medium px-3 py-2">Scoring Method @ τ*</th>
                  <th className="text-right font-medium px-3 py-2">FP / FN</th>
                  <th className="text-right font-medium px-3 py-2">Cost / 1k Cases</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                <tr>
                  <td className="px-3 py-2 font-sans font-medium text-amber-700">
                    Uncalibrated
                  </td>
                  <td className="px-3 py-2 text-right text-slate-600">
                    {operatingStats.uncal.fp} / {operatingStats.uncal.fn}
                  </td>
                  <td className="px-3 py-2 text-right font-semibold text-slate-900">
                    ${Math.round(operatingStats.uncal.costPer1000).toLocaleString()}
                  </td>
                </tr>
                <tr>
                  <td className="px-3 py-2 font-sans font-medium text-blue-700">
                    Platt Scaling
                  </td>
                  <td className="px-3 py-2 text-right text-slate-600">
                    {operatingStats.platt.fp} / {operatingStats.platt.fn}
                  </td>
                  <td className="px-3 py-2 text-right font-semibold text-slate-900">
                    ${Math.round(operatingStats.platt.costPer1000).toLocaleString()}
                  </td>
                </tr>
                <tr>
                  <td className="px-3 py-2 font-sans font-medium text-emerald-700">
                    Isotonic (PAVA)
                  </td>
                  <td className="px-3 py-2 text-right text-slate-600">
                    {operatingStats.isotonic.fp} / {operatingStats.isotonic.fn}
                  </td>
                  <td className="px-3 py-2 text-right font-semibold text-slate-900">
                    ${Math.round(operatingStats.isotonic.costPer1000).toLocaleString()}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <p className="text-xs text-slate-600 leading-relaxed">
            {savings > 0 ? (
              <>
                Applying the Bayes threshold <span className="font-mono font-medium">τ* = {(bayesThreshold * 100).toFixed(1)}%</span> on calibrated probabilities reduces expected decision cost by{' '}
                <strong className="font-mono text-emerald-700">
                  ${Math.round(savings).toLocaleString()} per 1,000 cases
                </strong>{' '}
                compared to raw uncalibrated scores.
              </>
            ) : (
              <>
                At this cost ratio and base model, raw scores already align closely near τ* = {(bayesThreshold * 100).toFixed(1)}%; switch to Gaussian Naive Bayes or increase feature correlation to observe severe threshold miscalibration.
              </>
            )}
          </p>
        </div>

        {/* Right 7 cols: Cost vs Threshold SVG Curve */}
        <div className="lg:col-span-7">
          <div className="flex items-center justify-between mb-2 text-xs">
            <span className="font-medium text-slate-700">
              Expected Decision Cost Across Operating Thresholds
            </span>
            <div className="flex items-center gap-3 text-[11px]">
              <span className="inline-flex items-center gap-1 text-amber-700">
                <span className="w-2.5 h-0.5 bg-amber-600 inline-block" />
                Uncalibrated
              </span>
              <span className="inline-flex items-center gap-1 text-blue-700">
                <span className="w-2.5 h-0.5 bg-blue-600 inline-block" />
                Platt
              </span>
              <span className="inline-flex items-center gap-1 text-emerald-700">
                <span className="w-2.5 h-0.5 bg-emerald-600 inline-block" />
                Isotonic
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto select-none">
            {[0, 0.33, 0.66, 1].map((frac) => {
              const val = minCost + frac * (maxCost - minCost);
              const y = toY(val);
              return (
                <g key={`cg-${frac}`}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={padL + plotW}
                    y2={y}
                    stroke="#F1F5F9"
                    strokeWidth="1"
                  />
                  <text
                    x={padL - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    className="fill-slate-400 font-mono text-[10px] tabular-nums"
                  >
                    ${Math.round(val / 1000)}k
                  </text>
                </g>
              );
            })}

            <rect
              x={padL}
              y={padT}
              width={plotW}
              height={plotH}
              fill="none"
              stroke="#E2E8F0"
              strokeWidth="1"
            />

            {/* Bayes-Optimal Threshold Marker */}
            {bayesThreshold >= 0.05 && bayesThreshold <= 0.95 && (
              <g>
                <line
                  x1={toX(bayesThreshold)}
                  y1={padT}
                  x2={toX(bayesThreshold)}
                  y2={padT + plotH}
                  stroke="#2563EB"
                  strokeWidth="1.3"
                  strokeDasharray="4 3"
                />
                <text
                  x={Math.min(padL + plotW - 32, Math.max(padL + 32, toX(bayesThreshold)))}
                  y={padT + 12}
                  textAnchor="middle"
                  className="fill-blue-700 font-mono text-[10px] font-semibold"
                >
                  τ*={(bayesThreshold * 100).toFixed(0)}%
                </text>
              </g>
            )}

            <path
              d={buildPath('uncal')}
              fill="none"
              stroke="#D97706"
              strokeWidth="2"
              strokeDasharray="4 3"
            />
            <path
              d={buildPath('platt')}
              fill="none"
              stroke="#2563EB"
              strokeWidth="2.2"
            />
            <path
              d={buildPath('isotonic')}
              fill="none"
              stroke="#059669"
              strokeWidth="2.2"
            />

            {[0.1, 0.3, 0.5, 0.7, 0.9].map((t) => (
              <text
                key={`cx-${t}`}
                x={toX(t)}
                y={padT + plotH + 14}
                textAnchor="middle"
                className="fill-slate-400 font-mono text-[10px] tabular-nums"
              >
                {t.toFixed(1)}
              </text>
            ))}

            <text
              x={padL + plotW / 2}
              y={h - 4}
              textAnchor="middle"
              className="fill-slate-600 text-[10.5px] font-medium"
            >
              Decision Probability Threshold (τ)
            </text>
          </svg>
        </div>
      </div>

      {/* Instance-Level Calibration Shift Inspector */}
      <div className="mt-5 pt-4 border-t border-slate-100">
        <div className="flex items-center justify-between mb-2.5">
          <h4 className="text-xs font-semibold text-slate-800">
            Test Set Sample Inspector (Largest Probability Adjustments)
          </h4>
          <span className="text-[11px] text-slate-500">
            Action evaluated at Bayes threshold τ* = {(bayesThreshold * 100).toFixed(1)}%
          </span>
        </div>

        <div className="overflow-x-auto border border-slate-200 rounded-md">
          <table className="w-full text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="text-left font-medium px-3 py-2">Sample ID</th>
                <th className="text-right font-medium px-3 py-2">Raw Score</th>
                <th className="text-right font-medium px-3 py-2">Platt Calibrated</th>
                <th className="text-right font-medium px-3 py-2">Isotonic (PAVA)</th>
                <th className="text-left font-medium px-3 py-2">Decision Flip</th>
                <th className="text-left font-medium px-3 py-2">True Outcome</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {sampleRows.map((r) => {
                const rawAct = r.raw >= bayesThreshold;
                const plattAct = r.platt >= bayesThreshold;
                const flipped = rawAct !== plattAct;
                return (
                  <tr key={r.id} className="hover:bg-slate-50/70">
                    <td className="px-3 py-2 text-slate-700">#{r.id}</td>
                    <td className="px-3 py-2 text-right text-amber-700">
                      {(r.raw * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-blue-700">
                      {(r.platt * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-emerald-700">
                      {(r.iso * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-2 font-sans">
                      {flipped ? (
                        <span className="text-blue-700 font-medium">
                          {rawAct ? 'Flag → Clear' : 'Clear → Flag'}
                        </span>
                      ) : (
                        <span className="text-slate-400">
                          {plattAct ? 'Flag (Unchanged)' : 'Clear (Unchanged)'}
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 font-sans">
                      {r.label === 1 ? (
                        <span className="text-rose-700 font-medium">
                          ● {results.split.positiveLabel}
                        </span>
                      ) : (
                        <span className="text-slate-600">
                          ○ {results.split.negativeLabel}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
