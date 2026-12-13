import React from 'react';
import { ExperimentResults, ModelId } from '../ml/types';

interface CalibrationReportProps {
  results: ExperimentResults;
  activeModel: ModelId;
  nBins: number;
  onExportMarkdown: () => void;
}

export const CalibrationReport: React.FC<CalibrationReportProps> = ({
  results,
  activeModel,
  nBins,
  onExportMarkdown,
}) => {
  const modelsList = [
    results.models.logistic,
    results.models.random_forest,
    results.models.naive_bayes,
  ];

  // Find best uncalibrated ECE & best calibrated ECE
  const sortedUncal = [...modelsList].sort(
    (a, b) => a.metrics.uncalibrated.ece - b.metrics.uncalibrated.ece
  );
  const bestUncalModel = sortedUncal[0];
  const worstUncalModel = sortedUncal[sortedUncal.length - 1];

  const activeRes = results.models[activeModel];
  const uncalEce = activeRes.metrics.uncalibrated.ece;
  const plattEce = activeRes.metrics.platt.ece;
  const isoEce = activeRes.metrics.isotonic.ece;
  const bestCalMethod = plattEce <= isoEce ? 'Platt Scaling' : 'Isotonic Regression';
  const bestCalEce = Math.min(plattEce, isoEce);
  const eceReductionPct =
    uncalEce > 1e-6 ? ((uncalEce - bestCalEce) / uncalEce) * 100 : 0;

  return (
    <section
      id="report"
      className="bg-white border border-slate-200 rounded-lg p-6 space-y-6"
    >
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Analytical Report: Probability Calibration &amp; Risk Assessment
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Live experimental findings on {results.split.domainName} · Evaluated across{' '}
            {results.split.test.length} held-out test instances ({nBins} reliability bins)
          </p>
        </div>

        <button
          type="button"
          onClick={onExportMarkdown}
          className="px-3.5 py-2 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md whitespace-nowrap shrink-0 transition-colors"
        >
          Download Markdown Report
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-sm text-slate-700 leading-relaxed">
        {/* Column 1 */}
        <div className="space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900 mb-1.5">
              01. Empirical Comparison Across Model Families
            </h3>
            <p>
              In this run on <strong>{results.split.domainName}</strong> (empirical base rate{' '}
              <span className="font-mono tabular-nums">
                {(activeRes.metrics.uncalibrated.baseRate * 100).toFixed(1)}%
              </span>
              ),{' '}
              <strong>{bestUncalModel.modelName}</strong> achieved the lowest uncalibrated
              Expected Calibration Error at{' '}
              <span className="font-mono tabular-nums font-medium text-slate-900">
                {(bestUncalModel.metrics.uncalibrated.ece * 100).toFixed(2)}%
              </span>
              , whereas <strong>{worstUncalModel.modelName}</strong> exhibited the highest
              raw miscalibration with an ECE of{' '}
              <span className="font-mono tabular-nums font-medium text-rose-700">
                {(worstUncalModel.metrics.uncalibrated.ece * 100).toFixed(2)}%
              </span>
              .
            </p>
            <p className="mt-2">
              This divergence reflects each algorithm&apos;s inductive bias. Gaussian Naive
              Bayes assumes conditional independence among correlated predictors, double-counting
              shared evidence and pushing predicted probabilities toward extreme{' '}
              <span className="font-mono">0.0</span> and <span className="font-mono">1.0</span>{' '}
              (classic S-inverted overconfidence). Conversely, Random Forest averages across
              bootstrapped CART trees with smoothed leaves, compressing probabilities away from
              the boundaries and creating underconfident predictions in the tails.
            </p>
          </div>

          <div>
            <h3 className="text-sm font-semibold text-slate-900 mb-1.5">
              02. Impact of Platt Scaling vs. Isotonic Regression
            </h3>
            <p>
              For the selected <strong>{activeRes.modelName}</strong>, post-hoc calibration
              trained strictly on the held-out calibration split (
              <span className="font-mono tabular-nums">{results.split.calibration.length}</span>{' '}
              samples) lowered ECE from{' '}
              <span className="font-mono tabular-nums font-medium">
                {(uncalEce * 100).toFixed(2)}%
              </span>{' '}
              to{' '}
              <span className="font-mono tabular-nums font-medium text-blue-700">
                {(plattEce * 100).toFixed(2)}%
              </span>{' '}
              via Platt Scaling and{' '}
              <span className="font-mono tabular-nums font-medium text-emerald-700">
                {(isoEce * 100).toFixed(2)}%
              </span>{' '}
              via Isotonic Regression ({bestCalMethod} achieved a{' '}
              <span className="font-mono tabular-nums font-semibold">
                {eceReductionPct.toFixed(1)}%
              </span>{' '}
              relative reduction in ECE).
            </p>
            <p className="mt-2">
              Crucially, both calibrators apply monotonic transformations, preserving rank
              ordering (ROC AUC stays near{' '}
              <span className="font-mono tabular-nums">
                {activeRes.metrics.uncalibrated.rocAuc.toFixed(3)}
              </span>{' '}
              before and{' '}
              <span className="font-mono tabular-nums">
                {activeRes.metrics.platt.rocAuc.toFixed(3)}
              </span>{' '}
              after) while slashing Brier Score and Log Loss. Platt Scaling fits a smooth
              2-parameter logistic sigmoid and resists overfitting on smaller calibration sets,
              whereas PAVA Isotonic Regression adapts non-parametrically to arbitrary S-shaped or
              asymmetric distortions when sufficient calibration data is available.
            </p>
          </div>
        </div>

        {/* Column 2 */}
        <div className="space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900 mb-1.5">
              03. Why Calibration Is Essential for Real-World Decisions
            </h3>
            <p>
              Discrimination metrics such as ROC AUC only measure whether positive instances rank
              above negative ones; they cannot verify whether a predicted score of{' '}
              <span className="font-mono">0.70</span> corresponds to a true{' '}
              <span className="font-mono">70%</span> event rate. Whenever downstream systems
              weigh asymmetric costs—screening patients for follow-up biopsies, flagging
              suspicious card transactions, or dispatching enterprise retention incentives—actions
              depend on comparing predicted risk against the Bayes-optimal threshold{' '}
              <span className="font-mono">τ* = C_FP / (C_FP + C_FN)</span>.
            </p>
            <p className="mt-2">
              If a model outputs overconfident probabilities, operating at <span className="font-mono">τ*</span>{' '}
              triggers excessive false alarms and wasted interventions; if it outputs
              compressed probabilities, high-risk events fail to cross the action threshold.
              Calibration bridges ranking and quantitative risk assessment so probabilities remain
              interpretable across teams, portfolios, and shifting class priors.
            </p>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-md p-4">
            <h4 className="text-xs font-semibold text-slate-900 mb-2">
              Murphy Brier Score Decomposition ({activeRes.modelName})
            </h4>
            <div className="grid grid-cols-3 gap-3 text-xs font-mono tabular-nums">
              <div>
                <div className="text-slate-500 font-sans text-[11px]">Raw Reliability ↓</div>
                <div className="text-sm font-semibold text-amber-700 mt-0.5">
                  {activeRes.metrics.uncalibrated.brierReliability.toFixed(4)}
                </div>
              </div>
              <div>
                <div className="text-slate-500 font-sans text-[11px]">Platt Reliability ↓</div>
                <div className="text-sm font-semibold text-blue-700 mt-0.5">
                  {activeRes.metrics.platt.brierReliability.toFixed(4)}
                </div>
              </div>
              <div>
                <div className="text-slate-500 font-sans text-[11px]">Isotonic Reliability ↓</div>
                <div className="text-sm font-semibold text-emerald-700 mt-0.5">
                  {activeRes.metrics.isotonic.brierReliability.toFixed(4)}
                </div>
              </div>
            </div>
            <p className="text-[11px] text-slate-500 mt-2">
              Brier Score = Reliability − Resolution + Uncertainty (
              <span className="font-mono tabular-nums">
                {activeRes.metrics.uncalibrated.brierUncertainty.toFixed(4)}
              </span>
              ). Calibration minimizes the Reliability error term toward zero while preserving Resolution.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};
