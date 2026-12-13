import React, { useCallback, useMemo, useState } from 'react';
import { CalibrationReport } from './components/CalibrationReport';
import { DecisionSimulator } from './components/DecisionSimulator';
import { DistributionAndMappingChart } from './components/DistributionAndMappingChart';
import { ReliabilityChart } from './components/ReliabilityChart';
import { DOMAIN_META } from './ml/datasets';
import { recomputeBinningMetrics, runCalibrationExperiment } from './ml/pipeline';
import {
  BinningStrategy,
  CalibrationMethod,
  DatasetConfig,
  DomainId,
  ExperimentResults,
  ModelId,
} from './ml/types';

const MODEL_ORDER: ModelId[] = ['logistic', 'random_forest', 'naive_bayes'];

function getCalibrationStatus(ece: number): {
  glyph: string;
  label: string;
  className: string;
} {
  if (ece < 0.03) {
    return {
      glyph: '●',
      label: 'Calibrated',
      className: 'text-emerald-700',
    };
  }
  if (ece < 0.06) {
    return {
      glyph: '▲',
      label: 'Moderate Drift',
      className: 'text-amber-700',
    };
  }
  return {
    glyph: '✖',
    label: 'Miscalibrated',
    className: 'text-rose-700',
  };
}

export default function App() {
  const [config, setConfig] = useState<DatasetConfig>({
    domain: 'clinical',
    nSamples: 2000,
    baseRate: DOMAIN_META.clinical.defaultBaseRate,
    noiseLevel: 0.45,
    featureCorrelation: 0.65,
    seed: 2026,
  });

  const [nBins, setNBins] = useState<number>(10);
  const [binningStrategy, setBinningStrategy] = useState<BinningStrategy>('uniform');
  const [activeModel, setActiveModel] = useState<ModelId>('naive_bayes');
  const [activeCalibration, setActiveCalibration] =
    useState<CalibrationMethod>('platt');

  // Train models & fit calibrators whenever dataset config changes
  const trainedResults: ExperimentResults = useMemo(() => {
    return runCalibrationExperiment(config, 10, 'uniform');
  }, [config]);

  // Fast bin recomputation when only bin count or binning strategy changes
  const results: ExperimentResults = useMemo(() => {
    return recomputeBinningMetrics(trainedResults, nBins, binningStrategy);
  }, [trainedResults, nBins, binningStrategy]);

  const handleDomainChange = (domain: DomainId) => {
    setConfig((prev) => ({
      ...prev,
      domain,
      baseRate: DOMAIN_META[domain].defaultBaseRate,
    }));
  };

  const handleRetrainNewSeed = () => {
    setConfig((prev) => ({
      ...prev,
      seed: prev.seed + 17,
    }));
  };

  const handleExportReport = useCallback(() => {
    const activeRes = results.models[activeModel];
    const lines: string[] = [
      `# CalibraLab — Probability Calibration Report`,
      ``,
      `- **Dataset Domain**: ${results.split.domainName}`,
      `- **Splits**: Train=${results.split.train.length} · Calibration=${results.split.calibration.length} · Test=${results.split.test.length}`,
      `- **Empirical Test Base Rate**: ${(activeRes.metrics.uncalibrated.baseRate * 100).toFixed(2)}%`,
      `- **Reliability Binning**: ${nBins} bins (${binningStrategy})`,
      ``,
      `## Model & Calibration Comparison (Held-Out Test Set)`,
      ``,
      `| Model | Method | ECE | MCE | Brier Score | Log Loss | ROC AUC |`,
      `| :--- | :--- | ---: | ---: | ---: | ---: | ---: |`,
    ];

    for (const mId of MODEL_ORDER) {
      const m = results.models[mId];
      const rows: { label: string; key: CalibrationMethod }[] = [
        { label: 'Uncalibrated', key: 'uncalibrated' },
        { label: 'Platt Scaling', key: 'platt' },
        { label: 'Isotonic (PAVA)', key: 'isotonic' },
      ];
      for (const r of rows) {
        const met = m.metrics[r.key];
        lines.push(
          `| ${m.modelName} | ${r.label} | ${(met.ece * 100).toFixed(2)}% | ${(met.mce * 100).toFixed(2)}% | ${met.brier.toFixed(4)} | ${met.logLoss.toFixed(4)} | ${met.rocAuc.toFixed(4)} |`
        );
      }
    }

    lines.push(
      ``,
      `## Key Takeaways`,
      `1. **Ranking vs. Risk Assessment**: Monotonic calibration transforms (Platt Scaling and PAVA Isotonic Regression) preserve ROC AUC rank ordering while reducing Expected Calibration Error (ECE), Brier Score, and Log Loss.`,
      `2. **Model Calibration Signatures**: Gaussian Naive Bayes tends toward extreme overconfidence (probabilities pushed toward 0 and 1 under correlated predictors), while Random Forests often compress probabilities away from the tails.`,
      `3. **Decision Thresholding**: Well-calibrated probabilities allow downstream healthcare, fraud, and churn systems to apply the theoretical Bayes-optimal threshold τ* = C_FP / (C_FP + C_FN) directly without ad-hoc cutoff tuning.`
    );

    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `calibration-report-${config.domain}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, [results, activeModel, nBins, binningStrategy, config.domain]);

  const activeModelResult = results.models[activeModel];
  const activeMetrics = activeModelResult.metrics[activeCalibration];
  const uncalMetrics = activeModelResult.metrics.uncalibrated;

  const eceDelta = activeMetrics.ece - uncalMetrics.ece;
  const brierDelta = activeMetrics.brier - uncalMetrics.brier;
  const logLossDelta = activeMetrics.logLoss - uncalMetrics.logLoss;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Top Bar Contract: 1-row, 3-zone header */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-xs border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-6 h-14 flex items-center justify-between gap-8">
          <a
            href="#overview"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            CalibraLab
          </a>

          <nav
            aria-label="Primary sections"
            className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600"
          >
            <a
              href="#overview"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Overview
            </a>
            <a
              href="#reliability"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Reliability
            </a>
            <a
              href="#distributions"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Distributions
            </a>
            <a
              href="#simulator"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Decisions
            </a>
            <a
              href="#report"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Report
            </a>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleExportReport}
              className="px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              Export Report
            </button>
          </div>
        </div>
      </header>

      {/* Main Split Scientific Console */}
      <main className="max-w-[1440px] w-full mx-auto px-6 py-6 flex-1">
        {/* Page Title & Unboxed Metadata Strip */}
        <section id="overview" className="pb-6 border-b border-slate-200 mb-6">
          <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
            <div className="max-w-3xl">
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 mb-1.5">
                <span>{results.split.domainName}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  Train {results.split.train.length} / Cal {results.split.calibration.length} / Test{' '}
                  {results.split.test.length}
                </span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  Base Rate {(uncalMetrics.baseRate * 100).toFixed(1)}%
                </span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  Runtime {results.totalRuntimeMs.toFixed(0)} ms
                </span>
              </div>
              <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 text-balance">
                Calibrated Probability Scoring Workbench
              </h1>
              <p className="text-sm text-slate-600 mt-1.5 leading-relaxed">
                Train Logistic Regression, Random Forest, and Gaussian Naive Bayes classifiers in real time, fit post-hoc Platt Scaling and PAVA Isotonic Regression on a held-out calibration split, and evaluate true frequency alignment.
              </p>
            </div>

            {/* Active Calibration Method Segmented Switch */}
            <div className="flex flex-col items-start lg:items-end gap-1.5 shrink-0">
              <span className="text-[11px] font-medium text-slate-500">
                Active Calibration Method
              </span>
              <div className="inline-flex items-center p-1 bg-slate-100 border border-slate-200 rounded-md">
                {(
                  [
                    { id: 'uncalibrated', label: 'Uncalibrated' },
                    { id: 'platt', label: 'Platt Scaling' },
                    { id: 'isotonic', label: 'Isotonic (PAVA)' },
                  ] as const
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setActiveCalibration(item.id)}
                    className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                      activeCalibration === item.id
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Asymmetric Split Layout: Left Control Console + Right Visualization Stage */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
          {/* Left Control Column */}
          <aside className="xl:col-span-3 space-y-5 bg-white border border-slate-200 rounded-lg p-5 xl:sticky xl:top-20">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Experiment Parameters
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Configure dataset geometry and calibration evaluation.
              </p>
            </div>

            {/* Domain Selector */}
            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-slate-700">
                Problem Domain
              </label>
              <div className="grid grid-cols-1 gap-1.5">
                {(
                  [
                    { id: 'clinical', title: 'Clinical Disease Screening' },
                    { id: 'fraud', title: 'Transaction Fraud Detection' },
                    { id: 'churn', title: 'Enterprise Customer Churn' },
                  ] as const
                ).map((d) => (
                  <button
                    key={d.id}
                    type="button"
                    onClick={() => handleDomainChange(d.id)}
                    className={`text-left px-3 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap truncate ${
                      config.domain === d.id
                        ? 'bg-blue-50 text-blue-800 border-blue-200'
                        : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    {d.title}
                  </button>
                ))}
              </div>
            </div>

            {/* Model Focus Selector */}
            <div className="space-y-1.5 pt-3 border-t border-slate-100">
              <label className="block text-xs font-medium text-slate-700">
                Inspect Classifier
              </label>
              <div className="grid grid-cols-1 gap-1.5">
                {MODEL_ORDER.map((mId) => {
                  const m = results.models[mId];
                  const ece = m.metrics[activeCalibration].ece;
                  return (
                    <button
                      key={mId}
                      type="button"
                      onClick={() => setActiveModel(mId)}
                      className={`flex items-center justify-between px-3 py-2 text-xs rounded-md border transition-colors ${
                        activeModel === mId
                          ? 'bg-slate-900 text-white border-slate-900'
                          : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                      }`}
                    >
                      <span className="font-medium truncate">{m.modelName}</span>
                      <span
                        className={`font-mono tabular-nums text-[11px] shrink-0 ml-2 ${
                          activeModel === mId ? 'text-slate-300' : 'text-slate-500'
                        }`}
                      >
                        {(ece * 100).toFixed(1)}% ECE
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Dataset Sliders */}
            <div className="space-y-3.5 pt-3 border-t border-slate-100">
              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <label htmlFor="n-samples" className="font-medium text-slate-700">
                    Total Samples
                  </label>
                  <span className="font-mono tabular-nums text-slate-900">
                    {config.nSamples}
                  </span>
                </div>
                <input
                  id="n-samples"
                  type="range"
                  min={600}
                  max={3000}
                  step={200}
                  value={config.nSamples}
                  onChange={(e) =>
                    setConfig((p) => ({ ...p, nSamples: Number(e.target.value) }))
                  }
                  className="precision-slider w-full"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <label htmlFor="base-rate" className="font-medium text-slate-700">
                    Target Positive Base Rate
                  </label>
                  <span className="font-mono tabular-nums text-slate-900">
                    {(config.baseRate * 100).toFixed(0)}%
                  </span>
                </div>
                <input
                  id="base-rate"
                  type="range"
                  min={0.1}
                  max={0.5}
                  step={0.02}
                  value={config.baseRate}
                  onChange={(e) =>
                    setConfig((p) => ({ ...p, baseRate: Number(e.target.value) }))
                  }
                  className="precision-slider w-full"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <label htmlFor="feat-corr" className="font-medium text-slate-700">
                    Feature Collinearity (ρ)
                  </label>
                  <span className="font-mono tabular-nums text-slate-900">
                    {config.featureCorrelation.toFixed(2)}
                  </span>
                </div>
                <input
                  id="feat-corr"
                  type="range"
                  min={0}
                  max={0.85}
                  step={0.05}
                  value={config.featureCorrelation}
                  onChange={(e) =>
                    setConfig((p) => ({
                      ...p,
                      featureCorrelation: Number(e.target.value),
                    }))
                  }
                  className="precision-slider w-full"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <label htmlFor="noise-lvl" className="font-medium text-slate-700">
                    Outcome Noise (σ)
                  </label>
                  <span className="font-mono tabular-nums text-slate-900">
                    {config.noiseLevel.toFixed(2)}
                  </span>
                </div>
                <input
                  id="noise-lvl"
                  type="range"
                  min={0.15}
                  max={1.0}
                  step={0.05}
                  value={config.noiseLevel}
                  onChange={(e) =>
                    setConfig((p) => ({ ...p, noiseLevel: Number(e.target.value) }))
                  }
                  className="precision-slider w-full"
                />
              </div>
            </div>

            {/* Reliability Binning Controls */}
            <div className="space-y-3 pt-3 border-t border-slate-100">
              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <label htmlFor="n-bins" className="font-medium text-slate-700">
                    Reliability Bins (M)
                  </label>
                  <span className="font-mono tabular-nums text-slate-900">
                    {nBins}
                  </span>
                </div>
                <input
                  id="n-bins"
                  type="range"
                  min={5}
                  max={20}
                  step={1}
                  value={nBins}
                  onChange={(e) => setNBins(Number(e.target.value))}
                  className="precision-slider w-full"
                />
              </div>

              <div>
                <span className="block text-xs font-medium text-slate-700 mb-1.5">
                  Binning Strategy
                </span>
                <div className="grid grid-cols-2 gap-1 p-0.5 bg-slate-100 border border-slate-200 rounded-md">
                  <button
                    type="button"
                    onClick={() => setBinningStrategy('uniform')}
                    className={`py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                      binningStrategy === 'uniform'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Uniform Width
                  </button>
                  <button
                    type="button"
                    onClick={() => setBinningStrategy('quantile')}
                    className={`py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                      binningStrategy === 'quantile'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Equal-Freq
                  </button>
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={handleRetrainNewSeed}
              className="w-full py-2 px-4 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-md transition-colors"
            >
              Resample &amp; Retrain (Seed #{config.seed})
            </button>
          </aside>

          {/* Main Analytical Stage */}
          <div className="xl:col-span-9 space-y-6">
            {/* 4-Column Active Model KPI Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">
                  Expected Calibration Error
                </div>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                    {(activeMetrics.ece * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="mt-1 text-xs font-mono tabular-nums">
                  {activeCalibration === 'uncalibrated' ? (
                    <span className={getCalibrationStatus(activeMetrics.ece).className}>
                      {getCalibrationStatus(activeMetrics.ece).glyph}{' '}
                      {getCalibrationStatus(activeMetrics.ece).label}
                    </span>
                  ) : (
                    <span className={eceDelta <= 0 ? 'text-emerald-700' : 'text-rose-700'}>
                      {eceDelta <= 0 ? '↓ ' : '↑ '}
                      {(Math.abs(eceDelta) * 100).toFixed(2)}% vs. raw
                    </span>
                  )}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">Brier Score</div>
                <div className="mt-1">
                  <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                    {activeMetrics.brier.toFixed(4)}
                  </span>
                </div>
                <div className="mt-1 text-xs font-mono tabular-nums">
                  {activeCalibration === 'uncalibrated' ? (
                    <span className="text-slate-500">
                      Rel {activeMetrics.brierReliability.toFixed(4)}
                    </span>
                  ) : (
                    <span className={brierDelta <= 0 ? 'text-emerald-700' : 'text-rose-700'}>
                      {brierDelta <= 0 ? '↓ ' : '↑ '}
                      {Math.abs(brierDelta).toFixed(4)} vs. raw
                    </span>
                  )}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">Log Loss (NLL)</div>
                <div className="mt-1">
                  <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                    {activeMetrics.logLoss.toFixed(4)}
                  </span>
                </div>
                <div className="mt-1 text-xs font-mono tabular-nums">
                  {activeCalibration === 'uncalibrated' ? (
                    <span className="text-slate-500">
                      MCE {(activeMetrics.mce * 100).toFixed(1)}%
                    </span>
                  ) : (
                    <span className={logLossDelta <= 0 ? 'text-emerald-700' : 'text-rose-700'}>
                      {logLossDelta <= 0 ? '↓ ' : '↑ '}
                      {Math.abs(logLossDelta).toFixed(4)} vs. raw
                    </span>
                  )}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">ROC AUC (Rank Order)</div>
                <div className="mt-1">
                  <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                    {activeMetrics.rocAuc.toFixed(4)}
                  </span>
                </div>
                <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
                  Acc@0.5 {(activeMetrics.accuracyAt50 * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            {/* Full Model x Calibration Comparison Matrix */}
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-100 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Classifier &amp; Calibration Benchmark Matrix
                  </h2>
                  <p className="text-xs text-slate-500">
                    Click any row to inspect that classifier across all diagrams below.
                  </p>
                </div>
                <span className="text-[11px] font-mono tabular-nums text-slate-500">
                  Calibrated on {results.split.calibration.length} samples · Tested on{' '}
                  {results.split.test.length} samples
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="text-left font-medium px-4 py-2.5">Classifier</th>
                      <th className="text-left font-medium px-3 py-2.5">Calibration</th>
                      <th className="text-right font-medium px-3 py-2.5">ECE ↓</th>
                      <th className="text-right font-medium px-3 py-2.5">MCE ↓</th>
                      <th className="text-right font-medium px-3 py-2.5">Brier ↓</th>
                      <th className="text-right font-medium px-3 py-2.5">Log Loss ↓</th>
                      <th className="text-right font-medium px-3 py-2.5">ROC AUC ↑</th>
                      <th className="text-left font-medium px-4 py-2.5">State</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {MODEL_ORDER.map((mId) => {
                      const m = results.models[mId];
                      const isSelectedModel = mId === activeModel;
                      const methods: {
                        id: CalibrationMethod;
                        label: string;
                      }[] = [
                        { id: 'uncalibrated', label: 'Uncalibrated' },
                        { id: 'platt', label: 'Platt Scaling' },
                        { id: 'isotonic', label: 'Isotonic (PAVA)' },
                      ];

                      return methods.map((method, idx) => {
                        const met = m.metrics[method.id];
                        const status = getCalibrationStatus(met.ece);
                        const isActiveRow =
                          isSelectedModel && method.id === activeCalibration;

                        return (
                          <tr
                            key={`${mId}-${method.id}`}
                            onClick={() => {
                              setActiveModel(mId);
                              setActiveCalibration(method.id);
                            }}
                            className={`cursor-pointer transition-colors ${
                              isActiveRow
                                ? 'bg-blue-50/70'
                                : 'hover:bg-slate-50'
                            }`}
                          >
                            <td className="px-4 py-2 font-medium text-slate-900 whitespace-nowrap">
                              {idx === 0 ? m.modelName : ''}
                            </td>
                            <td className="px-3 py-2 whitespace-nowrap text-slate-700">
                              {method.label}
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums font-semibold text-slate-900">
                              {(met.ece * 100).toFixed(2)}%
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600">
                              {(met.mce * 100).toFixed(2)}%
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-800">
                              {met.brier.toFixed(4)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-800">
                              {met.logLoss.toFixed(4)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">
                              {met.rocAuc.toFixed(4)}
                            </td>
                            <td className={`px-4 py-2 whitespace-nowrap font-medium ${status.className}`}>
                              {status.glyph} {status.label}
                            </td>
                          </tr>
                        );
                      });
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Section: Reliability Diagram */}
            <section id="reliability">
              <ReliabilityChart
                results={results}
                activeModel={activeModel}
                activeCalibration={activeCalibration}
              />
            </section>

            {/* Section: Distributions & Calibration Mapping Curve */}
            <section id="distributions">
              <DistributionAndMappingChart
                results={results}
                activeModel={activeModel}
                activeCalibration={activeCalibration}
              />
            </section>

            {/* Section: Cost-Sensitive Decision Threshold Simulator */}
            <section id="simulator">
              <DecisionSimulator
                results={results}
                domain={config.domain}
                activeModel={activeModel}
                activeCalibration={activeCalibration}
              />
            </section>

            {/* Section: Analytical Report */}
            <CalibrationReport
              results={results}
              activeModel={activeModel}
              nBins={nBins}
              onExportMarkdown={handleExportReport}
            />
          </div>
        </div>
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-[1440px] mx-auto px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>CalibraLab · Interactive Probability Calibration &amp; Risk Assessment</span>
          <span className="font-mono tabular-nums">
            Logistic Regression · Random Forest · Gaussian Naive Bayes · Platt Scaling · PAVA Isotonic
          </span>
        </div>
      </footer>
    </div>
  );
}
