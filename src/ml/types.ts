export type DomainId = 'clinical' | 'fraud' | 'churn';

export type ModelId = 'logistic' | 'random_forest' | 'naive_bayes';

export type CalibrationMethod = 'uncalibrated' | 'platt' | 'isotonic';

export type BinningStrategy = 'uniform' | 'quantile';

export interface DatasetConfig {
  domain: DomainId;
  nSamples: number;
  baseRate: number;
  noiseLevel: number;
  featureCorrelation: number;
  seed: number;
}

export interface DataPoint {
  id: number;
  features: number[];
  label: 0 | 1;
  trueProb: number;
}

export interface DatasetSplit {
  domainName: string;
  positiveLabel: string;
  negativeLabel: string;
  featureNames: string[];
  train: DataPoint[];
  calibration: DataPoint[];
  test: DataPoint[];
}

export interface ReliabilityBin {
  index: number;
  lower: number;
  upper: number;
  midpoint: number;
  count: number;
  posCount: number;
  negCount: number;
  avgPred: number;
  empFreq: number;
  gap: number;
}

export interface DistributionBin {
  lower: number;
  upper: number;
  midpoint: number;
  totalCount: number;
  posCount: number;
  negCount: number;
}

export interface CalibrationMetrics {
  ece: number;
  mce: number;
  brier: number;
  brierReliability: number;
  brierResolution: number;
  brierUncertainty: number;
  logLoss: number;
  rocAuc: number;
  accuracyAt50: number;
  meanPred: number;
  baseRate: number;
  bins: ReliabilityBin[];
  histogram: DistributionBin[];
}

export interface PlattParams {
  a: number;
  b: number;
}

export interface IsotonicBlock {
  xMin: number;
  xMax: number;
  xMid: number;
  y: number;
  weight: number;
}

export interface MappingPoint {
  raw: number;
  platt: number;
  isotonic: number;
}

export interface ModelCalibrationResult {
  modelId: ModelId;
  modelName: string;
  shortName: string;
  description: string;
  trainTimeMs: number;
  rawProbs: number[];
  plattProbs: number[];
  isotonicProbs: number[];
  plattParams: PlattParams;
  isotonicBlocks: IsotonicBlock[];
  mappingCurve: MappingPoint[];
  metrics: {
    uncalibrated: CalibrationMetrics;
    platt: CalibrationMetrics;
    isotonic: CalibrationMetrics;
  };
}

export interface ExperimentResults {
  split: DatasetSplit;
  models: Record<ModelId, ModelCalibrationResult>;
  totalRuntimeMs: number;
}
