import { DataPoint, DatasetConfig, DatasetSplit, DomainId } from './types';

interface DomainMeta {
  name: string;
  positiveLabel: string;
  negativeLabel: string;
  featureNames: string[];
  weights: number[];
  nonlinearWeight: number;
  defaultBaseRate: number;
}

export const DOMAIN_META: Record<DomainId, DomainMeta> = {
  clinical: {
    name: 'Clinical Disease Screening',
    positiveLabel: 'Condition Positive',
    negativeLabel: 'Condition Negative',
    featureNames: [
      'Biomarker Index',
      'Inflammation Score',
      'Metabolic Ratio',
      'Vascular Resistance',
      'Age-Adjusted Risk',
      'Lipid Profile Delta',
    ],
    weights: [1.15, 0.95, 0.72, -0.68, 0.88, 0.54],
    nonlinearWeight: 0.55,
    defaultBaseRate: 0.28,
  },
  fraud: {
    name: 'Transaction Fraud Detection',
    positiveLabel: 'Fraudulent Tx',
    negativeLabel: 'Legitimate Tx',
    featureNames: [
      'Velocity Z-Score',
      'Amount Deviation',
      'Geo-Distance Jump',
      'Merchant Entropy',
      'Device Trust Index',
      'Session Anomaly',
    ],
    weights: [1.28, 1.05, 0.92, 0.64, -1.08, 0.76],
    nonlinearWeight: 0.68,
    defaultBaseRate: 0.18,
  },
  churn: {
    name: 'Enterprise Customer Churn',
    positiveLabel: 'Churned Account',
    negativeLabel: 'Retained Account',
    featureNames: [
      'Usage Decay (30d)',
      'Support Friction',
      'Seat Utilization',
      'Billing Latency',
      'Tenure Stability',
      'NPS Sentiment Shift',
    ],
    weights: [1.18, 0.89, -0.96, 0.71, -0.84, -0.62],
    nonlinearWeight: 0.48,
    defaultBaseRate: 0.32,
  },
};

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleStandardNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function logit(p: number): number {
  const clipped = Math.min(1 - 1e-7, Math.max(1e-7, p));
  return Math.log(clipped / (1 - clipped));
}

export function generateDatasetSplit(config: DatasetConfig): DatasetSplit {
  const meta = DOMAIN_META[config.domain];
  const rng = createRng(config.seed);
  const nFeatures = meta.featureNames.length;
  const corr = Math.min(0.9, Math.max(0, config.featureCorrelation));
  const noiseScale = Math.max(0.05, config.noiseLevel);

  // First pass: generate correlated latent features and unshifted log-odds
  const rawSamples: { features: number[]; rawLogit: number }[] = [];

  for (let i = 0; i < config.nSamples; i++) {
    // Shared latent factor induces realistic collinearity across features
    const latentCommon = sampleStandardNormal(rng);
    const latentSecond = sampleStandardNormal(rng);
    const features: number[] = [];

    for (let j = 0; j < nFeatures; j++) {
      const ind = sampleStandardNormal(rng);
      const factor = j % 2 === 0 ? latentCommon : 0.7 * latentCommon + 0.714 * latentSecond;
      const val = Math.sqrt(corr) * factor + Math.sqrt(1 - corr) * ind;
      features.push(Number(val.toFixed(4)));
    }

    // Linear + non-linear interaction + noise terms
    let linearTerm = 0;
    for (let j = 0; j < nFeatures; j++) {
      linearTerm += meta.weights[j] * features[j];
    }

    const interactionTerm =
      meta.nonlinearWeight *
      (0.6 * features[0] * features[1] +
        0.4 * Math.tanh(features[2] * features[4]) -
        0.35 * (features[0] * features[0] - 1));

    const labelNoise = sampleStandardNormal(rng) * (0.45 * noiseScale);
    const rawLogit = linearTerm + interactionTerm + labelNoise;
    rawSamples.push({ features, rawLogit });
  }

  // Calibrate intercept via binary search so realized prevalence matches target baseRate
  let low = -8;
  let high = 8;
  for (let iter = 0; iter < 32; iter++) {
    const mid = 0.5 * (low + high);
    let meanProb = 0;
    for (let i = 0; i < rawSamples.length; i++) {
      meanProb += sigmoid(rawSamples[i].rawLogit + mid);
    }
    meanProb /= rawSamples.length;
    if (meanProb < config.baseRate) {
      low = mid;
    } else {
      high = mid;
    }
  }
  const intercept = 0.5 * (low + high);

  const points: DataPoint[] = rawSamples.map((s, idx) => {
    const trueProb = sigmoid(s.rawLogit + intercept);
    const label: 0 | 1 = rng() < trueProb ? 1 : 0;
    return {
      id: idx + 1,
      features: s.features,
      label,
      trueProb,
    };
  });

  // Deterministic Fisher-Yates shuffle before 50 / 25 / 25 split
  for (let i = points.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = points[i];
    points[i] = points[j];
    points[j] = tmp;
  }

  const trainEnd = Math.floor(points.length * 0.5);
  const calEnd = Math.floor(points.length * 0.75);

  return {
    domainName: meta.name,
    positiveLabel: meta.positiveLabel,
    negativeLabel: meta.negativeLabel,
    featureNames: meta.featureNames,
    train: points.slice(0, trainEnd),
    calibration: points.slice(trainEnd, calEnd),
    test: points.slice(calEnd),
  };
}

export { logit, sigmoid };
