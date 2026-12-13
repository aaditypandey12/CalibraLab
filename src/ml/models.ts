import { DataPoint } from './types';

function clampProb(p: number): number {
  return Math.min(1 - 1e-6, Math.max(1e-6, p));
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

// ============================================================================
// 1. L2-Regularized Logistic Regression (Standardized Features + Adam)
// ============================================================================

export interface LogisticModel {
  means: number[];
  stds: number[];
  weights: number[];
  bias: number;
}

export function trainLogisticRegression(train: DataPoint[], l2 = 0.01): LogisticModel {
  const n = train.length;
  const d = train[0].features.length;

  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(0);

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      means[j] += train[i].features[j];
    }
  }
  for (let j = 0; j < d; j++) {
    means[j] /= n;
  }

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const diff = train[i].features[j] - means[j];
      stds[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    stds[j] = Math.max(1e-6, Math.sqrt(stds[j] / n));
  }

  const Xstd = train.map((pt) => pt.features.map((v, j) => (v - means[j]) / stds[j]));
  const y = train.map((pt) => pt.label);

  const weights = new Array(d).fill(0);
  let bias = 0;

  // Adam optimizer
  const mW = new Array(d).fill(0);
  const vW = new Array(d).fill(0);
  let mB = 0;
  let vB = 0;
  const lr = 0.08;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const epochs = 180;

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const row = Xstd[i];
      for (let j = 0; j < d; j++) {
        z += weights[j] * row[j];
      }
      const pred = sigmoid(z);
      const err = pred - y[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * row[j];
      }
    }

    gradB /= n;
    for (let j = 0; j < d; j++) {
      gradW[j] = gradW[j] / n + l2 * weights[j];
      mW[j] = beta1 * mW[j] + (1 - beta1) * gradW[j];
      vW[j] = beta2 * vW[j] + (1 - beta2) * gradW[j] * gradW[j];
      const mHat = mW[j] / (1 - Math.pow(beta1, epoch));
      const vHat = vW[j] / (1 - Math.pow(beta2, epoch));
      weights[j] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }

    mB = beta1 * mB + (1 - beta1) * gradB;
    vB = beta2 * vB + (1 - beta2) * gradB * gradB;
    const mBHat = mB / (1 - Math.pow(beta1, epoch));
    const vBHat = vB / (1 - Math.pow(beta2, epoch));
    bias -= (lr * mBHat) / (Math.sqrt(vBHat) + eps);
  }

  return { means, stds, weights, bias };
}

export function predictLogisticRegression(model: LogisticModel, data: DataPoint[]): number[] {
  return data.map((pt) => {
    let z = model.bias;
    for (let j = 0; j < pt.features.length; j++) {
      const xStd = (pt.features[j] - model.means[j]) / model.stds[j];
      z += model.weights[j] * xStd;
    }
    return clampProb(sigmoid(z));
  });
}

// ============================================================================
// 2. Random Forest Classifier (Bagged CART Trees with Gini Impurity)
// ============================================================================

interface TreeNode {
  isLeaf: boolean;
  prob: number;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

export interface RandomForestModel {
  trees: TreeNode[];
}

function createTreeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function giniImpurity(pos: number, total: number): number {
  if (total === 0) return 0;
  const p = pos / total;
  return 2 * p * (1 - p);
}

function buildCartTree(
  samples: DataPoint[],
  depth: number,
  maxDepth: number,
  minLeafSize: number,
  maxFeatures: number,
  rng: () => number
): TreeNode {
  const total = samples.length;
  let pos = 0;
  for (let i = 0; i < total; i++) pos += samples[i].label;

  // Laplace-smoothed leaf probability
  const leafProb = (pos + 1) / (total + 2);

  if (depth >= maxDepth || total < minLeafSize * 2 || pos === 0 || pos === total) {
    return { isLeaf: true, prob: leafProb };
  }

  const d = samples[0].features.length;
  const candidateFeatures: number[] = [];
  const indices = Array.from({ length: d }, (_, i) => i);
  for (let i = 0; i < maxFeatures && indices.length > 0; i++) {
    const pick = Math.floor(rng() * indices.length);
    candidateFeatures.push(indices[pick]);
    indices.splice(pick, 1);
  }

  const parentGini = giniImpurity(pos, total);
  let bestGain = 0.0005;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const fIdx of candidateFeatures) {
    // Evaluate quantile candidate thresholds for fast, accurate splits
    const vals = samples.map((s) => ({ v: s.features[fIdx], y: s.label }));
    vals.sort((a, b) => a.v - b.v);

    const step = Math.max(1, Math.floor(vals.length / 18));
    let leftPos = 0;
    let leftCount = 0;

    for (let i = 0; i < vals.length - 1; i++) {
      leftCount++;
      leftPos += vals[i].y;

      if (i % step !== 0 && i !== vals.length - 2) continue;
      if (vals[i].v === vals[i + 1].v) continue;

      const rightCount = total - leftCount;
      if (leftCount < minLeafSize || rightCount < minLeafSize) continue;

      const rightPos = pos - leftPos;
      const weightedGini =
        (leftCount / total) * giniImpurity(leftPos, leftCount) +
        (rightCount / total) * giniImpurity(rightPos, rightCount);
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = 0.5 * (vals[i].v + vals[i + 1].v);
      }
    }
  }

  if (bestFeature === -1) {
    return { isLeaf: true, prob: leafProb };
  }

  const leftSamples: DataPoint[] = [];
  const rightSamples: DataPoint[] = [];
  for (let i = 0; i < total; i++) {
    if (samples[i].features[bestFeature] <= bestThreshold) {
      leftSamples.push(samples[i]);
    } else {
      rightSamples.push(samples[i]);
    }
  }

  if (leftSamples.length < minLeafSize || rightSamples.length < minLeafSize) {
    return { isLeaf: true, prob: leafProb };
  }

  return {
    isLeaf: false,
    prob: leafProb,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildCartTree(leftSamples, depth + 1, maxDepth, minLeafSize, maxFeatures, rng),
    right: buildCartTree(rightSamples, depth + 1, maxDepth, minLeafSize, maxFeatures, rng),
  };
}

function predictTree(node: TreeNode, features: number[]): number {
  let curr = node;
  while (!curr.isLeaf && curr.featureIndex !== undefined && curr.threshold !== undefined) {
    curr = features[curr.featureIndex] <= curr.threshold ? curr.left! : curr.right!;
  }
  return curr.prob;
}

export function trainRandomForest(train: DataPoint[], nTrees = 28, seed = 42): RandomForestModel {
  const rng = createTreeRng(seed + 1337);
  const n = train.length;
  const d = train[0].features.length;
  const maxFeatures = Math.max(2, Math.floor(Math.sqrt(d)));
  const trees: TreeNode[] = [];

  for (let t = 0; t < nTrees; t++) {
    const bootstrap: DataPoint[] = new Array(n);
    for (let i = 0; i < n; i++) {
      bootstrap[i] = train[Math.floor(rng() * n)];
    }
    trees.push(buildCartTree(bootstrap, 0, 5, 8, maxFeatures, rng));
  }

  return { trees };
}

export function predictRandomForest(model: RandomForestModel, data: DataPoint[]): number[] {
  const nTrees = model.trees.length;
  return data.map((pt) => {
    let sum = 0;
    for (let t = 0; t < nTrees; t++) {
      sum += predictTree(model.trees[t], pt.features);
    }
    return clampProb(sum / nTrees);
  });
}

// ============================================================================
// 3. Gaussian Naive Bayes (Exhibits Classic Overconfidence on Correlated Data)
// ============================================================================

export interface GaussianNaiveBayesModel {
  logPrior0: number;
  logPrior1: number;
  mean0: number[];
  var0: number[];
  mean1: number[];
  var1: number[];
}

export function trainGaussianNaiveBayes(train: DataPoint[]): GaussianNaiveBayesModel {
  const d = train[0].features.length;
  const class0 = train.filter((p) => p.label === 0);
  const class1 = train.filter((p) => p.label === 1);

  const prior1 = Math.min(0.99, Math.max(0.01, class1.length / train.length));
  const prior0 = 1 - prior1;

  const computeStats = (pts: DataPoint[]) => {
    const means = new Array(d).fill(0);
    const vars = new Array(d).fill(0);
    const n = Math.max(1, pts.length);

    for (let i = 0; i < pts.length; i++) {
      for (let j = 0; j < d; j++) {
        means[j] += pts[i].features[j];
      }
    }
    for (let j = 0; j < d; j++) means[j] /= n;

    for (let i = 0; i < pts.length; i++) {
      for (let j = 0; j < d; j++) {
        const diff = pts[i].features[j] - means[j];
        vars[j] += diff * diff;
      }
    }
    for (let j = 0; j < d; j++) {
      vars[j] = Math.max(1e-3, vars[j] / n);
    }

    return { means, vars };
  };

  const s0 = computeStats(class0);
  const s1 = computeStats(class1);

  return {
    logPrior0: Math.log(prior0),
    logPrior1: Math.log(prior1),
    mean0: s0.means,
    var0: s0.vars,
    mean1: s1.means,
    var1: s1.vars,
  };
}

export function predictGaussianNaiveBayes(model: GaussianNaiveBayesModel, data: DataPoint[]): number[] {
  return data.map((pt) => {
    let ll0 = model.logPrior0;
    let ll1 = model.logPrior1;
    for (let j = 0; j < pt.features.length; j++) {
      const x = pt.features[j];
      ll0 += -0.5 * (Math.log(2 * Math.PI * model.var0[j]) + ((x - model.mean0[j]) ** 2) / model.var0[j]);
      ll1 += -0.5 * (Math.log(2 * Math.PI * model.var1[j]) + ((x - model.mean1[j]) ** 2) / model.var1[j]);
    }
    // Posterior P(y=1|x) = 1 / (1 + exp(ll0 - ll1))
    const diff = ll1 - ll0;
    return clampProb(sigmoid(diff));
  });
}
