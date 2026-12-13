import {
  BinningStrategy,
  CalibrationMetrics,
  DistributionBin,
  IsotonicBlock,
  MappingPoint,
  PlattParams,
  ReliabilityBin,
} from './types';

function clampProb(p: number): number {
  return Math.min(1 - 1e-6, Math.max(1e-6, p));
}

function logit(p: number): number {
  const c = clampProb(p);
  return Math.log(c / (1 - c));
}

// ============================================================================
// 1. Platt Scaling (Lin, Lin & Weng 2007 stabilized Newton-Raphson)
//    P(y = 1 | f) = 1 / (1 + exp(A * f + B)), where f = logit(raw_prob)
// ============================================================================

export function fitPlattScaling(rawProbs: number[], labels: (0 | 1)[]): PlattParams {
  const n = rawProbs.length;
  const deci = rawProbs.map((p) => logit(p));

  let prior1 = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] === 1) prior1++;
  }
  const prior0 = n - prior1;

  const hiTarget = (prior1 + 1) / (prior1 + 2);
  const loTarget = 1 / (prior0 + 2);
  const t = labels.map((y) => (y === 1 ? hiTarget : loTarget));

  let A = 0.0;
  let B = Math.log((prior0 + 1) / (prior1 + 1));
  const maxIter = 100;
  const minStep = 1e-10;
  const sigma = 1e-12;

  let fval = 0;
  for (let i = 0; i < n; i++) {
    const fApB = deci[i] * A + B;
    if (fApB >= 0) {
      fval += t[i] * fApB + Math.log(1 + Math.exp(-fApB));
    } else {
      fval += (t[i] - 1) * fApB + Math.log(1 + Math.exp(fApB));
    }
  }

  for (let it = 0; it < maxIter; it++) {
    let h11 = sigma;
    let h22 = sigma;
    let h21 = 0;
    let g1 = 0;
    let g2 = 0;

    for (let i = 0; i < n; i++) {
      const fApB = deci[i] * A + B;
      let p: number;
      let q: number;
      if (fApB >= 0) {
        p = Math.exp(-fApB) / (1 + Math.exp(-fApB));
        q = 1 / (1 + Math.exp(-fApB));
      } else {
        p = 1 / (1 + Math.exp(fApB));
        q = Math.exp(fApB) / (1 + Math.exp(fApB));
      }
      const d2 = p * q;
      h11 += deci[i] * deci[i] * d2;
      h22 += d2;
      h21 += deci[i] * d2;
      const d1 = t[i] - p;
      g1 += deci[i] * d1;
      g2 += d1;
    }

    if (Math.abs(g1) < 1e-5 && Math.abs(g2) < 1e-5) break;

    const det = h11 * h22 - h21 * h21;
    const dA = -(h22 * g1 - h21 * g2) / det;
    const dB = -(-h21 * g1 + h11 * g2) / det;
    const gd = g1 * dA + g2 * dB;

    let stepsize = 1;
    while (stepsize >= minStep) {
      const newA = A + stepsize * dA;
      const newB = B + stepsize * dB;
      let newf = 0;

      for (let i = 0; i < n; i++) {
        const fApB = deci[i] * newA + newB;
        if (fApB >= 0) {
          newf += t[i] * fApB + Math.log(1 + Math.exp(-fApB));
        } else {
          newf += (t[i] - 1) * fApB + Math.log(1 + Math.exp(fApB));
        }
      }

      if (newf < fval + 0.0001 * stepsize * gd) {
        A = newA;
        B = newB;
        fval = newf;
        break;
      }
      stepsize /= 2;
    }

    if (stepsize < minStep) break;
  }

  return { a: A, b: B };
}

export function applyPlattSingle(rawProb: number, params: PlattParams): number {
  const f = logit(rawProb);
  const fApB = f * params.a + params.b;
  let calibrated: number;
  if (fApB >= 0) {
    calibrated = Math.exp(-fApB) / (1 + Math.exp(-fApB));
  } else {
    calibrated = 1 / (1 + Math.exp(fApB));
  }
  return clampProb(calibrated);
}

export function applyPlattScaling(rawProbs: number[], params: PlattParams): number[] {
  return rawProbs.map((p) => applyPlattSingle(p, params));
}

// ============================================================================
// 2. Isotonic Regression via Pool Adjacent Violators Algorithm (PAVA)
// ============================================================================

export function fitIsotonicRegression(rawProbs: number[], labels: (0 | 1)[]): IsotonicBlock[] {
  // Sort by raw probability ascending, aggregate identical probabilities first
  const pairs = rawProbs.map((x, idx) => ({ x, y: labels[idx] as number }));
  pairs.sort((a, b) => a.x - b.x);

  const blocks: IsotonicBlock[] = [];
  for (let i = 0; i < pairs.length; i++) {
    const p = pairs[i];
    const last = blocks[blocks.length - 1];
    if (last && Math.abs(last.xMax - p.x) < 1e-9) {
      const newW = last.weight + 1;
      last.y = (last.y * last.weight + p.y) / newW;
      last.weight = newW;
    } else {
      blocks.push({
        xMin: p.x,
        xMax: p.x,
        xMid: p.x,
        y: p.y,
        weight: 1,
      });
    }
  }

  // PAVA stack: enforce non-decreasing y across blocks
  const stack: IsotonicBlock[] = [];
  for (const blk of blocks) {
    stack.push({ ...blk });
    while (stack.length >= 2) {
      const top = stack[stack.length - 1];
      const prev = stack[stack.length - 2];
      if (prev.y > top.y) {
        const mergedWeight = prev.weight + top.weight;
        const mergedY = (prev.y * prev.weight + top.y * top.weight) / mergedWeight;
        stack[stack.length - 2] = {
          xMin: prev.xMin,
          xMax: top.xMax,
          xMid: 0.5 * (prev.xMin + top.xMax),
          y: mergedY,
          weight: mergedWeight,
        };
        stack.pop();
      } else {
        break;
      }
    }
  }

  for (const blk of stack) {
    blk.xMid = 0.5 * (blk.xMin + blk.xMax);
  }

  return stack;
}

export function applyIsotonicSingle(rawProb: number, blocks: IsotonicBlock[]): number {
  if (blocks.length === 0) return clampProb(rawProb);
  if (rawProb <= blocks[0].xMid) return clampProb(blocks[0].y);
  if (rawProb >= blocks[blocks.length - 1].xMid) return clampProb(blocks[blocks.length - 1].y);

  // Binary search across block midpoints for piecewise linear interpolation
  let lo = 0;
  let hi = blocks.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (blocks[mid].xMid <= rawProb) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const b0 = blocks[lo];
  const b1 = blocks[hi];
  const span = b1.xMid - b0.xMid;
  if (span < 1e-9) return clampProb(0.5 * (b0.y + b1.y));

  const t = (rawProb - b0.xMid) / span;
  return clampProb(b0.y + t * (b1.y - b0.y));
}

export function applyIsotonicRegression(rawProbs: number[], blocks: IsotonicBlock[]): number[] {
  return rawProbs.map((p) => applyIsotonicSingle(p, blocks));
}

// ============================================================================
// 3. Mapping Curve Generator (for visualizing raw -> calibrated transform)
// ============================================================================

export function buildMappingCurve(plattParams: PlattParams, isotonicBlocks: IsotonicBlock[]): MappingPoint[] {
  const points: MappingPoint[] = [];
  const steps = 60;
  for (let i = 0; i <= steps; i++) {
    const raw = Math.min(0.995, Math.max(0.005, i / steps));
    points.push({
      raw,
      platt: applyPlattSingle(raw, plattParams),
      isotonic: applyIsotonicSingle(raw, isotonicBlocks),
    });
  }
  return points;
}

// ============================================================================
// 4. Calibration & Discrimination Evaluation Metrics
// ============================================================================

function computeRocAuc(probs: number[], labels: (0 | 1)[]): number {
  const pairs = probs.map((p, i) => ({ p, y: labels[i] }));
  pairs.sort((a, b) => b.p - a.p);

  const totalPos = labels.reduce<number>((acc, y) => acc + y, 0);
  const totalNeg = labels.length - totalPos;
  if (totalPos === 0 || totalNeg === 0) return 0.5;

  let tp = 0;
  let fp = 0;
  let prevTp = 0;
  let prevFp = 0;
  let auc = 0;

  let i = 0;
  while (i < pairs.length) {
    const score = pairs[i].p;
    while (i < pairs.length && pairs[i].p === score) {
      if (pairs[i].y === 1) tp++;
      else fp++;
      i++;
    }
    const tpr = tp / totalPos;
    const fpr = fp / totalNeg;
    const prevTpr = prevTp / totalPos;
    const prevFpr = prevFp / totalNeg;
    auc += 0.5 * (fpr - prevFpr) * (tpr + prevTpr);
    prevTp = tp;
    prevFp = fp;
  }

  return auc;
}

export function evaluateCalibration(
  probs: number[],
  labels: (0 | 1)[],
  nBins: number,
  strategy: BinningStrategy
): CalibrationMetrics {
  const n = probs.length;
  const baseRate = labels.reduce<number>((a, b) => a + b, 0) / n;
  const meanPred = probs.reduce((a, b) => a + b, 0) / n;

  // Brier Score, Log Loss, Accuracy @ 0.50
  let brier = 0;
  let logLoss = 0;
  let correct = 0;
  for (let i = 0; i < n; i++) {
    const p = clampProb(probs[i]);
    const y = labels[i];
    brier += (p - y) ** 2;
    logLoss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    if ((p >= 0.5 ? 1 : 0) === y) correct++;
  }
  brier /= n;
  logLoss /= n;
  const accuracyAt50 = correct / n;

  // Reliability Diagram Binning
  const bins: ReliabilityBin[] = [];

  if (strategy === 'uniform') {
    const width = 1 / nBins;
    for (let m = 0; m < nBins; m++) {
      const lower = m * width;
      const upper = (m + 1) * width;
      let count = 0;
      let posCount = 0;
      let sumPred = 0;

      for (let i = 0; i < n; i++) {
        const p = probs[i];
        const inBin = m === nBins - 1 ? p >= lower && p <= upper : p >= lower && p < upper;
        if (inBin) {
          count++;
          posCount += labels[i];
          sumPred += p;
        }
      }

      const avgPred = count > 0 ? sumPred / count : 0.5 * (lower + upper);
      const empFreq = count > 0 ? posCount / count : 0;
      const gap = count > 0 ? Math.abs(empFreq - avgPred) : 0;

      bins.push({
        index: m,
        lower,
        upper,
        midpoint: 0.5 * (lower + upper),
        count,
        posCount,
        negCount: count - posCount,
        avgPred,
        empFreq,
        gap,
      });
    }
  } else {
    // Equal-Frequency (Quantile) Binning
    const sorted = probs
      .map((p, idx) => ({ p, y: labels[idx] }))
      .sort((a, b) => a.p - b.p);

    for (let m = 0; m < nBins; m++) {
      const start = Math.floor((m * n) / nBins);
      const end = Math.floor(((m + 1) * n) / nBins);
      const slice = sorted.slice(start, end);
      const count = slice.length;
      const posCount = slice.reduce((acc, s) => acc + s.y, 0);
      const sumPred = slice.reduce((acc, s) => acc + s.p, 0);
      const lower = count > 0 ? slice[0].p : 0;
      const upper = count > 0 ? slice[count - 1].p : 0;
      const avgPred = count > 0 ? sumPred / count : 0.5 * (lower + upper);
      const empFreq = count > 0 ? posCount / count : 0;

      bins.push({
        index: m,
        lower,
        upper,
        midpoint: avgPred,
        count,
        posCount,
        negCount: count - posCount,
        avgPred,
        empFreq,
        gap: count > 0 ? Math.abs(empFreq - avgPred) : 0,
      });
    }
  }

  // ECE, MCE, Murphy Brier Decomposition (Reliability - Resolution + Uncertainty)
  let ece = 0;
  let mce = 0;
  let brierReliability = 0;
  let brierResolution = 0;

  for (const bin of bins) {
    if (bin.count === 0) continue;
    const weight = bin.count / n;
    ece += weight * bin.gap;
    if (bin.gap > mce) mce = bin.gap;
    brierReliability += weight * (bin.avgPred - bin.empFreq) ** 2;
    brierResolution += weight * (bin.empFreq - baseRate) ** 2;
  }

  const brierUncertainty = baseRate * (1 - baseRate);

  // Probability Distribution Histogram (always 12 uniform bins on [0, 1])
  const histBinsCount = 12;
  const histogram: DistributionBin[] = [];
  for (let b = 0; b < histBinsCount; b++) {
    const lower = b / histBinsCount;
    const upper = (b + 1) / histBinsCount;
    let totalCount = 0;
    let posCount = 0;
    for (let i = 0; i < n; i++) {
      const p = probs[i];
      const inBin = b === histBinsCount - 1 ? p >= lower && p <= upper : p >= lower && p < upper;
      if (inBin) {
        totalCount++;
        posCount += labels[i];
      }
    }
    histogram.push({
      lower,
      upper,
      midpoint: 0.5 * (lower + upper),
      totalCount,
      posCount,
      negCount: totalCount - posCount,
    });
  }

  return {
    ece,
    mce,
    brier,
    brierReliability,
    brierResolution,
    brierUncertainty,
    logLoss,
    rocAuc: computeRocAuc(probs, labels),
    accuracyAt50,
    meanPred,
    baseRate,
    bins,
    histogram,
  };
}
