import {
  applyIsotonicRegression,
  applyPlattScaling,
  buildMappingCurve,
  evaluateCalibration,
  fitIsotonicRegression,
  fitPlattScaling,
} from './calibration';
import { generateDatasetSplit } from './datasets';
import {
  predictGaussianNaiveBayes,
  predictLogisticRegression,
  predictRandomForest,
  trainGaussianNaiveBayes,
  trainLogisticRegression,
  trainRandomForest,
} from './models';
import {
  BinningStrategy,
  DatasetConfig,
  ExperimentResults,
  ModelCalibrationResult,
  ModelId,
} from './types';

export function runCalibrationExperiment(
  config: DatasetConfig,
  nBins: number,
  binningStrategy: BinningStrategy
): ExperimentResults {
  const tStart = performance.now();
  const split = generateDatasetSplit(config);

  const calLabels = split.calibration.map((d) => d.label);
  const testLabels = split.test.map((d) => d.label);

  const buildModelResult = (
    modelId: ModelId,
    modelName: string,
    shortName: string,
    description: string,
    trainAndPredict: () => { calProbs: number[]; testProbs: number[] }
  ): ModelCalibrationResult => {
    const mStart = performance.now();
    const { calProbs, testProbs } = trainAndPredict();
    const trainTimeMs = performance.now() - mStart;

    const plattParams = fitPlattScaling(calProbs, calLabels);
    const isotonicBlocks = fitIsotonicRegression(calProbs, calLabels);

    const plattProbs = applyPlattScaling(testProbs, plattParams);
    const isotonicProbs = applyIsotonicRegression(testProbs, isotonicBlocks);
    const mappingCurve = buildMappingCurve(plattParams, isotonicBlocks);

    return {
      modelId,
      modelName,
      shortName,
      description,
      trainTimeMs,
      rawProbs: testProbs,
      plattProbs,
      isotonicProbs,
      plattParams,
      isotonicBlocks,
      mappingCurve,
      metrics: {
        uncalibrated: evaluateCalibration(testProbs, testLabels, nBins, binningStrategy),
        platt: evaluateCalibration(plattProbs, testLabels, nBins, binningStrategy),
        isotonic: evaluateCalibration(isotonicProbs, testLabels, nBins, binningStrategy),
      },
    };
  };

  const logistic = buildModelResult(
    'logistic',
    'Logistic Regression',
    'LogReg',
    'L2-regularized linear log-odds classifier trained via Adam optimization on standardized features.',
    () => {
      const m = trainLogisticRegression(split.train, 0.015);
      return {
        calProbs: predictLogisticRegression(m, split.calibration),
        testProbs: predictLogisticRegression(m, split.test),
      };
    }
  );

  const random_forest = buildModelResult(
    'random_forest',
    'Random Forest (28 Trees)',
    'Random Forest',
    'Bagged ensemble of Gini-split CART decision trees with bootstrap sampling and feature subsampling.',
    () => {
      const m = trainRandomForest(split.train, 28, config.seed);
      return {
        calProbs: predictRandomForest(m, split.calibration),
        testProbs: predictRandomForest(m, split.test),
      };
    }
  );

  const naive_bayes = buildModelResult(
    'naive_bayes',
    'Gaussian Naive Bayes',
    'Naive Bayes',
    'Generative Bayes classifier assuming conditional independence across Gaussian feature likelihoods.',
    () => {
      const m = trainGaussianNaiveBayes(split.train);
      return {
        calProbs: predictGaussianNaiveBayes(m, split.calibration),
        testProbs: predictGaussianNaiveBayes(m, split.test),
      };
    }
  );

  const totalRuntimeMs = performance.now() - tStart;

  return {
    split,
    models: {
      logistic,
      random_forest,
      naive_bayes,
    },
    totalRuntimeMs,
  };
}

export function recomputeBinningMetrics(
  results: ExperimentResults,
  nBins: number,
  binningStrategy: BinningStrategy
): ExperimentResults {
  const testLabels = results.split.test.map((d) => d.label);
  const updatedModels = { ...results.models };

  (Object.keys(updatedModels) as ModelId[]).forEach((id) => {
    const model = updatedModels[id];
    updatedModels[id] = {
      ...model,
      metrics: {
        uncalibrated: evaluateCalibration(model.rawProbs, testLabels, nBins, binningStrategy),
        platt: evaluateCalibration(model.plattProbs, testLabels, nBins, binningStrategy),
        isotonic: evaluateCalibration(model.isotonicProbs, testLabels, nBins, binningStrategy),
      },
    };
  });

  return {
    ...results,
    models: updatedModels,
  };
}
