import { ALGORITHMS, trainModel } from './algorithms';
import { isMissingValue, parseNumericValue } from './csvProcessor';
import { runDiagnosticsEngine } from './diagnostics';
import { computeClassificationMetrics, computeRegressionMetrics } from './metrics';
import {
  createKFoldSplits,
  detectLeakageSuspects,
  extractValidRowIndices,
  LeakageFreePreprocessor,
  splitTrainTest,
} from './preprocessing';
import type {
  AlgorithmId,
  EvaluationRun,
  FeatureImportanceEntry,
  ModelEvaluationResult,
  ParsedDataset,
  SamplePrediction,
  TaskType,
  ValidationConfig,
} from './types';

function aggregateFeatureImportances(
  rawImportances: number[],
  sourceFeatureMap: string[]
): FeatureImportanceEntry[] {
  const agg = new Map<string, number>();
  for (let j = 0; j < rawImportances.length; j++) {
    const col = sourceFeatureMap[j];
    if (!col) continue;
    agg.set(col, (agg.get(col) || 0) + Math.max(0, rawImportances[j]));
  }
  const total = Array.from(agg.values()).reduce((a, b) => a + b, 0);
  if (total <= 1e-12) return [];

  return Array.from(agg.entries())
    .map(([feature, val]) => ({ feature, importance: val / total }))
    .sort((a, b) => b.importance - a.importance);
}

export function runFullEvaluation(params: {
  dataset: ParsedDataset;
  targetColumn: string;
  selectedFeatures: string[];
  taskType: TaskType;
  selectedAlgorithms: AlgorithmId[];
  validation: ValidationConfig;
}): EvaluationRun {
  const { dataset, targetColumn, selectedFeatures, taskType, selectedAlgorithms, validation } =
    params;

  if (selectedFeatures.length === 0) {
    throw new Error('Select at least one feature column before running evaluation.');
  }

  const { validIndices } = extractValidRowIndices(dataset, targetColumn, taskType);
  if (validIndices.length < 12) {
    throw new Error(
      `Only ${validIndices.length} valid non-missing target rows found. At least 12 rows are required for train/test validation.`
    );
  }

  // Determine class labels sorted cleanly
  const classLabels: string[] =
    taskType === 'classification'
      ? Array.from(new Set(validIndices.map((idx) => dataset.rows[idx][targetColumn]))).sort()
      : [];

  if (taskType === 'classification' && classLabels.length < 2) {
    throw new Error('Classification requires at least 2 distinct target classes.');
  }

  const { trainIndices, testIndices } = splitTrainTest(
    validIndices,
    dataset,
    targetColumn,
    taskType,
    validation.testSize,
    validation.seed,
    validation.stratified
  );

  // Leakage-free preprocessor fitted ONLY on trainIndices
  const preprocessor = new LeakageFreePreprocessor(selectedFeatures, dataset.profiles);
  preprocessor.fit(dataset.rows, trainIndices);
  const trainEncoded = preprocessor.transform(dataset.rows, trainIndices);
  const testEncoded = preprocessor.transform(dataset.rows, testIndices);

  const yTrainRaw = trainIndices.map((idx) =>
    taskType === 'classification'
      ? dataset.rows[idx][targetColumn]
      : (parseNumericValue(dataset.rows[idx][targetColumn]) ?? 0)
  );
  const yTestRaw = testIndices.map((idx) =>
    taskType === 'classification'
      ? dataset.rows[idx][targetColumn]
      : (parseNumericValue(dataset.rows[idx][targetColumn]) ?? 0)
  );

  // Compute baseline score on test set
  let baselineScore = 0;
  let baselineLabel = '';
  if (taskType === 'classification') {
    const counts = new Map<string, number>();
    for (const y of yTrainRaw) counts.set(String(y), (counts.get(String(y)) || 0) + 1);
    const majClass = Array.from(counts.entries()).sort((a, b) => b[1] - a[1])[0]?.[0] ?? classLabels[0];
    const correctBase = yTestRaw.filter((y) => String(y) === majClass).length;
    baselineScore = correctBase / Math.max(1, yTestRaw.length);
    baselineLabel = `Majority-Class ("${majClass}")`;
  } else {
    const yTrainNum = yTrainRaw as number[];
    const yTestNum = yTestRaw as number[];
    const meanTrain = yTrainNum.reduce((a, b) => a + b, 0) / Math.max(1, yTrainNum.length);
    const baseMetrics = computeRegressionMetrics(
      yTestNum,
      Array(yTestNum.length).fill(meanTrain)
    );
    baselineScore = baseMetrics.r2;
    baselineLabel = `Mean Baseline (${meanTrain.toFixed(2)})`;
  }

  // K-Fold CV splits (fitted per fold to avoid leakage)
  const folds =
    validation.crossValidationFolds >= 2 && validIndices.length >= validation.crossValidationFolds * 4
      ? createKFoldSplits(
          validIndices,
          dataset,
          targetColumn,
          taskType,
          validation.crossValidationFolds,
          validation.seed,
          validation.stratified
        )
      : [];

  const leakageSuspects = detectLeakageSuspects(
    dataset,
    selectedFeatures,
    targetColumn,
    taskType,
    trainIndices,
    testIndices
  );

  const results: ModelEvaluationResult[] = [];

  for (const algoId of selectedAlgorithms) {
    const meta = ALGORITHMS.find((a) => a.id === algoId);
    if (!meta) continue;
    if (taskType === 'classification' && !meta.supportsClassification) continue;
    if (taskType === 'regression' && !meta.supportsRegression) continue;

    const t0 = performance.now();
    const model = trainModel(
      algoId,
      trainEncoded.X,
      yTrainRaw,
      taskType,
      classLabels,
      validation.seed
    );

    const featureImportances = meta.supportsFeatureImportance
      ? aggregateFeatureImportances(model.rawFeatureImportances, trainEncoded.sourceFeatureMap)
      : [];

    if (taskType === 'classification') {
      const yTrainStr = yTrainRaw.map(String);
      const yTestStr = yTestRaw.map(String);
      const trainPredOut = model.predictClassification(trainEncoded.X);
      const testPredOut = model.predictClassification(testEncoded.X);

      const trainCls = computeClassificationMetrics(
        yTrainStr,
        trainPredOut.predictions,
        classLabels,
        trainPredOut.probabilities
      );
      const testCls = computeClassificationMetrics(
        yTestStr,
        testPredOut.predictions,
        classLabels,
        testPredOut.probabilities
      );

      // K-Fold Cross Validation
      let cvScores: number[] | undefined;
      let cvMean: number | undefined;
      let cvStd: number | undefined;
      if (folds.length > 0) {
        cvScores = folds.map((fold, fIdx) => {
          const foldPrep = new LeakageFreePreprocessor(selectedFeatures, dataset.profiles);
          foldPrep.fit(dataset.rows, fold.train);
          const fTrainX = foldPrep.transform(dataset.rows, fold.train).X;
          const fValX = foldPrep.transform(dataset.rows, fold.val).X;
          const fTrainY = fold.train.map((i) => dataset.rows[i][targetColumn]);
          const fValY = fold.val.map((i) => dataset.rows[i][targetColumn]);
          const fModel = trainModel(
            algoId,
            fTrainX,
            fTrainY,
            'classification',
            classLabels,
            validation.seed + fIdx + 1
          );
          const fPred = fModel.predictClassification(fValX);
          return computeClassificationMetrics(fValY, fPred.predictions, classLabels).f1Macro;
        });
        cvMean = cvScores.reduce((a, b) => a + b, 0) / cvScores.length;
        const variance =
          cvScores.reduce((a, b) => a + (b - cvMean!) ** 2, 0) / cvScores.length;
        cvStd = Math.sqrt(variance);
      }

      const predictions: SamplePrediction[] = testIndices.map((rowIndex, i) => {
        const predLabel = testPredOut.predictions[i];
        const actualLabel = yTestStr[i];
        const predClassIdx = classLabels.indexOf(predLabel);
        const prob =
          predClassIdx >= 0 ? testPredOut.probabilities[i]?.[predClassIdx] : undefined;
        return {
          rowIndex,
          actual: actualLabel,
          predicted: predLabel,
          probability: prob,
          isCorrect: predLabel === actualLabel,
        };
      });

      results.push({
        algorithmId: algoId,
        algorithmName: meta.name,
        taskType,
        trainScorePrimary: trainCls.f1Macro,
        testScorePrimary: testCls.f1Macro,
        primaryMetricName: 'F1 Macro',
        trainClassification: trainCls,
        testClassification: testCls,
        cvScores,
        cvMean,
        cvStd,
        featureImportances,
        predictions,
        trainingTimeMs: Math.round(performance.now() - t0),
      });
    } else {
      const yTrainNum = yTrainRaw as number[];
      const yTestNum = yTestRaw as number[];
      const trainPreds = model.predictRegression(trainEncoded.X);
      const testPreds = model.predictRegression(testEncoded.X);

      const trainReg = computeRegressionMetrics(yTrainNum, trainPreds);
      const testReg = computeRegressionMetrics(yTestNum, testPreds);

      let cvScores: number[] | undefined;
      let cvMean: number | undefined;
      let cvStd: number | undefined;
      if (folds.length > 0) {
        cvScores = folds.map((fold, fIdx) => {
          const foldPrep = new LeakageFreePreprocessor(selectedFeatures, dataset.profiles);
          foldPrep.fit(dataset.rows, fold.train);
          const fTrainX = foldPrep.transform(dataset.rows, fold.train).X;
          const fValX = foldPrep.transform(dataset.rows, fold.val).X;
          const fTrainY = fold.train.map((i) => parseNumericValue(dataset.rows[i][targetColumn]) ?? 0);
          const fValY = fold.val.map((i) => parseNumericValue(dataset.rows[i][targetColumn]) ?? 0);
          const fModel = trainModel(
            algoId,
            fTrainX,
            fTrainY,
            'regression',
            [],
            validation.seed + fIdx + 1
          );
          const fPred = fModel.predictRegression(fValX);
          return computeRegressionMetrics(fValY, fPred).r2;
        });
        cvMean = cvScores.reduce((a, b) => a + b, 0) / cvScores.length;
        const variance =
          cvScores.reduce((a, b) => a + (b - cvMean!) ** 2, 0) / cvScores.length;
        cvStd = Math.sqrt(variance);
      }

      const predictions: SamplePrediction[] = testIndices.map((rowIndex, i) => ({
        rowIndex,
        actual: yTestNum[i],
        predicted: testPreds[i],
        residual: yTestNum[i] - testPreds[i],
      }));

      results.push({
        algorithmId: algoId,
        algorithmName: meta.name,
        taskType,
        trainScorePrimary: trainReg.r2,
        testScorePrimary: testReg.r2,
        primaryMetricName: 'R² Score',
        trainRegression: trainReg,
        testRegression: testReg,
        cvScores,
        cvMean,
        cvStd,
        featureImportances,
        predictions,
        trainingTimeMs: Math.round(performance.now() - t0),
      });
    }
  }

  if (results.length === 0) {
    throw new Error('No applicable algorithms selected for the detected task type.');
  }

  // Sort results best first
  results.sort((a, b) => b.testScorePrimary - a.testScorePrimary);
  const bestModel = results[0] ?? null;

  const diagnostics = runDiagnosticsEngine({
    dataset,
    targetColumn,
    selectedFeatures,
    taskType,
    rowCount: validIndices.length,
    trainCount: trainIndices.length,
    testCount: testIndices.length,
    baselineScore,
    results,
    leakageSuspects,
    mode: 'internal_training',
  });

  return {
    id: `eval-${Date.now()}`,
    timestamp: new Date().toISOString(),
    mode: 'internal_training',
    datasetName: dataset.fileName,
    targetColumn,
    selectedFeatures,
    taskType,
    validation,
    rowCount: validIndices.length,
    trainCount: trainIndices.length,
    testCount: testIndices.length,
    baselineScore,
    baselineLabel,
    results,
    bestModel,
    diagnostics,
    leakageSuspects,
  };
}

export function evaluateExternalPredictions(params: {
  dataset: ParsedDataset;
  actualColumn: string;
  predictedColumn: string;
  probabilityColumn?: string;
  modelLabel: string;
  taskType: TaskType;
}): EvaluationRun {
  const { dataset, actualColumn, predictedColumn, probabilityColumn, modelLabel, taskType } =
    params;

  const validIndices: number[] = [];
  dataset.rows.forEach((row, idx) => {
    if (!isMissingValue(row[actualColumn]) && !isMissingValue(row[predictedColumn])) {
      if (taskType === 'regression') {
        if (
          parseNumericValue(row[actualColumn]) !== null &&
          parseNumericValue(row[predictedColumn]) !== null
        ) {
          validIndices.push(idx);
        }
      } else {
        validIndices.push(idx);
      }
    }
  });

  if (validIndices.length < 5) {
    throw new Error('At least 5 valid actual/predicted pairs are required to evaluate predictions.');
  }

  let result: ModelEvaluationResult;
  let baselineScore = 0;
  let baselineLabel = '';

  if (taskType === 'classification') {
    const yTrue = validIndices.map((i) => dataset.rows[i][actualColumn]);
    const yPred = validIndices.map((i) => dataset.rows[i][predictedColumn]);
    const labels = Array.from(new Set([...yTrue, ...yPred])).sort();

    let probabilities: number[][] | undefined;
    if (probabilityColumn && labels.length === 2) {
      const probsParsed = validIndices.map((i) =>
        parseNumericValue(dataset.rows[i][probabilityColumn])
      );
      if (probsParsed.every((p) => p !== null && p >= 0 && p <= 1)) {
        probabilities = probsParsed.map((p) => [1 - p!, p!]);
      }
    }

    const metrics = computeClassificationMetrics(yTrue, yPred, labels, probabilities);
    const counts = new Map<string, number>();
    for (const y of yTrue) counts.set(y, (counts.get(y) || 0) + 1);
    const maj = Array.from(counts.entries()).sort((a, b) => b[1] - a[1])[0];
    baselineScore = (maj?.[1] ?? 0) / yTrue.length;
    baselineLabel = `Majority-Class ("${maj?.[0] ?? ''}")`;

    const predictions: SamplePrediction[] = validIndices.map((rowIndex, i) => ({
      rowIndex,
      actual: yTrue[i],
      predicted: yPred[i],
      probability: probabilities ? probabilities[i][1] : undefined,
      isCorrect: yTrue[i] === yPred[i],
    }));

    result = {
      algorithmId: 'external_csv',
      algorithmName: modelLabel.trim() || 'External Prediction Model',
      taskType: 'classification',
      trainScorePrimary: metrics.f1Macro,
      testScorePrimary: metrics.f1Macro,
      primaryMetricName: 'F1 Macro',
      testClassification: metrics,
      featureImportances: [],
      predictions,
      trainingTimeMs: 0,
      notes: 'Evaluated from uploaded actual vs. predicted CSV columns.',
    };
  } else {
    const yTrue = validIndices.map((i) => parseNumericValue(dataset.rows[i][actualColumn]) ?? 0);
    const yPred = validIndices.map((i) => parseNumericValue(dataset.rows[i][predictedColumn]) ?? 0);
    const metrics = computeRegressionMetrics(yTrue, yPred);
    baselineScore = 0;
    baselineLabel = 'Mean Target Baseline (R² = 0.000)';

    const predictions: SamplePrediction[] = validIndices.map((rowIndex, i) => ({
      rowIndex,
      actual: yTrue[i],
      predicted: yPred[i],
      residual: yTrue[i] - yPred[i],
    }));

    result = {
      algorithmId: 'external_csv',
      algorithmName: modelLabel.trim() || 'External Prediction Model',
      taskType: 'regression',
      trainScorePrimary: metrics.r2,
      testScorePrimary: metrics.r2,
      primaryMetricName: 'R² Score',
      testRegression: metrics,
      featureImportances: [],
      predictions,
      trainingTimeMs: 0,
      notes: 'Evaluated from uploaded actual vs. predicted CSV columns.',
    };
  }

  const diagnostics = runDiagnosticsEngine({
    dataset,
    targetColumn: actualColumn,
    selectedFeatures: [],
    taskType,
    rowCount: validIndices.length,
    trainCount: 0,
    testCount: validIndices.length,
    baselineScore,
    results: [result],
    leakageSuspects: [],
    mode: 'external_predictions',
  });

  return {
    id: `ext-${Date.now()}`,
    timestamp: new Date().toISOString(),
    mode: 'external_predictions',
    datasetName: dataset.fileName,
    targetColumn: actualColumn,
    selectedFeatures: [],
    taskType,
    validation: { testSize: 1, seed: 42, stratified: false, crossValidationFolds: 0 },
    rowCount: validIndices.length,
    trainCount: 0,
    testCount: validIndices.length,
    baselineScore,
    baselineLabel,
    results: [result],
    bestModel: result,
    diagnostics,
    leakageSuspects: [],
  };
}
