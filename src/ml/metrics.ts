import type { ClassificationMetrics, RegressionMetrics } from './types';

function computeBinaryRoc(
  yTrueBinary: number[],
  yScores: number[]
): { auc: number; curve: Array<{ fpr: number; tpr: number }> } | null {
  const positives = yTrueBinary.filter((y) => y === 1).length;
  const negatives = yTrueBinary.length - positives;
  if (positives === 0 || negatives === 0) return null;

  const pairs = yScores.map((score, idx) => ({ score, label: yTrueBinary[idx] }));
  pairs.sort((a, b) => b.score - a.score);

  const curve: Array<{ fpr: number; tpr: number }> = [{ fpr: 0, tpr: 0 }];
  let tp = 0;
  let fp = 0;
  let auc = 0;
  let prevFpr = 0;
  let prevTpr = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].label === 1) tp += 1;
    else fp += 1;

    // Emit point when score changes or at end (handles tied scores accurately)
    if (i === pairs.length - 1 || pairs[i].score !== pairs[i + 1].score) {
      const fpr = fp / negatives;
      const tpr = tp / positives;
      auc += ((fpr - prevFpr) * (tpr + prevTpr)) / 2;
      curve.push({ fpr, tpr });
      prevFpr = fpr;
      prevTpr = tpr;
    }
  }

  // Downsample curve if very large while preserving endpoints
  if (curve.length > 60) {
    const step = Math.ceil(curve.length / 55);
    const sampled = curve.filter((_, idx) => idx === 0 || idx === curve.length - 1 || idx % step === 0);
    return { auc, curve: sampled };
  }
  return { auc, curve };
}

export function computeClassificationMetrics(
  yTrue: string[],
  yPred: string[],
  labels: string[],
  probabilities?: number[][] // shape: [nSamples][nClasses] aligned with labels
): ClassificationMetrics {
  const n = yTrue.length;
  const labelToIdx = new Map<string, number>();
  labels.forEach((l, i) => labelToIdx.set(l, i));

  const k = labels.length;
  const cm: number[][] = Array.from({ length: k }, () => Array(k).fill(0));
  let correct = 0;

  for (let i = 0; i < n; i++) {
    const tIdx = labelToIdx.get(yTrue[i]);
    const pIdx = labelToIdx.get(yPred[i]);
    if (tIdx !== undefined && pIdx !== undefined) {
      cm[tIdx][pIdx] += 1;
      if (tIdx === pIdx) correct += 1;
    }
  }

  const accuracy = n > 0 ? correct / n : 0;

  const perClass = labels.map((label, c) => {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;
    for (let r = 0; r < k; r++) {
      support += cm[c][r];
      if (r !== c) {
        fp += cm[r][c];
        fn += cm[c][r];
      }
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return { label, precision, recall, f1, support };
  });

  const activeClasses = perClass.filter((c) => c.support > 0);
  const macroDiv = activeClasses.length > 0 ? activeClasses.length : 1;

  const precisionMacro = activeClasses.reduce((s, c) => s + c.precision, 0) / macroDiv;
  const recallMacro = activeClasses.reduce((s, c) => s + c.recall, 0) / macroDiv;
  const f1Macro = activeClasses.reduce((s, c) => s + c.f1, 0) / macroDiv;

  const totalSupport = perClass.reduce((s, c) => s + c.support, 0) || 1;
  const precisionWeighted =
    perClass.reduce((s, c) => s + c.precision * c.support, 0) / totalSupport;
  const recallWeighted =
    perClass.reduce((s, c) => s + c.recall * c.support, 0) / totalSupport;
  const f1Weighted = perClass.reduce((s, c) => s + c.f1 * c.support, 0) / totalSupport;

  let rocAuc: number | null = null;
  let rocCurve: Array<{ fpr: number; tpr: number }> | undefined;

  if (probabilities && probabilities.length === n && k >= 2) {
    if (k === 2) {
      const posIdx = 1;
      const yBin = yTrue.map((y) => (y === labels[posIdx] ? 1 : 0));
      const scores = probabilities.map((p) => p[posIdx] ?? 0);
      const roc = computeBinaryRoc(yBin, scores);
      if (roc) {
        rocAuc = roc.auc;
        rocCurve = roc.curve;
      }
    } else {
      // One-vs-Rest macro ROC-AUC for multiclass
      const aucs: number[] = [];
      for (let c = 0; c < k; c++) {
        const yBin = yTrue.map((y) => (y === labels[c] ? 1 : 0));
        const scores = probabilities.map((p) => p[c] ?? 0);
        const roc = computeBinaryRoc(yBin, scores);
        if (roc) aucs.push(roc.auc);
      }
      if (aucs.length > 0) {
        rocAuc = aucs.reduce((a, b) => a + b, 0) / aucs.length;
      }
    }
  }

  return {
    accuracy,
    precisionMacro,
    recallMacro,
    f1Macro,
    precisionWeighted,
    recallWeighted,
    f1Weighted,
    rocAuc,
    rocCurve,
    labels,
    confusionMatrix: cm,
    perClass,
  };
}

export function computeRegressionMetrics(yTrue: number[], yPred: number[]): RegressionMetrics {
  const n = yTrue.length;
  if (n === 0) {
    return { mae: 0, mse: 0, rmse: 0, r2: 0, meanResidual: 0, maxAbsError: 0 };
  }

  let sumAbs = 0;
  let sumSq = 0;
  let sumRes = 0;
  let maxAbsError = 0;
  const meanY = yTrue.reduce((a, b) => a + b, 0) / n;
  let ssTot = 0;

  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    const absErr = Math.abs(err);
    sumAbs += absErr;
    sumSq += err * err;
    sumRes += err;
    if (absErr > maxAbsError) maxAbsError = absErr;
    const diffMean = yTrue[i] - meanY;
    ssTot += diffMean * diffMean;
  }

  const mae = sumAbs / n;
  const mse = sumSq / n;
  const rmse = Math.sqrt(mse);
  const r2 = ssTot > 1e-12 ? 1 - sumSq / ssTot : 0;
  const meanResidual = sumRes / n;

  return { mae, mse, rmse, r2, meanResidual, maxAbsError };
}
