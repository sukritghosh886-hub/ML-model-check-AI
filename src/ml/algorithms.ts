import { createRng } from './random';
import type { AlgorithmDefinition, AlgorithmId, TaskType } from './types';

export const ALGORITHMS: AlgorithmDefinition[] = [
  {
    id: 'linear_regression',
    name: 'Linear Regression',
    shortName: 'Linear Reg',
    supportsClassification: false,
    supportsRegression: true,
    supportsProbability: false,
    supportsFeatureImportance: true,
    description: 'Fits a regularized linear hyperplane (Ridge OLS) minimizing squared residuals.',
    strengths: 'Fast, interpretable coefficients, low variance on linear relationships.',
    watchouts: 'Underfits non-linear patterns and is sensitive to outliers.',
  },
  {
    id: 'logistic_regression',
    name: 'Logistic Regression',
    shortName: 'Logistic Reg',
    supportsClassification: true,
    supportsRegression: false,
    supportsProbability: true,
    supportsFeatureImportance: true,
    description: 'Multinomial L2-regularized linear classifier optimizing cross-entropy loss.',
    strengths: 'Well-calibrated probabilities, strong baseline, clear feature weights.',
    watchouts: 'Assumes linear decision boundaries unless features are engineered.',
  },
  {
    id: 'decision_tree',
    name: 'Decision Tree',
    shortName: 'Decision Tree',
    supportsClassification: true,
    supportsRegression: true,
    supportsProbability: true,
    supportsFeatureImportance: true,
    description: 'CART tree recursively partitioning features by Gini impurity or MSE reduction.',
    strengths: 'Captures non-linear interactions without feature scaling.',
    watchouts: 'Single trees can overfit noisy or small training sets.',
  },
  {
    id: 'random_forest',
    name: 'Random Forest',
    shortName: 'Random Forest',
    supportsClassification: true,
    supportsRegression: true,
    supportsProbability: true,
    supportsFeatureImportance: true,
    description: 'Bagged ensemble of 25 CART trees with random feature subsampling at each split.',
    strengths: 'High accuracy, robust against overfitting, handles mixed feature patterns.',
    watchouts: 'Higher training latency and less transparent than a single tree.',
  },
  {
    id: 'knn',
    name: 'K-Nearest Neighbors',
    shortName: 'KNN',
    supportsClassification: true,
    supportsRegression: true,
    supportsProbability: true,
    supportsFeatureImportance: false,
    description: 'Distance-weighted instance learner querying the k=5 closest training neighbors.',
    strengths: 'Zero parametric assumptions; naturally models local cluster boundaries.',
    watchouts: 'Degrades in high dimensions and requires standardized features.',
  },
  {
    id: 'svm',
    name: 'Support Vector Machine',
    shortName: 'SVM',
    supportsClassification: true,
    supportsRegression: true,
    supportsProbability: true,
    supportsFeatureImportance: true,
    description: 'Maximum-margin linear classifier (hinge loss) / epsilon-insensitive SVR.',
    strengths: 'Effective in high-dimensional feature spaces with strong margin regularization.',
    watchouts: 'Sensitive to feature scaling and class imbalance without weighting.',
  },
  {
    id: 'naive_bayes',
    name: 'Naive Bayes',
    shortName: 'Naive Bayes',
    supportsClassification: true,
    supportsRegression: false,
    supportsProbability: true,
    supportsFeatureImportance: false,
    description: 'Gaussian probabilistic classifier applying Bayes theorem with conditional independence.',
    strengths: 'Extremely fast, works well on small datasets and clean class distributions.',
    watchouts: 'Assumes independent features; correlated features skew probabilities.',
  },
  {
    id: 'gradient_boosting',
    name: 'Gradient Boosting',
    shortName: 'Grad Boosting',
    supportsClassification: true,
    supportsRegression: true,
    supportsProbability: true,
    supportsFeatureImportance: true,
    description: 'Stage-wise additive ensemble of shallow CART trees correcting residual errors.',
    strengths: 'Often achieves top predictive accuracy on structured tabular datasets.',
    watchouts: 'Can overfit noisy labels if dataset is very small.',
  },
];

export interface TrainedModelOutput {
  predictClassification: (X: number[][]) => { predictions: string[]; probabilities: number[][] };
  predictRegression: (X: number[][]) => number[];
  rawFeatureImportances: number[]; // length = nEncodedFeatures
}

function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = A.length;
  const mat = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(mat[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(mat[r][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = mat[col];
      mat[col] = mat[pivotRow];
      mat[pivotRow] = tmp;
    }

    const pivot = mat[col][col];
    if (Math.abs(pivot) < 1e-12) {
      mat[col][col] = 1e-9;
    }

    const div = mat[col][col];
    for (let j = col; j <= n; j++) mat[col][j] /= div;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = mat[r][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) {
        mat[r][j] -= factor * mat[col][j];
      }
    }
  }

  return mat.map((row) => (Number.isFinite(row[n]) ? row[n] : 0));
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(Math.max(-35, Math.min(35, v - maxLogit))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

// ---------- CART Decision Tree ----------
interface TreeNode {
  isLeaf: boolean;
  featureIdx?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  classProbs?: number[];
  regValue?: number;
}

interface CartOptions {
  maxDepth: number;
  minSamplesSplit: number;
  minSamplesLeaf: number;
  featureSubsample?: number;
  rng?: () => number;
}

function fitCartTree(
  X: number[][],
  y: number[], // class index (0..K-1) for classification, continuous float for regression
  taskType: TaskType,
  numClasses: number,
  options: CartOptions
): { root: TreeNode; importances: number[] } {
  const nFeatures = X[0]?.length || 0;
  const importances = Array(nFeatures).fill(0);
  const indices = Array.from({ length: X.length }, (_, i) => i);

  function computeImpurity(idxs: number[]): { impurity: number; classProbs?: number[]; mean?: number } {
    const n = idxs.length;
    if (taskType === 'classification') {
      const counts = Array(numClasses).fill(0);
      for (const i of idxs) counts[y[i]] += 1;
      let sumSq = 0;
      const probs = counts.map((c) => {
        const p = c / n;
        sumSq += p * p;
        return p;
      });
      return { impurity: 1 - sumSq, classProbs: probs };
    } else {
      let sum = 0;
      for (const i of idxs) sum += y[i];
      const mean = sum / n;
      let mse = 0;
      for (const i of idxs) {
        const d = y[i] - mean;
        mse += d * d;
      }
      return { impurity: mse / n, mean };
    }
  }

  function build(idxs: number[], depth: number): TreeNode {
    const stats = computeImpurity(idxs);
    if (
      depth >= options.maxDepth ||
      idxs.length < options.minSamplesSplit ||
      stats.impurity <= 1e-9
    ) {
      return taskType === 'classification'
        ? { isLeaf: true, classProbs: stats.classProbs }
        : { isLeaf: true, regValue: stats.mean };
    }

    let candidateFeatures = Array.from({ length: nFeatures }, (_, f) => f);
    if (options.featureSubsample && options.featureSubsample < nFeatures && options.rng) {
      for (let i = candidateFeatures.length - 1; i > 0; i--) {
        const j = Math.floor(options.rng() * (i + 1));
        const tmp = candidateFeatures[i];
        candidateFeatures[i] = candidateFeatures[j];
        candidateFeatures[j] = tmp;
      }
      candidateFeatures = candidateFeatures.slice(0, options.featureSubsample);
    }

    let bestGain = 0;
    let bestFeature = -1;
    let bestThreshold = 0;
    let bestLeft: number[] = [];
    let bestRight: number[] = [];
    const n = idxs.length;

    for (const f of candidateFeatures) {
      // Sort sample indices along feature f
      const pairs = idxs.map((idx) => ({ idx, val: X[idx][f] })).sort((a, b) => a.val - b.val);
      if (pairs[0].val === pairs[n - 1].val) continue;

      if (taskType === 'classification') {
        const totalCounts = Array(numClasses).fill(0);
        for (const p of pairs) totalCounts[y[p.idx]] += 1;

        const leftCounts = Array(numClasses).fill(0);
        const rightCounts = [...totalCounts];

        for (let i = 0; i < n - 1; i++) {
          const cls = y[pairs[i].idx];
          leftCounts[cls] += 1;
          rightCounts[cls] -= 1;

          const leftSize = i + 1;
          const rightSize = n - leftSize;
          if (pairs[i].val === pairs[i + 1].val) continue;
          if (leftSize < options.minSamplesLeaf || rightSize < options.minSamplesLeaf) continue;

          let leftSq = 0;
          let rightSq = 0;
          for (let c = 0; c < numClasses; c++) {
            const lp = leftCounts[c] / leftSize;
            const rp = rightCounts[c] / rightSize;
            leftSq += lp * lp;
            rightSq += rp * rp;
          }
          const weightedImp = (leftSize / n) * (1 - leftSq) + (rightSize / n) * (1 - rightSq);
          const gain = stats.impurity - weightedImp;

          if (gain > bestGain) {
            bestGain = gain;
            bestFeature = f;
            bestThreshold = (pairs[i].val + pairs[i + 1].val) / 2;
          }
        }
      } else {
        let totalSum = 0;
        let totalSq = 0;
        for (const p of pairs) {
          const val = y[p.idx];
          totalSum += val;
          totalSq += val * val;
        }
        let leftSum = 0;
        let leftSq = 0;

        for (let i = 0; i < n - 1; i++) {
          const val = y[pairs[i].idx];
          leftSum += val;
          leftSq += val * val;

          const leftSize = i + 1;
          const rightSize = n - leftSize;
          if (pairs[i].val === pairs[i + 1].val) continue;
          if (leftSize < options.minSamplesLeaf || rightSize < options.minSamplesLeaf) continue;

          const rightSum = totalSum - leftSum;
          const rightSq = totalSq - leftSq;
          const leftVar = leftSq / leftSize - (leftSum / leftSize) ** 2;
          const rightVar = rightSq / rightSize - (rightSum / rightSize) ** 2;
          const weightedImp = (leftSize / n) * leftVar + (rightSize / n) * rightVar;
          const gain = stats.impurity - weightedImp;

          if (gain > bestGain) {
            bestGain = gain;
            bestFeature = f;
            bestThreshold = (pairs[i].val + pairs[i + 1].val) / 2;
          }
        }
      }
    }

    if (bestFeature === -1 || bestGain <= 1e-10) {
      return taskType === 'classification'
        ? { isLeaf: true, classProbs: stats.classProbs }
        : { isLeaf: true, regValue: stats.mean };
    }

    bestLeft = [];
    bestRight = [];
    for (const idx of idxs) {
      if (X[idx][bestFeature] <= bestThreshold) bestLeft.push(idx);
      else bestRight.push(idx);
    }

    if (bestLeft.length === 0 || bestRight.length === 0) {
      return taskType === 'classification'
        ? { isLeaf: true, classProbs: stats.classProbs }
        : { isLeaf: true, regValue: stats.mean };
    }

    importances[bestFeature] += (n / X.length) * bestGain;

    return {
      isLeaf: false,
      featureIdx: bestFeature,
      threshold: bestThreshold,
      left: build(bestLeft, depth + 1),
      right: build(bestRight, depth + 1),
    };
  }

  const root = build(indices, 0);
  return { root, importances };
}

function predictCartRow(node: TreeNode, row: number[]): TreeNode {
  let curr = node;
  while (!curr.isLeaf && curr.featureIdx !== undefined && curr.threshold !== undefined) {
    if (row[curr.featureIdx] <= curr.threshold) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return curr;
}

// ---------- Main Model Trainer ----------
export function trainModel(
  algorithmId: AlgorithmId,
  XTrain: number[][],
  yTrainRaw: Array<string | number>,
  taskType: TaskType,
  classLabels: string[],
  seed: number
): TrainedModelOutput {
  const n = XTrain.length;
  const p = XTrain[0]?.length || 1;
  const rng = createRng(seed);

  const labelToIdx = new Map<string, number>();
  classLabels.forEach((l, i) => labelToIdx.set(l, i));
  const yClass = taskType === 'classification' ? yTrainRaw.map((v) => labelToIdx.get(String(v)) ?? 0) : [];
  const yNum = taskType === 'regression' ? yTrainRaw.map((v) => Number(v)) : [];

  // 1. LINEAR REGRESSION (Ridge OLS)
  if (algorithmId === 'linear_regression') {
    const dim = p + 1;
    const XtX: number[][] = Array.from({ length: dim }, () => Array(dim).fill(0));
    const XtY: number[] = Array(dim).fill(0);

    for (let i = 0; i < n; i++) {
      const row = [1, ...XTrain[i]];
      const target = yNum[i];
      for (let a = 0; a < dim; a++) {
        XtY[a] += row[a] * target;
        for (let b = 0; b < dim; b++) {
          XtX[a][b] += row[a] * row[b];
        }
      }
    }
    for (let d = 1; d < dim; d++) XtX[d][d] += 1e-2;
    XtX[0][0] += 1e-6;

    const weights = solveLinearSystem(XtX, XtY);
    const importances = weights.slice(1).map((w) => Math.abs(w));

    return {
      predictClassification: () => ({ predictions: [], probabilities: [] }),
      predictRegression: (X) =>
        X.map((row) => {
          let sum = weights[0];
          for (let j = 0; j < p; j++) sum += weights[j + 1] * row[j];
          return sum;
        }),
      rawFeatureImportances: importances,
    };
  }

  // 2. LOGISTIC REGRESSION (Multinomial Softmax + L2 Momentum GD)
  if (algorithmId === 'logistic_regression') {
    const k = classLabels.length;
    const W: number[][] = Array.from({ length: k }, () => Array(p).fill(0));
    const b: number[] = Array(k).fill(0);
    const vW: number[][] = Array.from({ length: k }, () => Array(p).fill(0));
    const vb: number[] = Array(k).fill(0);

    const lr = 0.15;
    const reg = 0.01;
    const momentum = 0.85;
    const epochs = 260;

    for (let epoch = 0; epoch < epochs; epoch++) {
      const gW: number[][] = Array.from({ length: k }, () => Array(p).fill(0));
      const gb: number[] = Array(k).fill(0);

      for (let i = 0; i < n; i++) {
        const logits = Array(k).fill(0);
        for (let c = 0; c < k; c++) {
          let z = b[c];
          for (let j = 0; j < p; j++) z += W[c][j] * XTrain[i][j];
          logits[c] = z;
        }
        const probs = softmax(logits);
        const trueC = yClass[i];
        for (let c = 0; c < k; c++) {
          const err = probs[c] - (c === trueC ? 1 : 0);
          gb[c] += err;
          for (let j = 0; j < p; j++) {
            gW[c][j] += err * XTrain[i][j];
          }
        }
      }

      const step = lr / (1 + epoch * 0.008);
      for (let c = 0; c < k; c++) {
        vb[c] = momentum * vb[c] + step * (gb[c] / n);
        b[c] -= vb[c];
        for (let j = 0; j < p; j++) {
          const grad = gW[c][j] / n + reg * W[c][j];
          vW[c][j] = momentum * vW[c][j] + step * grad;
          W[c][j] -= vW[c][j];
        }
      }
    }

    const importances = Array(p).fill(0);
    for (let j = 0; j < p; j++) {
      let sumAbs = 0;
      for (let c = 0; c < k; c++) sumAbs += Math.abs(W[c][j]);
      importances[j] = sumAbs / k;
    }

    return {
      predictClassification: (X) => {
        const probabilities = X.map((row) => {
          const logits = Array(k).fill(0);
          for (let c = 0; c < k; c++) {
            let z = b[c];
            for (let j = 0; j < p; j++) z += W[c][j] * row[j];
            logits[c] = z;
          }
          return softmax(logits);
        });
        const predictions = probabilities.map((probs) => {
          let bestIdx = 0;
          for (let c = 1; c < k; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
          return classLabels[bestIdx];
        });
        return { predictions, probabilities };
      },
      predictRegression: () => [],
      rawFeatureImportances: importances,
    };
  }

  // 3. DECISION TREE
  if (algorithmId === 'decision_tree') {
    const yTarget = taskType === 'classification' ? yClass : yNum;
    const { root, importances } = fitCartTree(XTrain, yTarget, taskType, classLabels.length, {
      maxDepth: 6,
      minSamplesSplit: 4,
      minSamplesLeaf: 2,
    });

    return {
      predictClassification: (X) => {
        const probabilities = X.map((row) => predictCartRow(root, row).classProbs || []);
        const predictions = probabilities.map((probs) => {
          let bestIdx = 0;
          for (let c = 1; c < probs.length; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
          return classLabels[bestIdx];
        });
        return { predictions, probabilities };
      },
      predictRegression: (X) => X.map((row) => predictCartRow(root, row).regValue ?? 0),
      rawFeatureImportances: importances,
    };
  }

  // 4. RANDOM FOREST (25 CART trees with bootstrap + random feature subsampling)
  if (algorithmId === 'random_forest') {
    const nTrees = 25;
    const mTry =
      taskType === 'classification'
        ? Math.max(1, Math.floor(Math.sqrt(p)))
        : Math.max(1, Math.floor(p / 3) || 1);
    const yTarget = taskType === 'classification' ? yClass : yNum;

    const trees: TreeNode[] = [];
    const totalImportances = Array(p).fill(0);

    for (let t = 0; t < nTrees; t++) {
      const bootX: number[][] = [];
      const bootY: number[] = [];
      for (let i = 0; i < n; i++) {
        const sampleIdx = Math.floor(rng() * n);
        bootX.push(XTrain[sampleIdx]);
        bootY.push(yTarget[sampleIdx]);
      }

      const { root, importances } = fitCartTree(bootX, bootY, taskType, classLabels.length, {
        maxDepth: 7,
        minSamplesSplit: 3,
        minSamplesLeaf: 1,
        featureSubsample: mTry,
        rng,
      });
      trees.push(root);
      for (let j = 0; j < p; j++) totalImportances[j] += importances[j] / nTrees;
    }

    return {
      predictClassification: (X) => {
        const k = classLabels.length;
        const probabilities = X.map((row) => {
          const avg = Array(k).fill(0);
          for (const tree of trees) {
            const probs = predictCartRow(tree, row).classProbs || [];
            for (let c = 0; c < k; c++) avg[c] += (probs[c] ?? 0) / nTrees;
          }
          return avg;
        });
        const predictions = probabilities.map((probs) => {
          let bestIdx = 0;
          for (let c = 1; c < k; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
          return classLabels[bestIdx];
        });
        return { predictions, probabilities };
      },
      predictRegression: (X) =>
        X.map((row) => {
          let sum = 0;
          for (const tree of trees) sum += predictCartRow(tree, row).regValue ?? 0;
          return sum / nTrees;
        }),
      rawFeatureImportances: totalImportances,
    };
  }

  // 5. K-NEAREST NEIGHBORS (Distance-weighted k=5)
  if (algorithmId === 'knn') {
    const kNeighbors = Math.min(5, Math.max(1, n));
    const kClasses = classLabels.length;

    const findNearest = (row: number[]) => {
      const dists = XTrain.map((trainRow, idx) => {
        let sumSq = 0;
        for (let j = 0; j < p; j++) {
          const d = row[j] - trainRow[j];
          sumSq += d * d;
        }
        return { idx, dist: Math.sqrt(sumSq) };
      });
      dists.sort((a, b) => a.dist - b.dist);
      return dists.slice(0, kNeighbors);
    };

    return {
      predictClassification: (X) => {
        const probabilities = X.map((row) => {
          const nearest = findNearest(row);
          const weights = Array(kClasses).fill(0);
          let totalW = 0;
          for (const nb of nearest) {
            const w = 1 / (nb.dist + 1e-4);
            weights[yClass[nb.idx]] += w;
            totalW += w;
          }
          return weights.map((w) => (totalW > 0 ? w / totalW : 1 / kClasses));
        });
        const predictions = probabilities.map((probs) => {
          let bestIdx = 0;
          for (let c = 1; c < kClasses; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
          return classLabels[bestIdx];
        });
        return { predictions, probabilities };
      },
      predictRegression: (X) =>
        X.map((row) => {
          const nearest = findNearest(row);
          let sumW = 0;
          let sumVal = 0;
          for (const nb of nearest) {
            const w = 1 / (nb.dist + 1e-4);
            sumW += w;
            sumVal += w * yNum[nb.idx];
          }
          return sumW > 0 ? sumVal / sumW : 0;
        }),
      rawFeatureImportances: Array(p).fill(0),
    };
  }

  // 6. SUPPORT VECTOR MACHINE (Linear Hinge-Loss SVM / Epsilon-SVR)
  if (algorithmId === 'svm') {
    if (taskType === 'classification') {
      const k = classLabels.length;
      const W: number[][] = Array.from({ length: k }, () => Array(p).fill(0));
      const b: number[] = Array(k).fill(0);

      const lambda = 0.015;
      const epochs = 220;

      // Train OvR linear SVMs via subgradient descent on hinge loss
      for (let c = 0; c < k; c++) {
        for (let epoch = 1; epoch <= epochs; epoch++) {
          const eta = 0.25 / (1 + 0.05 * epoch);
          for (let i = 0; i < n; i++) {
            const target = yClass[i] === c ? 1 : -1;
            let score = b[c];
            for (let j = 0; j < p; j++) score += W[c][j] * XTrain[i][j];

            if (target * score < 1) {
              for (let j = 0; j < p; j++) {
                W[c][j] = (1 - eta * lambda) * W[c][j] + (eta / n) * target * XTrain[i][j] * 4;
              }
              b[c] += (eta / n) * target * 4;
            } else {
              for (let j = 0; j < p; j++) {
                W[c][j] = (1 - eta * lambda) * W[c][j];
              }
            }
          }
        }
      }

      const importances = Array(p).fill(0);
      for (let j = 0; j < p; j++) {
        let s = 0;
        for (let c = 0; c < k; c++) s += Math.abs(W[c][j]);
        importances[j] = s / k;
      }

      return {
        predictClassification: (X) => {
          const probabilities = X.map((row) => {
            const margins = Array(k).fill(0);
            for (let c = 0; c < k; c++) {
              let z = b[c];
              for (let j = 0; j < p; j++) z += W[c][j] * row[j];
              margins[c] = z;
            }
            if (k === 2) {
              // Margin difference for binary sigmoid probability calibration
              const diff = margins[1] - margins[0];
              const p1 = 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, diff))));
              return [1 - p1, p1];
            }
            return softmax(margins);
          });
          const predictions = probabilities.map((probs) => {
            let bestIdx = 0;
            for (let c = 1; c < k; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
            return classLabels[bestIdx];
          });
          return { predictions, probabilities };
        },
        predictRegression: () => [],
        rawFeatureImportances: importances,
      };
    } else {
      // Linear SVR with standardized target scaling for stable convergence
      const meanY = yNum.reduce((a, b) => a + b, 0) / n;
      const stdY =
        Math.sqrt(yNum.reduce((a, b) => a + (b - meanY) ** 2, 0) / n) || 1;
      const yScaled = yNum.map((v) => (v - meanY) / stdY);

      const w = Array(p).fill(0);
      let b = 0;
      const eps = 0.05;
      const lambda = 0.01;
      const epochs = 240;

      for (let epoch = 1; epoch <= epochs; epoch++) {
        const eta = 0.15 / (1 + 0.03 * epoch);
        const gw = Array(p).fill(0);
        let gb = 0;

        for (let i = 0; i < n; i++) {
          let pred = b;
          for (let j = 0; j < p; j++) pred += w[j] * XTrain[i][j];
          const err = pred - yScaled[i];
          if (Math.abs(err) > eps) {
            const sign = err > 0 ? 1 : -1;
            gb += sign;
            for (let j = 0; j < p; j++) gw[j] += sign * XTrain[i][j];
          }
        }

        b -= eta * (gb / n);
        for (let j = 0; j < p; j++) {
          w[j] -= eta * (gw[j] / n + lambda * w[j]);
        }
      }

      return {
        predictClassification: () => ({ predictions: [], probabilities: [] }),
        predictRegression: (X) =>
          X.map((row) => {
            let pred = b;
            for (let j = 0; j < p; j++) pred += w[j] * row[j];
            return pred * stdY + meanY;
          }),
        rawFeatureImportances: w.map((v) => Math.abs(v) * stdY),
      };
    }
  }

  // 7. NAIVE BAYES (Gaussian Naive Bayes with variance smoothing)
  if (algorithmId === 'naive_bayes') {
    const k = classLabels.length;
    const priors = Array(k).fill(0);
    const means: number[][] = Array.from({ length: k }, () => Array(p).fill(0));
    const vars: number[][] = Array.from({ length: k }, () => Array(p).fill(1));

    for (let c = 0; c < k; c++) {
      const classRows = XTrain.filter((_, i) => yClass[i] === c);
      const count = classRows.length;
      priors[c] = count > 0 ? Math.log(count / n) : -20;

      if (count > 0) {
        for (let j = 0; j < p; j++) {
          let sum = 0;
          for (const r of classRows) sum += r[j];
          const mu = sum / count;
          means[c][j] = mu;

          let vSum = 0;
          for (const r of classRows) {
            const d = r[j] - mu;
            vSum += d * d;
          }
          vars[c][j] = vSum / count + 1e-4;
        }
      }
    }

    return {
      predictClassification: (X) => {
        const probabilities = X.map((row) => {
          const logPosteriors = Array(k).fill(0);
          for (let c = 0; c < k; c++) {
            let logProb = priors[c];
            for (let j = 0; j < p; j++) {
              const v = vars[c][j];
              const diff = row[j] - means[c][j];
              logProb += -0.5 * Math.log(2 * Math.PI * v) - (diff * diff) / (2 * v);
            }
            logPosteriors[c] = logProb;
          }
          return softmax(logPosteriors);
        });
        const predictions = probabilities.map((probs) => {
          let bestIdx = 0;
          for (let c = 1; c < k; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
          return classLabels[bestIdx];
        });
        return { predictions, probabilities };
      },
      predictRegression: () => [],
      rawFeatureImportances: Array(p).fill(0),
    };
  }

  // 8. GRADIENT BOOSTING (Stage-wise additive depth-3 CART trees)
  if (taskType === 'regression') {
    const nStages = 30;
    const lr = 0.12;
    const initPred = yNum.reduce((a, b) => a + b, 0) / n;
    const preds = Array(n).fill(initPred);
    const trees: TreeNode[] = [];
    const totalImportances = Array(p).fill(0);

    for (let s = 0; s < nStages; s++) {
      const residuals = yNum.map((val, i) => val - preds[i]);
      const { root, importances } = fitCartTree(XTrain, residuals, 'regression', 1, {
        maxDepth: 3,
        minSamplesSplit: 4,
        minSamplesLeaf: 2,
      });
      trees.push(root);
      for (let j = 0; j < p; j++) totalImportances[j] += importances[j];
      for (let i = 0; i < n; i++) {
        preds[i] += lr * (predictCartRow(root, XTrain[i]).regValue ?? 0);
      }
    }

    return {
      predictClassification: () => ({ predictions: [], probabilities: [] }),
      predictRegression: (X) =>
        X.map((row) => {
          let pred = initPred;
          for (const tree of trees) {
            pred += lr * (predictCartRow(tree, row).regValue ?? 0);
          }
          return pred;
        }),
      rawFeatureImportances: totalImportances,
    };
  } else {
    // Classification Gradient Boosting (Log-loss boosting with depth-3 trees)
    const k = classLabels.length;
    const lr = 0.14;
    const totalImportances = Array(p).fill(0);

    if (k === 2) {
      const nStages = 30;
      const posCount = yClass.filter((y) => y === 1).length;
      const posFrac = Math.min(0.99, Math.max(0.01, posCount / n));
      const f0 = Math.log(posFrac / (1 - posFrac));
      const fVals = Array(n).fill(f0);
      const trees: TreeNode[] = [];

      for (let s = 0; s < nStages; s++) {
        const residuals = yClass.map((y, i) => {
          const prob = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, fVals[i]))));
          return y - prob;
        });
        const { root, importances } = fitCartTree(XTrain, residuals, 'regression', 1, {
          maxDepth: 3,
          minSamplesSplit: 4,
          minSamplesLeaf: 2,
        });
        trees.push(root);
        for (let j = 0; j < p; j++) totalImportances[j] += importances[j];
        for (let i = 0; i < n; i++) {
          fVals[i] += lr * (predictCartRow(root, XTrain[i]).regValue ?? 0);
        }
      }

      return {
        predictClassification: (X) => {
          const probabilities = X.map((row) => {
            let f = f0;
            for (const tree of trees) f += lr * (predictCartRow(tree, row).regValue ?? 0);
            const p1 = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, f))));
            return [1 - p1, p1];
          });
          const predictions = probabilities.map((probs) =>
            probs[1] >= 0.5 ? classLabels[1] : classLabels[0]
          );
          return { predictions, probabilities };
        },
        predictRegression: () => [],
        rawFeatureImportances: totalImportances,
      };
    } else {
      // Multiclass Gradient Boosting: K trees per stage fitting softmax pseudo-residuals
      const nStages = 20;
      const logits: number[][] = Array.from({ length: n }, () => Array(k).fill(0));
      const stageTrees: TreeNode[][] = [];

      for (let s = 0; s < nStages; s++) {
        const probs = logits.map((l) => softmax(l));
        const treesForStage: TreeNode[] = [];
        for (let c = 0; c < k; c++) {
          const residuals = yClass.map((y, i) => (y === c ? 1 : 0) - probs[i][c]);
          const { root, importances } = fitCartTree(XTrain, residuals, 'regression', 1, {
            maxDepth: 3,
            minSamplesSplit: 4,
            minSamplesLeaf: 2,
          });
          treesForStage.push(root);
          for (let j = 0; j < p; j++) totalImportances[j] += importances[j];
          for (let i = 0; i < n; i++) {
            logits[i][c] += lr * (predictCartRow(root, XTrain[i]).regValue ?? 0);
          }
        }
        stageTrees.push(treesForStage);
      }

      return {
        predictClassification: (X) => {
          const probabilities = X.map((row) => {
            const rowLogits = Array(k).fill(0);
            for (const treesForStage of stageTrees) {
              for (let c = 0; c < k; c++) {
                rowLogits[c] += lr * (predictCartRow(treesForStage[c], row).regValue ?? 0);
              }
            }
            return softmax(rowLogits);
          });
          const predictions = probabilities.map((probs) => {
            let bestIdx = 0;
            for (let c = 1; c < k; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
            return classLabels[bestIdx];
          });
          return { predictions, probabilities };
        },
        predictRegression: () => [],
        rawFeatureImportances: totalImportances,
      };
    }
  }
}
