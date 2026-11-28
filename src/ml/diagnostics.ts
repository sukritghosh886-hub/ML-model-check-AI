import type { LeakageSuspect } from './preprocessing';
import type {
  DiagnosticFinding,
  ModelEvaluationResult,
  ParsedDataset,
  TaskType,
} from './types';

export function runDiagnosticsEngine(params: {
  dataset: ParsedDataset;
  targetColumn: string;
  selectedFeatures: string[];
  taskType: TaskType;
  rowCount: number;
  trainCount: number;
  testCount: number;
  baselineScore: number;
  results: ModelEvaluationResult[];
  leakageSuspects: LeakageSuspect[];
  mode: 'internal_training' | 'external_predictions';
}): DiagnosticFinding[] {
  const {
    dataset,
    targetColumn,
    selectedFeatures,
    taskType,
    rowCount,
    trainCount,
    testCount,
    baselineScore,
    results,
    leakageSuspects,
    mode,
  } = params;

  const findings: DiagnosticFinding[] = [];
  let seq = 1;
  const nextId = (prefix: string) => `${prefix}-${seq++}`;

  // 1. Small dataset warning
  if (rowCount < 50) {
    findings.push({
      id: nextId('size'),
      category: 'Data Quality',
      severity: 'critical',
      title: 'Critically Small Sample Size',
      affectedTarget: `${rowCount} usable rows`,
      evidence: `Total valid rows = ${rowCount} (Train: ${trainCount}, Test: ${testCount}).`,
      explanation:
        'With fewer than 50 samples, holdout test metrics have very high variance and complex models can memorize individual rows rather than learning generalizable patterns.',
      recommendation:
        'Collect more labeled examples, rely on K-Fold Cross-Validation rather than a single split, and prefer simpler regularized models (Logistic/Linear Regression or Naive Bayes).',
    });
  } else if (rowCount < 120) {
    findings.push({
      id: nextId('size'),
      category: 'Data Quality',
      severity: 'warning',
      title: 'Moderate / Small Dataset Size',
      affectedTarget: `${rowCount} usable rows`,
      evidence: `Test set contains ${testCount} rows, meaning each misprediction shifts metrics by ${(100 / Math.max(1, testCount)).toFixed(1)}%.`,
      explanation:
        'Smaller datasets increase uncertainty around test accuracy and F1 estimates.',
      recommendation:
        'Enable 5-Fold Cross-Validation in Model Testing Lab to inspect score stability across folds.',
    });
  }

  // 2. Missing values & duplicate rows
  if (mode === 'internal_training') {
    const missingFeatureCols = dataset.profiles.filter(
      (p) => selectedFeatures.includes(p.name) && p.missingCount > 0
    );
    const highMissingCols = missingFeatureCols.filter((p) => p.missingPct >= 20);

    if (highMissingCols.length > 0) {
      findings.push({
        id: nextId('missing'),
        category: 'Missing Values',
        severity: 'critical',
        title: 'High Missing Value Rate in Selected Features',
        affectedTarget: highMissingCols.map((c) => c.name).join(', '),
        evidence: highMissingCols
          .map((c) => `${c.name}: ${c.missingCount}/${dataset.rowCount} (${c.missingPct.toFixed(1)}%)`)
          .join(' · '),
        explanation:
          'When more than 20% of values in a column are missing, simple median/mode imputation can distort feature distributions and mask true relationships.',
        recommendation:
          'Investigate why values are missing (MNAR vs MCAR), add explicit missingness indicator flags, or drop columns exceeding 40% missingness.',
      });
    } else if (missingFeatureCols.length > 0) {
      findings.push({
        id: nextId('missing'),
        category: 'Missing Values',
        severity: 'warning',
        title: 'Missing Values Detected & Imputed',
        affectedTarget: missingFeatureCols.map((c) => c.name).join(', '),
        evidence: missingFeatureCols
          .map((c) => `${c.name}: ${c.missingPct.toFixed(1)}% missing`)
          .join(' · '),
        explanation:
          'Missing values were imputed using training-fold medians (numeric) and modes (categorical) to prevent preprocessing leakage.',
        recommendation:
          'Verify upstream data collection pipelines to reduce missing entries before production deployment.',
      });
    }

    if (dataset.duplicateRowCount > 0) {
      findings.push({
        id: nextId('dup'),
        category: 'Data Quality',
        severity: dataset.duplicateRowCount >= 5 ? 'warning' : 'nominal',
        title: 'Duplicate Records Detected',
        affectedTarget: dataset.fileName,
        evidence: `${dataset.duplicateRowCount} exact duplicate row(s) found out of ${dataset.rowCount} total rows.`,
        explanation:
          'Duplicate rows can cause the same record to appear in both training and test splits, artificially inflating validation metrics.',
        recommendation:
          'Deduplicate identical rows prior to splitting unless duplicates represent genuine repeated independent observations.',
      });
    }
  }

  // 3. Data Leakage Risk Checks
  for (const suspect of leakageSuspects) {
    findings.push({
      id: nextId('leak'),
      category: 'Data Leakage',
      severity: suspect.score >= 0.85 ? 'critical' : 'warning',
      title: `Potential Data Leakage: ${suspect.column}`,
      affectedTarget: suspect.column,
      evidence: suspect.reason,
      explanation:
        'Data leakage occurs when information unavailable at prediction time (or row IDs / post-outcome columns) enters the feature matrix, creating unrealistically high test scores that fail in production.',
      recommendation: `Remove "${suspect.column}" in Dataset Explorer and re-run evaluation to measure genuine predictive signal.`,
    });
  }

  // 4. Class Imbalance Check (for classification)
  if (taskType === 'classification') {
    const classCounts = new Map<string, number>();
    for (const row of dataset.rows) {
      const v = row[targetColumn];
      if (v !== undefined && v !== '') {
        classCounts.set(v, (classCounts.get(v) || 0) + 1);
      }
    }
    const countsArr = Array.from(classCounts.entries()).sort((a, b) => b[1] - a[1]);
    if (countsArr.length >= 2) {
      const maj = countsArr[0];
      const min = countsArr[countsArr.length - 1];
      const ratio = min[1] > 0 ? maj[1] / min[1] : Infinity;
      const total = countsArr.reduce((s, [, c]) => s + c, 0);
      const minPct = (min[1] / Math.max(1, total)) * 100;

      if (ratio >= 3 || minPct < 15) {
        findings.push({
          id: nextId('imb'),
          category: 'Class Imbalance',
          severity: ratio >= 5 || minPct < 10 ? 'critical' : 'warning',
          title: 'Target Class Imbalance Detected',
          affectedTarget: targetColumn,
          evidence: `Majority class "${maj[0]}" (${maj[1]} rows) vs Minority class "${min[0]}" (${min[1]} rows) — ${ratio.toFixed(1)}:1 ratio (${minPct.toFixed(1)}% minority).`,
          explanation:
            'Imbalanced classes can trigger the Accuracy Paradox: a model can achieve high overall accuracy simply by predicting the majority class while failing to detect minority cases.',
          recommendation:
            'Evaluate models primarily on Macro F1, Precision/Recall per class, and ROC-AUC rather than raw Accuracy; consider class weighting or collecting more minority examples.',
        });
      }
    }
  }

  // 5. Model-level Checks: Overfitting, Underfitting, Poor Performance, Error Patterns
  for (const res of results) {
    if (mode === 'internal_training') {
      const gap = res.trainScorePrimary - res.testScorePrimary;
      const overfitThreshold = taskType === 'classification' ? 0.1 : 0.15;

      if (gap > overfitThreshold) {
        findings.push({
          id: nextId('overfit'),
          category: 'Overfitting',
          severity: gap > 0.2 ? 'critical' : 'warning',
          title: `Overfitting Detected in ${res.algorithmName}`,
          affectedTarget: res.algorithmName,
          evidence: `Train ${res.primaryMetricName}: ${(res.trainScorePrimary * (taskType === 'classification' ? 100 : 1)).toFixed(1)}${taskType === 'classification' ? '%' : ''} vs Test ${res.primaryMetricName}: ${(res.testScorePrimary * (taskType === 'classification' ? 100 : 1)).toFixed(1)}${taskType === 'classification' ? '%' : ''} (gap: ${(gap * (taskType === 'classification' ? 100 : 1)).toFixed(1)}${taskType === 'classification' ? ' pts' : ''}).`,
          explanation:
            'A large drop between training and testing performance indicates the model memorized training noise instead of learning generalizable decision rules.',
          recommendation:
            res.algorithmId === 'decision_tree'
              ? 'Switch to Random Forest or Gradient Boosting, limit maximum tree depth, or increase sample size.'
              : 'Increase L2 regularization, remove noisy/high-cardinality features, or gather more training records.',
        });
      }

      const underfitThreshold = taskType === 'classification' ? 0.65 : 0.4;
      if (
        res.trainScorePrimary < underfitThreshold &&
        res.testScorePrimary < underfitThreshold &&
        gap <= 0.08
      ) {
        findings.push({
          id: nextId('underfit'),
          category: 'Underfitting',
          severity: 'warning',
          title: `Underfitting Observed in ${res.algorithmName}`,
          affectedTarget: res.algorithmName,
          evidence: `Both Train (${res.trainScorePrimary.toFixed(3)}) and Test (${res.testScorePrimary.toFixed(3)}) ${res.primaryMetricName} scores are low with minimal gap.`,
          explanation:
            'The model is too constrained or lacks expressive features to capture the underlying signal in both training and test data.',
          recommendation:
            'Compare against non-linear tree/ensemble models (Random Forest, Gradient Boosting) or engineer interaction/polynomial features.',
        });
      }
    }

    // Poor Performance vs Baseline
    if (taskType === 'classification' && res.testClassification) {
      const acc = res.testClassification.accuracy;
      if (acc <= baselineScore + 0.02) {
        findings.push({
          id: nextId('perf'),
          category: 'Model Performance',
          severity: 'critical',
          title: `${res.algorithmName} Barely Exceeds Majority-Class Baseline`,
          affectedTarget: res.algorithmName,
          evidence: `Test Accuracy = ${(acc * 100).toFixed(1)}% vs Majority-Class Dummy Baseline = ${(baselineScore * 100).toFixed(1)}%.`,
          explanation:
            'Performing near or below a trivial majority-class guess means the model is not extracting useful discriminative signal from the selected features.',
          recommendation:
            'Inspect feature correlations, verify target labels are clean, and check whether critical domain features are missing from the dataset.',
        });
      }

      // Confusion error pattern
      const cm = res.testClassification.confusionMatrix;
      const labels = res.testClassification.labels;
      let maxErr = 0;
      let errPair: [string, string] | null = null;
      for (let r = 0; r < cm.length; r++) {
        for (let c = 0; c < cm.length; c++) {
          if (r !== c && cm[r][c] > maxErr) {
            maxErr = cm[r][c];
            errPair = [labels[r], labels[c]];
          }
        }
      }
      if (maxErr >= 2 && errPair) {
        findings.push({
          id: nextId('err'),
          category: 'Error Pattern',
          severity: 'nominal',
          title: `Primary Confusion Pair in ${res.algorithmName}`,
          affectedTarget: res.algorithmName,
          evidence: `${maxErr} test instance(s) of actual "${errPair[0]}" were misclassified as "${errPair[1]}".`,
          explanation:
            'Examining the highest-frequency off-diagonal cell in the confusion matrix reveals which classes share overlapping feature distributions.',
          recommendation:
            'Inspect the misclassified samples table in Performance Comparison to identify distinguishing attributes between these two classes.',
        });
      }
    } else if (taskType === 'regression' && res.testRegression) {
      if (res.testRegression.r2 < 0) {
        findings.push({
          id: nextId('perf'),
          category: 'Model Performance',
          severity: 'critical',
          title: `${res.algorithmName} Underperforms Mean Baseline (Negative R²)`,
          affectedTarget: res.algorithmName,
          evidence: `Test R² = ${res.testRegression.r2.toFixed(3)}, RMSE = ${res.testRegression.rmse.toFixed(3)}.`,
          explanation:
            'A negative R² score means the model predictions have larger squared error than simply predicting the average target value for every sample.',
          recommendation:
            'Check for extreme target outliers, verify numeric formatting, or switch to Random Forest / Gradient Boosting.',
        });
      }
    }
  }

  // Add a positive nominal summary if no critical/warning issues exist
  const hasAlerts = findings.some((f) => f.severity === 'critical' || f.severity === 'warning');
  if (!hasAlerts) {
    findings.push({
      id: nextId('clean'),
      category: 'Model Performance',
      severity: 'nominal',
      title: 'Healthy Validation & Data Hygiene Profile',
      affectedTarget: 'Evaluation Pipeline',
      evidence: `No overfitting (>10pt gap), critical leakage, or severe imbalance flagged across ${results.length} evaluated model(s).`,
      explanation:
        'Training and test metrics remain well-aligned and preprocessing parameters were fitted strictly on the training split.',
      recommendation:
        'Proceed to AI Analysis for deeper feature interpretation and export a reproducible evaluation report.',
    });
  }

  // Sort: critical -> warning -> nominal
  const order: Record<DiagnosticFinding['severity'], number> = {
    critical: 0,
    warning: 1,
    nominal: 2,
  };
  findings.sort((a, b) => order[a.severity] - order[b.severity]);

  return findings;
}
