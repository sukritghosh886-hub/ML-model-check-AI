export type TaskType = 'classification' | 'regression';

export type ColumnType = 'numeric' | 'categorical';

export interface ColumnProfile {
  name: string;
  type: ColumnType;
  nonNullCount: number;
  missingCount: number;
  missingPct: number;
  uniqueCount: number;
  // Numeric statistics
  mean?: number;
  std?: number;
  min?: number;
  q25?: number;
  median?: number;
  q75?: number;
  max?: number;
  skewness?: number;
  // Categorical statistics
  topValues?: Array<{ value: string; count: number; pct: number }>;
  isConstant: boolean;
  isLikelyId: boolean;
}

export interface ParsedDataset {
  fileName: string;
  rows: Record<string, string>[];
  columns: string[];
  rowCount: number;
  duplicateRowCount: number;
  totalMissingCells: number;
  totalMissingPct: number;
  profiles: ColumnProfile[];
}

export type AlgorithmId =
  | 'linear_regression'
  | 'logistic_regression'
  | 'decision_tree'
  | 'random_forest'
  | 'knn'
  | 'svm'
  | 'naive_bayes'
  | 'gradient_boosting';

export interface AlgorithmDefinition {
  id: AlgorithmId;
  name: string;
  shortName: string;
  supportsClassification: boolean;
  supportsRegression: boolean;
  supportsProbability: boolean;
  supportsFeatureImportance: boolean;
  description: string;
  strengths: string;
  watchouts: string;
}

export interface ClassificationMetrics {
  accuracy: number;
  precisionMacro: number;
  recallMacro: number;
  f1Macro: number;
  precisionWeighted: number;
  recallWeighted: number;
  f1Weighted: number;
  rocAuc: number | null;
  rocCurve?: Array<{ fpr: number; tpr: number }>;
  labels: string[];
  confusionMatrix: number[][];
  perClass: Array<{
    label: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }>;
}

export interface RegressionMetrics {
  mae: number;
  mse: number;
  rmse: number;
  r2: number;
  meanResidual: number;
  maxAbsError: number;
}

export interface SamplePrediction {
  rowIndex: number;
  actual: string | number;
  predicted: string | number;
  probability?: number;
  residual?: number;
  isCorrect?: boolean;
}

export interface FeatureImportanceEntry {
  feature: string;
  importance: number; // Normalized 0..1
}

export interface ModelEvaluationResult {
  algorithmId: AlgorithmId | 'external_csv';
  algorithmName: string;
  taskType: TaskType;
  trainScorePrimary: number;
  testScorePrimary: number;
  primaryMetricName: string;
  trainClassification?: ClassificationMetrics;
  testClassification?: ClassificationMetrics;
  trainRegression?: RegressionMetrics;
  testRegression?: RegressionMetrics;
  cvScores?: number[];
  cvMean?: number;
  cvStd?: number;
  featureImportances: FeatureImportanceEntry[];
  predictions: SamplePrediction[];
  trainingTimeMs: number;
  notes?: string;
}

export type DiagnosticSeverity = 'critical' | 'warning' | 'nominal';

export type DiagnosticCategory =
  | 'Overfitting'
  | 'Underfitting'
  | 'Data Leakage'
  | 'Class Imbalance'
  | 'Missing Values'
  | 'Data Quality'
  | 'Model Performance'
  | 'Error Pattern';

export interface DiagnosticFinding {
  id: string;
  category: DiagnosticCategory;
  severity: DiagnosticSeverity;
  title: string;
  affectedTarget: string;
  evidence: string;
  explanation: string;
  recommendation: string;
}

export interface ValidationConfig {
  testSize: number; // e.g. 0.2 or 0.3
  seed: number;
  stratified: boolean;
  crossValidationFolds: number; // 0 (disabled), 3, or 5
}

export interface EvaluationRun {
  id: string;
  timestamp: string;
  mode: 'internal_training' | 'external_predictions';
  datasetName: string;
  targetColumn: string;
  selectedFeatures: string[];
  taskType: TaskType;
  validation: ValidationConfig;
  rowCount: number;
  trainCount: number;
  testCount: number;
  baselineScore: number;
  baselineLabel: string;
  results: ModelEvaluationResult[];
  bestModel: ModelEvaluationResult | null;
  diagnostics: DiagnosticFinding[];
  leakageSuspects: Array<{ column: string; reason: string; score: number }>;
}

export interface AIReportData {
  datasetOverview: string;
  algorithmsTested: string;
  modelEvaluationResults: string;
  bestPerformingModel: string;
  modelWeaknesses: string;
  dataQualityProblems: string;
  recommendations: string[];
  finalConclusion: string;
}
