import React, { useState } from 'react';
import { CheckSquare, FileCheck2, Play, Square } from 'lucide-react';
import { ALGORITHMS } from '../ml/algorithms';
import type { AlgorithmId, ParsedDataset, TaskType, ValidationConfig } from '../ml/types';
import type { PageId } from './HomeDashboard';

interface ModelTestingLabProps {
  dataset: ParsedDataset | null;
  targetColumn: string;
  taskType: TaskType;
  selectedFeatures: string[];
  selectedAlgorithms: AlgorithmId[];
  validation: ValidationConfig;
  isEvaluating: boolean;
  evalError: string | null;
  onToggleAlgorithm: (id: AlgorithmId) => void;
  onSelectAllApplicable: () => void;
  onUpdateValidation: (next: ValidationConfig) => void;
  onRunInternalEvaluation: () => void;
  onRunExternalEvaluation: (params: {
    actualColumn: string;
    predictedColumn: string;
    probabilityColumn?: string;
    modelLabel: string;
    taskType: TaskType;
  }) => void;
  onNavigate: (page: PageId) => void;
}

export const ModelTestingLab: React.FC<ModelTestingLabProps> = ({
  dataset,
  targetColumn,
  taskType,
  selectedFeatures,
  selectedAlgorithms,
  validation,
  isEvaluating,
  evalError,
  onToggleAlgorithm,
  onSelectAllApplicable,
  onUpdateValidation,
  onRunInternalEvaluation,
  onRunExternalEvaluation,
  onNavigate,
}) => {
  const [labMode, setLabMode] = useState<'train' | 'external'>('train');
  const [actualCol, setActualCol] = useState('');
  const [predCol, setPredCol] = useState('');
  const [probCol, setProbCol] = useState('');
  const [extModelName, setExtModelName] = useState('External Python Model');
  const [extTaskType, setExtTaskType] = useState<TaskType>(taskType);

  if (!dataset) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center dark:border-slate-800 dark:bg-[#111827]">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
          Load a Dataset to Start Testing
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-slate-500 dark:text-slate-400">
          Upload a training CSV or an external prediction CSV on the Home Dashboard first.
        </p>
        <button
          type="button"
          onClick={() => onNavigate('home')}
          className="mt-5 inline-flex min-h-[44px] items-center rounded-lg bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
        >
          Go to Home Dashboard
        </button>
      </div>
    );
  }

  // Smart column pre-selection for external predictions tab
  const inferredActual =
    actualCol && dataset.columns.includes(actualCol)
      ? actualCol
      : dataset.columns.find((c) => /actual|true|label|target|y_true/i.test(c)) ||
        dataset.columns[0];
  const inferredPred =
    predCol && dataset.columns.includes(predCol)
      ? predCol
      : dataset.columns.find((c) => /pred|yhat|y_pred|output/i.test(c)) ||
        dataset.columns[Math.min(1, dataset.columns.length - 1)];
  const inferredProb =
    probCol && dataset.columns.includes(probCol)
      ? probCol
      : dataset.columns.find((c) => /prob|score|conf/i.test(c)) || '';

  return (
    <div className="space-y-6">
      {/* Mode Switcher: Browser ML Training vs External Python Prediction CSV */}
      <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#111827] sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            Evaluation Mode
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Train 8 algorithms in-browser or score exported prediction CSV files from external Python pipelines.
          </p>
        </div>

        <div className="flex rounded-lg bg-slate-100 p-1 dark:bg-slate-900">
          <button
            type="button"
            onClick={() => setLabMode('train')}
            className={`min-h-[40px] rounded-md px-3.5 text-xs font-medium transition-colors whitespace-nowrap ${
              labMode === 'train'
                ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-50'
                : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
            }`}
          >
            Browser ML Benchmark (8 Models)
          </button>
          <button
            type="button"
            onClick={() => setLabMode('external')}
            className={`min-h-[40px] rounded-md px-3.5 text-xs font-medium transition-colors whitespace-nowrap ${
              labMode === 'external'
                ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-50'
                : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
            }`}
          >
            External Prediction CSV
          </button>
        </div>
      </div>

      {labMode === 'train' ? (
        <>
          {/* Validation Configuration */}
          <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Validation &amp; Leakage-Free Split Protocol
            </h2>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Target: <span className="font-mono font-medium text-slate-800 dark:text-slate-200">{targetColumn}</span> · Task:{' '}
              <span className="capitalize font-medium text-slate-800 dark:text-slate-200">{taskType}</span> · Features:{' '}
              <span className="font-mono">{selectedFeatures.length}</span> · Imputation &amp; scaling are fit strictly on training folds.
            </p>

            <div className="mt-5 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label
                  htmlFor="test-split-select"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300"
                >
                  Train / Test Split
                </label>
                <select
                  id="test-split-select"
                  value={validation.testSize}
                  onChange={(e) =>
                    onUpdateValidation({ ...validation, testSize: Number(e.target.value) })
                  }
                  className="mt-1.5 block min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  <option value={0.2}>80% Train / 20% Test</option>
                  <option value={0.25}>75% Train / 25% Test</option>
                  <option value={0.3}>70% Train / 30% Test</option>
                </select>
              </div>

              <div>
                <label
                  htmlFor="cv-folds-select"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300"
                >
                  Cross-Validation
                </label>
                <select
                  id="cv-folds-select"
                  value={validation.crossValidationFolds}
                  onChange={(e) =>
                    onUpdateValidation({
                      ...validation,
                      crossValidationFolds: Number(e.target.value),
                    })
                  }
                  className="mt-1.5 block min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  <option value={5}>5-Fold Cross-Validation</option>
                  <option value={3}>3-Fold Cross-Validation</option>
                  <option value={0}>Holdout Split Only</option>
                </select>
              </div>

              <div>
                <label
                  htmlFor="seed-input"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300"
                >
                  Reproducible Seed
                </label>
                <input
                  id="seed-input"
                  type="number"
                  value={validation.seed}
                  onChange={(e) =>
                    onUpdateValidation({
                      ...validation,
                      seed: Number(e.target.value) || 42,
                    })
                  }
                  className="mt-1.5 block min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                />
              </div>

              <div className="flex flex-col justify-end">
                <button
                  type="button"
                  disabled={taskType !== 'classification'}
                  onClick={() =>
                    onUpdateValidation({ ...validation, stratified: !validation.stratified })
                  }
                  className="flex min-h-[44px] items-center justify-between rounded-lg border border-slate-300 px-3 text-xs font-medium text-slate-800 disabled:opacity-50 dark:border-slate-700 dark:text-slate-200"
                >
                  <span>Stratified Split</span>
                  <span className="font-mono text-blue-700 dark:text-blue-400">
                    {taskType === 'classification'
                      ? validation.stratified
                        ? 'ON'
                        : 'OFF'
                      : 'N/A'}
                  </span>
                </button>
              </div>
            </div>
          </section>

          {/* Algorithm Selector Grid (All 8 Algorithms) */}
          <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Select Machine Learning Algorithms
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Algorithms inapplicable to {taskType} are disabled automatically.
                </p>
              </div>
              <button
                type="button"
                onClick={onSelectAllApplicable}
                className="min-h-[40px] rounded-lg border border-slate-300 px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
              >
                Select All Applicable
              </button>
            </div>

            <div className="mt-5 grid grid-cols-1 gap-3 md:grid-cols-2">
              {ALGORITHMS.map((algo) => {
                const applicable =
                  taskType === 'classification'
                    ? algo.supportsClassification
                    : algo.supportsRegression;
                const checked = applicable && selectedAlgorithms.includes(algo.id);

                return (
                  <button
                    key={algo.id}
                    type="button"
                    disabled={!applicable}
                    onClick={() => onToggleAlgorithm(algo.id)}
                    className={`flex items-start gap-3 rounded-lg border p-4 text-left transition-colors ${
                      !applicable
                        ? 'cursor-not-allowed border-slate-100 bg-slate-50/70 opacity-50 dark:border-slate-800/60 dark:bg-slate-900/30'
                        : checked
                        ? 'border-blue-600 bg-blue-50/40 dark:border-blue-500 dark:bg-blue-950/20'
                        : 'border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700'
                    }`}
                  >
                    <div className="mt-0.5 shrink-0">
                      {checked ? (
                        <CheckSquare className="h-5 w-5 text-blue-600 dark:text-blue-400" />
                      ) : (
                        <Square className="h-5 w-5 text-slate-400" />
                      )}
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                          {algo.name}
                        </span>
                        <span className="text-[11px] text-slate-500 dark:text-slate-400 whitespace-nowrap">
                          {applicable
                            ? algo.supportsFeatureImportance
                              ? 'Feature Imp.'
                              : 'Distance / Bayes'
                            : taskType === 'classification'
                            ? 'Regression only'
                            : 'Classification only'}
                        </span>
                      </div>
                      <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                        {algo.description}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>

            {evalError && (
              <p className="mt-4 text-xs font-medium text-red-600 dark:text-red-400" role="alert">
                {evalError}
              </p>
            )}

            <div className="mt-6 flex flex-wrap items-center justify-between gap-4 border-t border-slate-100 pt-5 dark:border-slate-800">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                All training and cross-validation runs locally in your browser with zero external compute calls.
              </p>
              <button
                type="button"
                onClick={onRunInternalEvaluation}
                disabled={isEvaluating}
                className="inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-blue-700 px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-blue-800 disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                <Play className="h-4 w-4" />
                {isEvaluating ? 'Evaluating Models...' : 'Train & Evaluate Selected Models'}
              </button>
            </div>
          </section>
        </>
      ) : (
        /* External Python Model Prediction CSV Evaluator */
        <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
          <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            Evaluate External Python / Scikit-Learn Predictions
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
            Because browsers cannot safely execute arbitrary Python pickle files, export your model test predictions as a CSV containing actual and predicted columns and evaluate them here.
          </p>

          <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Model Label
              </label>
              <input
                type="text"
                value={extModelName}
                onChange={(e) => setExtModelName(e.target.value)}
                className="mt-1.5 block min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Task Type
              </label>
              <select
                value={extTaskType}
                onChange={(e) => setExtTaskType(e.target.value as TaskType)}
                className="mt-1.5 block min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              >
                <option value="classification">Classification</option>
                <option value="regression">Regression</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Actual / Ground Truth Column
              </label>
              <select
                value={inferredActual}
                onChange={(e) => setActualCol(e.target.value)}
                className="mt-1.5 block min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              >
                {dataset.columns.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Predicted Output Column
              </label>
              <select
                value={inferredPred}
                onChange={(e) => setPredCol(e.target.value)}
                className="mt-1.5 block min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              >
                {dataset.columns.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>

            {extTaskType === 'classification' && (
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Positive Class Probability Column (Optional, for ROC-AUC)
                </label>
                <select
                  value={inferredProb}
                  onChange={(e) => setProbCol(e.target.value)}
                  className="mt-1.5 block min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  <option value="">None</option>
                  {dataset.columns.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {evalError && (
            <p className="mt-4 text-xs font-medium text-red-600 dark:text-red-400" role="alert">
              {evalError}
            </p>
          )}

          <div className="mt-6 flex justify-end border-t border-slate-100 pt-5 dark:border-slate-800">
            <button
              type="button"
              onClick={() =>
                onRunExternalEvaluation({
                  actualColumn: inferredActual,
                  predictedColumn: inferredPred,
                  probabilityColumn: inferredProb || undefined,
                  modelLabel: extModelName,
                  taskType: extTaskType,
                })
              }
              className="inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-blue-700 px-5 py-2.5 text-sm font-medium text-white hover:bg-blue-800 whitespace-nowrap"
            >
              <FileCheck2 className="h-4 w-4" />
              Score Prediction CSV
            </button>
          </div>
        </section>
      )}
    </div>
  );
};
