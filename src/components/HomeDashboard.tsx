import React, { useRef, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  FlaskConical,
  ShieldAlert,
  Sparkles,
  Upload,
} from 'lucide-react';
import { SAMPLE_DATASETS } from '../ml/sampleDatasets';
import type { EvaluationRun, ParsedDataset, TaskType } from '../ml/types';

export type PageId =
  | 'home'
  | 'explorer'
  | 'lab'
  | 'comparison'
  | 'diagnostics'
  | 'ai-analysis'
  | 'reports';

interface HomeDashboardProps {
  dataset: ParsedDataset | null;
  targetColumn: string;
  taskType: TaskType;
  evaluationRun: EvaluationRun | null;
  onCsvFile: (file: File) => void;
  onLoadSample: (sampleId: string) => void;
  onNavigate: (page: PageId) => void;
  onQuickBenchmark: () => void;
  isEvaluating: boolean;
  uploadError: string | null;
}

export const HomeDashboard: React.FC<HomeDashboardProps> = ({
  dataset,
  targetColumn,
  taskType,
  evaluationRun,
  onCsvFile,
  onLoadSample,
  onNavigate,
  onQuickBenchmark,
  isEvaluating,
  uploadError,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onCsvFile(file);
  };

  const criticalCount =
    evaluationRun?.diagnostics.filter((d) => d.severity === 'critical').length ?? 0;
  const warningCount =
    evaluationRun?.diagnostics.filter((d) => d.severity === 'warning').length ?? 0;

  return (
    <div className="space-y-8">
      {/* Hero Workspace Intro + Upload Dropzone */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-stretch">
        <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827] lg:col-span-7">
          <div>
            <p className="text-xs font-medium tracking-wide text-blue-700 dark:text-blue-400">
              Browser-Side Evaluation &amp; Diagnostics
            </p>
            <h1 className="mt-2 text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50 sm:text-3xl [text-wrap:balance]">
              Evaluate, compare, and audit machine learning models with zero fabricated metrics.
            </h1>
            <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-600 dark:text-slate-300">
              Upload any tabular CSV dataset to train and benchmark eight algorithms directly in your browser using leakage-free preprocessing and stratified validation—or upload exported predictions from Python (scikit-learn, XGBoost, PyTorch) for instant error analysis.
            </p>
          </div>

          <div className="mt-6 flex flex-wrap items-center gap-3 pt-4 border-t border-slate-100 dark:border-slate-800">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-blue-700 px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-blue-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 whitespace-nowrap shrink-0"
            >
              <Upload className="h-4 w-4" />
              Upload CSV Dataset
            </button>

            {dataset && (
              <button
                type="button"
                onClick={onQuickBenchmark}
                disabled={isEvaluating}
                className="inline-flex min-h-[44px] items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
              >
                <FlaskConical className="h-4 w-4" />
                {isEvaluating ? 'Running Benchmark...' : 'Run All Models'}
              </button>
            )}

            {evaluationRun && (
              <button
                type="button"
                onClick={() => onNavigate('ai-analysis')}
                className="inline-flex min-h-[44px] items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium text-blue-700 transition-colors hover:bg-blue-50 dark:text-blue-400 dark:hover:bg-blue-950/50 whitespace-nowrap shrink-0"
              >
                <Sparkles className="h-4 w-4" />
                Open AI Analysis
                <ArrowRight className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        {/* CSV Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`flex flex-col justify-center rounded-xl border-2 border-dashed p-6 text-center transition-colors lg:col-span-5 ${
            isDragging
              ? 'border-blue-600 bg-blue-50/70 dark:border-blue-400 dark:bg-blue-950/30'
              : 'border-slate-300 bg-white dark:border-slate-700 dark:bg-[#111827]'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onCsvFile(file);
              e.target.value = '';
            }}
          />
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-lg bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-200">
            <FileSpreadsheet className="h-6 w-6" />
          </div>
          <h2 className="mt-4 text-base font-semibold text-slate-900 dark:text-slate-100">
            Drop CSV File Here
          </h2>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
            Supports raw training datasets (auto-detects numeric &amp; categorical columns) or external model prediction files containing actual and predicted columns.
          </p>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="mx-auto mt-4 inline-flex min-h-[44px] items-center justify-center rounded-lg border border-slate-300 px-4 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            Browse Local File (.csv)
          </button>
          {uploadError && (
            <p className="mt-3 text-xs font-medium text-red-600 dark:text-red-400" role="alert">
              {uploadError}
            </p>
          )}
        </div>
      </section>

      {/* Active Workspace KPI Strip */}
      <section className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#111827]">
          <p className="text-xs text-slate-500 dark:text-slate-400">Active Dataset</p>
          <p className="mt-1.5 truncate text-base font-semibold text-slate-900 dark:text-slate-100">
            {dataset ? dataset.fileName : 'None loaded'}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
            {dataset ? `${dataset.rowCount} rows · ${dataset.columns.length} cols` : 'Select a sample or CSV'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#111827]">
          <p className="text-xs text-slate-500 dark:text-slate-400">Target &amp; Task</p>
          <p className="mt-1.5 truncate text-base font-semibold text-slate-900 dark:text-slate-100">
            {dataset ? targetColumn : '—'}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400 capitalize">
            {dataset ? `${taskType} · ${dataset.totalMissingPct.toFixed(1)}% missing` : 'Awaiting schema'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#111827]">
          <p className="text-xs text-slate-500 dark:text-slate-400">Best Model</p>
          <p className="mt-1.5 truncate text-base font-semibold text-slate-900 dark:text-slate-100">
            {evaluationRun?.bestModel ? evaluationRun.bestModel.algorithmName : 'Not run yet'}
          </p>
          <p className="mt-1 text-xs text-blue-700 dark:text-blue-400 font-mono tabular-nums">
            {evaluationRun?.bestModel
              ? `${evaluationRun.bestModel.primaryMetricName}: ${
                  evaluationRun.taskType === 'classification'
                    ? `${(evaluationRun.bestModel.testScorePrimary * 100).toFixed(1)}%`
                    : evaluationRun.bestModel.testScorePrimary.toFixed(3)
                }`
              : 'Run Model Lab to score'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#111827]">
          <p className="text-xs text-slate-500 dark:text-slate-400">Diagnostics Health</p>
          <p className="mt-1.5 text-base font-semibold text-slate-900 dark:text-slate-100 font-mono tabular-nums">
            {evaluationRun
              ? criticalCount > 0
                ? `${criticalCount} Critical`
                : warningCount > 0
                ? `${warningCount} Warnings`
                : 'Nominal'
              : '—'}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            {evaluationRun
              ? `${evaluationRun.results.length} model(s) audited`
              : 'Leakage & overfit checks'}
          </p>
        </div>
      </section>

      {/* Benchmark Sample Datasets */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
              Ready-to-Test Benchmark Datasets
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Load a curated dataset to inspect missing value handling, leakage detection, class imbalance, or external prediction CSV evaluation.
            </p>
          </div>
          {dataset && (
            <button
              type="button"
              onClick={() => onNavigate('explorer')}
              className="inline-flex min-h-[40px] items-center gap-1.5 text-xs font-medium text-blue-700 hover:underline dark:text-blue-400 whitespace-nowrap shrink-0"
            >
              Inspect Active Dataset
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
          {SAMPLE_DATASETS.map((sample) => {
            const isActive = dataset?.fileName === `${sample.id}.csv`;
            return (
              <div
                key={sample.id}
                className={`flex flex-col justify-between rounded-lg border p-4 transition-colors ${
                  isActive
                    ? 'border-blue-600 bg-blue-50/40 dark:border-blue-500 dark:bg-blue-950/20'
                    : 'border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700'
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                      {sample.name}
                    </h3>
                    <span className="text-xs font-medium text-slate-500 dark:text-slate-400 whitespace-nowrap shrink-0">
                      {sample.kind === 'external_predictions'
                        ? 'External Predictions'
                        : sample.kind === 'classification'
                        ? 'Classification'
                        : 'Regression'}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                    {sample.description}
                  </p>
                </div>

                <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 dark:border-slate-800">
                  <span className="text-xs text-slate-500 dark:text-slate-400 font-mono">
                    target: {sample.targetColumn}
                  </span>
                  <button
                    type="button"
                    onClick={() => onLoadSample(sample.id)}
                    className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium text-blue-700 transition-colors hover:bg-blue-50 dark:text-blue-400 dark:hover:bg-blue-950/50 whitespace-nowrap shrink-0"
                  >
                    {isActive ? (
                      <>
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Loaded
                      </>
                    ) : (
                      <>
                        <Database className="h-3.5 w-3.5" />
                        Load Dataset
                      </>
                    )}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Workflow Overview */}
      {evaluationRun && (
        <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
                Latest Evaluation Snapshot
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {evaluationRun.datasetName} · {evaluationRun.results.length} model(s) ·{' '}
                {evaluationRun.rowCount} valid rows · Baseline: {evaluationRun.baselineLabel}
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => onNavigate('comparison')}
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
              >
                View Charts
              </button>
              <button
                type="button"
                onClick={() => onNavigate('diagnostics')}
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
              >
                <ShieldAlert className="h-3.5 w-3.5" />
                Inspect Diagnostics
              </button>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
