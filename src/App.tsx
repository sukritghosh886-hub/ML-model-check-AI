import React, { useEffect, useState } from 'react';
import {
  BarChart3,
  Database,
  FileDown,
  FlaskConical,
  Home,
  Menu,
  Moon,
  ShieldAlert,
  Sparkles,
  Sun,
  X,
} from 'lucide-react';
import { AIAnalysis } from './components/AIAnalysis';
import { DatasetExplorer } from './components/DatasetExplorer';
import { DownloadableReports } from './components/DownloadableReports';
import { HomeDashboard, type PageId } from './components/HomeDashboard';
import { ModelDiagnostics } from './components/ModelDiagnostics';
import { ModelTestingLab } from './components/ModelTestingLab';
import { PerformanceComparison } from './components/PerformanceComparison';
import { ALGORITHMS } from './ml/algorithms';
import { inferTaskType, parseCsvString } from './ml/csvProcessor';
import { evaluateExternalPredictions, runFullEvaluation } from './ml/evaluator';
import { SAMPLE_DATASETS } from './ml/sampleDatasets';
import type {
  AIReportData,
  AlgorithmId,
  EvaluationRun,
  ParsedDataset,
  TaskType,
  ValidationConfig,
} from './ml/types';

interface NavItem {
  id: PageId;
  label: string;
  shortLabel: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'home', label: 'Home Dashboard', shortLabel: 'Home', icon: Home },
  { id: 'explorer', label: 'Dataset Explorer', shortLabel: 'Data', icon: Database },
  { id: 'lab', label: 'Model Testing Lab', shortLabel: 'Lab', icon: FlaskConical },
  { id: 'comparison', label: 'Performance Comparison', shortLabel: 'Compare', icon: BarChart3 },
  { id: 'diagnostics', label: 'Model Diagnostics', shortLabel: 'Audit', icon: ShieldAlert },
  { id: 'ai-analysis', label: 'AI Analysis', shortLabel: 'AI', icon: Sparkles },
  { id: 'reports', label: 'Downloadable Reports', shortLabel: 'Reports', icon: FileDown },
];

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('home');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [isDark, setIsDark] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    const saved = window.localStorage.getItem('mlmc-theme');
    if (saved === 'dark') return true;
    if (saved === 'light') return false;
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false;
  });

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
    window.localStorage.setItem('mlmc-theme', isDark ? 'dark' : 'light');
  }, [isDark]);

  const [dataset, setDataset] = useState<ParsedDataset | null>(null);
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [taskType, setTaskType] = useState<TaskType>('classification');
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [selectedAlgorithms, setSelectedAlgorithms] = useState<AlgorithmId[]>([
    'logistic_regression',
    'decision_tree',
    'random_forest',
    'knn',
    'svm',
    'naive_bayes',
    'gradient_boosting',
  ]);
  const [validation, setValidation] = useState<ValidationConfig>({
    testSize: 0.2,
    seed: 42,
    stratified: true,
    crossValidationFolds: 5,
  });

  const [evaluationRun, setEvaluationRun] = useState<EvaluationRun | null>(null);
  const [aiReport, setAiReport] = useState<AIReportData | null>(null);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);

  const initializeDataset = (parsed: ParsedDataset, preferredTarget?: string) => {
    const defaultTarget =
      preferredTarget && parsed.columns.includes(preferredTarget)
        ? preferredTarget
        : parsed.columns[parsed.columns.length - 1];
    const inferredTask = inferTaskType(parsed, defaultTarget);
    const safeFeatures = parsed.profiles
      .filter((p) => p.name !== defaultTarget && !p.isLikelyId && !p.isConstant)
      .map((p) => p.name);

    const applicableAlgos = ALGORITHMS.filter((a) =>
      inferredTask === 'classification' ? a.supportsClassification : a.supportsRegression
    ).map((a) => a.id);

    setDataset(parsed);
    setTargetColumn(defaultTarget);
    setTaskType(inferredTask);
    setSelectedFeatures(
      safeFeatures.length > 0
        ? safeFeatures
        : parsed.columns.filter((c) => c !== defaultTarget)
    );
    setSelectedAlgorithms(applicableAlgos);
    setEvaluationRun(null);
    setAiReport(null);
    setUploadError(null);
    setEvalError(null);

    return { defaultTarget, inferredTask, safeFeatures, applicableAlgos };
  };

  // Load initial Heart Risk benchmark dataset + run real client-side evaluation once on mount
  useEffect(() => {
    const sample = SAMPLE_DATASETS[0];
    if (!sample) return;
    try {
      const parsed = parseCsvString(sample.csvText, `${sample.id}.csv`);
      const init = initializeDataset(parsed, sample.targetColumn);
      const run = runFullEvaluation({
        dataset: parsed,
        targetColumn: init.defaultTarget,
        selectedFeatures: init.safeFeatures,
        taskType: init.inferredTask,
        selectedAlgorithms: init.applicableAlgos,
        validation: { testSize: 0.2, seed: 42, stratified: true, crossValidationFolds: 5 },
      });
      setEvaluationRun(run);
    } catch {
      // Safe fallback if initial parse ever fails
    }
  }, []);

  const handleCsvFile = async (file: File) => {
    setUploadError(null);
    if (!file.name.toLowerCase().endsWith('.csv') && file.type !== 'text/csv') {
      setUploadError('Please upload a valid .csv file.');
      return;
    }
    try {
      const text = await file.text();
      const parsed = parseCsvString(text, file.name);
      initializeDataset(parsed);
      setActivePage('explorer');
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to parse CSV file.');
    }
  };

  const handleLoadSample = (sampleId: string) => {
    const sample = SAMPLE_DATASETS.find((s) => s.id === sampleId);
    if (!sample) return;
    setUploadError(null);
    try {
      const parsed = parseCsvString(sample.csvText, `${sample.id}.csv`);
      const init = initializeDataset(parsed, sample.targetColumn);
      if (sample.kind === 'external_predictions') {
        const extRun = evaluateExternalPredictions({
          dataset: parsed,
          actualColumn: 'actual_label',
          predictedColumn: 'predicted_label',
          probabilityColumn: 'prob_positive',
          modelLabel: 'External Scikit-Learn Classifier',
          taskType: 'classification',
        });
        setEvaluationRun(extRun);
        setActivePage('comparison');
      } else {
        const run = runFullEvaluation({
          dataset: parsed,
          targetColumn: init.defaultTarget,
          selectedFeatures: init.safeFeatures,
          taskType: init.inferredTask,
          selectedAlgorithms: init.applicableAlgos,
          validation,
        });
        setEvaluationRun(run);
        setActivePage('explorer');
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Failed to load sample dataset.');
    }
  };

  const handleChangeTarget = (col: string) => {
    if (!dataset) return;
    const nextTask = inferTaskType(dataset, col);
    const safeFeatures = dataset.profiles
      .filter((p) => p.name !== col && !p.isLikelyId && !p.isConstant)
      .map((p) => p.name);
    const applicableAlgos = ALGORITHMS.filter((a) =>
      nextTask === 'classification' ? a.supportsClassification : a.supportsRegression
    ).map((a) => a.id);

    setTargetColumn(col);
    setTaskType(nextTask);
    setSelectedFeatures(
      safeFeatures.length > 0 ? safeFeatures : dataset.columns.filter((c) => c !== col)
    );
    setSelectedAlgorithms(applicableAlgos);
  };

  const handleChangeTaskType = (nextTask: TaskType) => {
    setTaskType(nextTask);
    const applicableAlgos = ALGORITHMS.filter((a) =>
      nextTask === 'classification' ? a.supportsClassification : a.supportsRegression
    ).map((a) => a.id);
    setSelectedAlgorithms(applicableAlgos);
  };

  const handleToggleFeature = (col: string) => {
    setSelectedFeatures((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const handleSelectAllValidFeatures = () => {
    if (!dataset) return;
    const safe = dataset.profiles
      .filter((p) => p.name !== targetColumn && !p.isLikelyId && !p.isConstant)
      .map((p) => p.name);
    setSelectedFeatures(safe);
  };

  const handleToggleAlgorithm = (id: AlgorithmId) => {
    setSelectedAlgorithms((prev) =>
      prev.includes(id) ? prev.filter((a) => a !== id) : [...prev, id]
    );
  };

  const handleSelectAllApplicable = () => {
    const applicable = ALGORITHMS.filter((a) =>
      taskType === 'classification' ? a.supportsClassification : a.supportsRegression
    ).map((a) => a.id);
    setSelectedAlgorithms(applicable);
  };

  const executeInternalBenchmark = (navigateToComparison = true) => {
    if (!dataset) return;
    setIsEvaluating(true);
    setEvalError(null);
    setAiReport(null);

    // Yield briefly to allow loading UI state to paint before synchronous ML execution
    setTimeout(() => {
      try {
        const run = runFullEvaluation({
          dataset,
          targetColumn,
          selectedFeatures,
          taskType,
          selectedAlgorithms,
          validation,
        });
        setEvaluationRun(run);
        if (navigateToComparison) setActivePage('comparison');
      } catch (err) {
        setEvalError(err instanceof Error ? err.message : 'Evaluation failed.');
      } finally {
        setIsEvaluating(false);
      }
    }, 30);
  };

  const handleExternalEvaluation = (params: {
    actualColumn: string;
    predictedColumn: string;
    probabilityColumn?: string;
    modelLabel: string;
    taskType: TaskType;
  }) => {
    if (!dataset) return;
    setEvalError(null);
    setAiReport(null);
    try {
      const run = evaluateExternalPredictions({
        dataset,
        ...params,
      });
      setEvaluationRun(run);
      setActivePage('comparison');
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : 'External prediction evaluation failed.');
    }
  };

  const activeNavItem = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-[#090D16] dark:text-slate-100">
      <div className="flex min-h-screen">
        {/* Desktop Sidebar Navigation (256px) */}
        <aside className="no-print hidden w-64 shrink-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F1623] lg:flex">
          <div className="flex h-16 items-center border-b border-slate-200 px-6 dark:border-slate-800">
            <span className="font-display text-base font-bold tracking-tight text-slate-900 dark:text-slate-50 whitespace-nowrap">
              ML Model Checker AI
            </span>
          </div>

          <nav className="flex-1 space-y-1 p-4" aria-label="Main navigation">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActivePage(item.id)}
                  className={`flex min-h-[44px] w-full items-center gap-3 rounded-lg px-3.5 text-left text-sm font-medium transition-colors whitespace-nowrap ${
                    isActive
                      ? 'bg-blue-50 text-blue-700 dark:bg-blue-950/60 dark:text-blue-300'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800/70 dark:hover:text-slate-50'
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="border-t border-slate-200 p-5 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
            <p className="font-medium text-slate-700 dark:text-slate-300">Active Workspace</p>
            <p className="mt-1 truncate font-mono">
              {dataset ? dataset.fileName : 'No dataset loaded'}
            </p>
            {evaluationRun?.bestModel && (
              <p className="mt-1 truncate text-blue-700 dark:text-blue-400">
                Top: {evaluationRun.bestModel.algorithmName}
              </p>
            )}
          </div>
        </aside>

        {/* Main Viewport Column */}
        <div className="flex min-w-0 flex-1 flex-col pb-20 lg:pb-0">
          {/* Top Bar (Single Row, Clean Breadcrumb + Theme Toggle + Primary CTA) */}
          <header className="no-print sticky top-0 z-30 flex h-14 items-center justify-between gap-4 border-b border-slate-200 bg-white/95 px-4 backdrop-blur-md dark:border-slate-800 dark:bg-[#0F1623]/95 sm:px-6 lg:h-16">
            <div className="flex min-w-0 items-center gap-2 text-sm">
              <span className="font-display font-bold text-slate-900 dark:text-slate-50 lg:hidden whitespace-nowrap">
                ML Checker AI
              </span>
              <span className="text-slate-300 dark:text-slate-700 lg:hidden">/</span>
              <span className="hidden text-slate-500 dark:text-slate-400 lg:inline whitespace-nowrap">
                Workspace
              </span>
              <span className="hidden text-slate-300 dark:text-slate-700 lg:inline">/</span>
              <h1 className="truncate font-semibold text-slate-900 dark:text-slate-100">
                {activeNavItem.label}
              </h1>
            </div>

            <div className="flex items-center gap-2.5 shrink-0">
              <button
                type="button"
                onClick={() => setIsDark((d) => !d)}
                aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
                className="inline-flex min-h-[40px] min-w-[40px] items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
              </button>

              {dataset && (
                <button
                  type="button"
                  onClick={() => executeInternalBenchmark(true)}
                  disabled={isEvaluating}
                  className="hidden min-h-[40px] items-center gap-2 rounded-lg bg-blue-700 px-3.5 text-xs font-medium text-white transition-colors hover:bg-blue-800 disabled:opacity-50 sm:inline-flex whitespace-nowrap shrink-0"
                >
                  <FlaskConical className="h-3.5 w-3.5" />
                  {isEvaluating ? 'Running...' : 'Run Benchmark'}
                </button>
              )}
            </div>
          </header>

          {/* Main Content Area */}
          <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
            {activePage === 'home' && (
              <HomeDashboard
                dataset={dataset}
                targetColumn={targetColumn}
                taskType={taskType}
                evaluationRun={evaluationRun}
                onCsvFile={handleCsvFile}
                onLoadSample={handleLoadSample}
                onNavigate={setActivePage}
                onQuickBenchmark={() => executeInternalBenchmark(true)}
                isEvaluating={isEvaluating}
                uploadError={uploadError}
              />
            )}

            {activePage === 'explorer' && (
              <DatasetExplorer
                dataset={dataset}
                targetColumn={targetColumn}
                taskType={taskType}
                selectedFeatures={selectedFeatures}
                onChangeTarget={handleChangeTarget}
                onChangeTaskType={handleChangeTaskType}
                onToggleFeature={handleToggleFeature}
                onSelectAllValidFeatures={handleSelectAllValidFeatures}
                onNavigate={setActivePage}
              />
            )}

            {activePage === 'lab' && (
              <ModelTestingLab
                dataset={dataset}
                targetColumn={targetColumn}
                taskType={taskType}
                selectedFeatures={selectedFeatures}
                selectedAlgorithms={selectedAlgorithms}
                validation={validation}
                isEvaluating={isEvaluating}
                evalError={evalError}
                onToggleAlgorithm={handleToggleAlgorithm}
                onSelectAllApplicable={handleSelectAllApplicable}
                onUpdateValidation={setValidation}
                onRunInternalEvaluation={() => executeInternalBenchmark(true)}
                onRunExternalEvaluation={handleExternalEvaluation}
                onNavigate={setActivePage}
              />
            )}

            {activePage === 'comparison' && (
              <PerformanceComparison
                evaluationRun={evaluationRun}
                isDark={isDark}
                onNavigate={setActivePage}
              />
            )}

            {activePage === 'diagnostics' && (
              <ModelDiagnostics evaluationRun={evaluationRun} onNavigate={setActivePage} />
            )}

            {activePage === 'ai-analysis' && (
              <AIAnalysis
                dataset={dataset}
                evaluationRun={evaluationRun}
                aiReport={aiReport}
                onSaveAiReport={setAiReport}
                onNavigate={setActivePage}
              />
            )}

            {activePage === 'reports' && (
              <DownloadableReports
                dataset={dataset}
                evaluationRun={evaluationRun}
                aiReport={aiReport}
                onNavigate={setActivePage}
              />
            )}
          </main>
        </div>
      </div>

      {/* Android-First Mobile Bottom Navigation Bar */}
      <nav
        aria-label="Mobile navigation"
        className="no-print fixed bottom-0 left-0 right-0 z-40 grid h-16 grid-cols-5 border-t border-slate-200 bg-white/95 backdrop-blur-md dark:border-slate-800 dark:bg-[#0F1623]/95 lg:hidden"
      >
        {[
          NAV_ITEMS[0],
          NAV_ITEMS[1],
          NAV_ITEMS[2],
          NAV_ITEMS[3],
        ].map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                setActivePage(item.id);
                setMobileMenuOpen(false);
              }}
              className={`flex min-h-[48px] flex-col items-center justify-center gap-0.5 text-[11px] font-medium ${
                isActive
                  ? 'text-blue-700 dark:text-blue-400'
                  : 'text-slate-500 dark:text-slate-400'
              }`}
            >
              <Icon className="h-5 w-5" />
              <span>{item.shortLabel}</span>
            </button>
          );
        })}

        <button
          type="button"
          onClick={() => setMobileMenuOpen((v) => !v)}
          className={`flex min-h-[48px] flex-col items-center justify-center gap-0.5 text-[11px] font-medium ${
            ['diagnostics', 'ai-analysis', 'reports'].includes(activePage)
              ? 'text-blue-700 dark:text-blue-400'
              : 'text-slate-500 dark:text-slate-400'
          }`}
        >
          <Menu className="h-5 w-5" />
          <span>More</span>
        </button>
      </nav>

      {/* Mobile Bottom Sheet for All 7 Pages */}
      {mobileMenuOpen && (
        <div
          className="no-print fixed inset-0 z-50 flex items-end bg-black/50 backdrop-blur-xs lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        >
          <div
            className="w-full rounded-t-2xl border-t border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#111827]"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between">
              <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                All Platform Pages
              </span>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close navigation drawer"
                className="flex min-h-[44px] min-w-[44px] items-center justify-center rounded-lg text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="grid grid-cols-1 gap-1.5">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activePage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActivePage(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`flex min-h-[48px] items-center gap-3 rounded-xl px-4 text-sm font-medium ${
                      isActive
                        ? 'bg-blue-50 text-blue-700 dark:bg-blue-950/60 dark:text-blue-300'
                        : 'text-slate-700 hover:bg-slate-50 dark:text-slate-200 dark:hover:bg-slate-800'
                    }`}
                  >
                    <Icon className="h-5 w-5" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
