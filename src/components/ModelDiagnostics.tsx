import React, { useState } from 'react';
import { AlertTriangle, CheckCircle2, ShieldAlert, ArrowRight } from 'lucide-react';
import type { DiagnosticSeverity, EvaluationRun } from '../ml/types';
import type { PageId } from './HomeDashboard';

interface ModelDiagnosticsProps {
  evaluationRun: EvaluationRun | null;
  onNavigate: (page: PageId) => void;
}

export const ModelDiagnostics: React.FC<ModelDiagnosticsProps> = ({
  evaluationRun,
  onNavigate,
}) => {
  const [severityFilter, setSeverityFilter] = useState<'all' | DiagnosticSeverity>('all');

  if (!evaluationRun) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center dark:border-slate-800 dark:bg-[#111827]">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
          No Diagnostics Available Yet
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-slate-500 dark:text-slate-400">
          Run an evaluation in the Model Testing Lab to audit overfitting, underfitting, data leakage risks, class imbalance, missingness, and prediction errors.
        </p>
        <button
          type="button"
          onClick={() => onNavigate('lab')}
          className="mt-5 inline-flex min-h-[44px] items-center rounded-lg bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
        >
          Open Model Testing Lab
        </button>
      </div>
    );
  }

  const filtered =
    severityFilter === 'all'
      ? evaluationRun.diagnostics
      : evaluationRun.diagnostics.filter((d) => d.severity === severityFilter);

  const counts = {
    critical: evaluationRun.diagnostics.filter((d) => d.severity === 'critical').length,
    warning: evaluationRun.diagnostics.filter((d) => d.severity === 'warning').length,
    nominal: evaluationRun.diagnostics.filter((d) => d.severity === 'nominal').length,
  };

  // Top error samples from best model
  const best = evaluationRun.bestModel;
  const errorSamples =
    best && evaluationRun.taskType === 'classification'
      ? best.predictions.filter((p) => !p.isCorrect).slice(0, 15)
      : best
      ? [...best.predictions]
          .sort((a, b) => Math.abs(b.residual ?? 0) - Math.abs(a.residual ?? 0))
          .slice(0, 15)
      : [];

  return (
    <div className="space-y-8">
      {/* Severity Summary & Filter Tabs */}
      <section className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827] sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
            Intelligent Model Checker Audit
          </h2>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
            {counts.critical} Critical · {counts.warning} Warnings · {counts.nominal} Nominal ·{' '}
            {evaluationRun.leakageSuspects.length} Leakage Suspect(s)
          </p>
        </div>

        <div className="flex flex-wrap gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-900">
          {(['all', 'critical', 'warning', 'nominal'] as const).map((sev) => (
            <button
              key={sev}
              type="button"
              onClick={() => setSeverityFilter(sev)}
              className={`min-h-[36px] rounded-md px-3 text-xs font-medium capitalize transition-colors whitespace-nowrap ${
                severityFilter === sev
                  ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-50'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              {sev === 'all' ? `All (${evaluationRun.diagnostics.length})` : `${sev} (${counts[sev]})`}
            </button>
          ))}
        </div>
      </section>

      {/* Diagnostic Findings List */}
      <section className="divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white dark:divide-slate-800 dark:border-slate-800 dark:bg-[#111827]">
        {filtered.map((item) => {
          const icon =
            item.severity === 'critical' ? (
              <ShieldAlert className="h-5 w-5 text-red-600 dark:text-red-400" />
            ) : item.severity === 'warning' ? (
              <AlertTriangle className="h-5 w-5 text-amber-600 dark:text-amber-400" />
            ) : (
              <CheckCircle2 className="h-5 w-5 text-emerald-600 dark:text-emerald-400" />
            );

          const statusTextColor =
            item.severity === 'critical'
              ? 'text-red-700 dark:text-red-400'
              : item.severity === 'warning'
              ? 'text-amber-700 dark:text-amber-400'
              : 'text-emerald-700 dark:text-emerald-400';

          return (
            <div key={item.id} className="p-6">
              <div className="flex items-start gap-3.5">
                <div className="mt-0.5 shrink-0">{icon}</div>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                      {item.title}
                    </h3>
                    <span className={`text-xs font-medium uppercase tracking-wide ${statusTextColor}`}>
                      {item.severity} · {item.category}
                    </span>
                  </div>

                  <p className="mt-2 font-mono text-xs text-slate-800 dark:text-slate-200">
                    {item.evidence}
                  </p>
                  <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                    {item.explanation}
                  </p>
                  <p className="mt-3 text-xs font-medium text-blue-700 dark:text-blue-400">
                    Recommended Action: {item.recommendation}
                  </p>
                </div>
              </div>
            </div>
          );
        })}
      </section>

      {/* Prediction Error & Outlier Inspector */}
      {best && (
        <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                {evaluationRun.taskType === 'classification'
                  ? `Misclassified Test Samples (${best.algorithmName})`
                  : `Largest Residual Errors (${best.algorithmName})`}
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Inspect exact rows where predictions diverged from ground truth to spot labeling errors or edge cases.
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('ai-analysis')}
              className="inline-flex min-h-[40px] items-center gap-1.5 text-xs font-medium text-blue-700 hover:underline dark:text-blue-400 whitespace-nowrap shrink-0"
            >
              Explain Errors with AI
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {errorSamples.length === 0 ? (
            <p className="mt-4 text-xs text-emerald-700 dark:text-emerald-400">
              Zero misclassifications observed on the held-out test split for {best.algorithmName}.
            </p>
          ) : (
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <th className="py-2.5 pr-4 font-medium">Dataset Row #</th>
                    <th className="py-2.5 pr-4 font-medium">Actual Value</th>
                    <th className="py-2.5 pr-4 font-medium">Predicted Value</th>
                    <th className="py-2.5 font-medium text-right">
                      {evaluationRun.taskType === 'classification' ? 'Predicted Prob' : 'Residual (Actual - Pred)'}
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 font-mono tabular-nums">
                  {errorSamples.map((sample) => (
                    <tr key={sample.rowIndex} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                      <td className="py-2.5 pr-4 text-slate-500 dark:text-slate-400">
                        Row {sample.rowIndex + 1}
                      </td>
                      <td className="py-2.5 pr-4 font-medium text-slate-900 dark:text-slate-100">
                        {String(sample.actual)}
                      </td>
                      <td className="py-2.5 pr-4 text-red-600 dark:text-red-400">
                        {evaluationRun.taskType === 'regression'
                          ? Number(sample.predicted).toFixed(3)
                          : String(sample.predicted)}
                      </td>
                      <td className="py-2.5 text-right text-slate-700 dark:text-slate-300">
                        {evaluationRun.taskType === 'classification'
                          ? sample.probability !== undefined
                            ? `${(sample.probability * 100).toFixed(1)}%`
                            : '—'
                          : sample.residual !== undefined
                          ? sample.residual.toFixed(3)
                          : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
