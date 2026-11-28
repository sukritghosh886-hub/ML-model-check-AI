import React from 'react';
import { Download, FileCode2, FileSpreadsheet, FileText, Printer } from 'lucide-react';
import {
  buildHtmlReport,
  buildMarkdownReport,
  buildPredictionsCsv,
} from '../ml/reportBuilder';
import type { AIReportData, EvaluationRun, ParsedDataset } from '../ml/types';
import type { PageId } from './HomeDashboard';

interface DownloadableReportsProps {
  dataset: ParsedDataset | null;
  evaluationRun: EvaluationRun | null;
  aiReport: AIReportData | null;
  onNavigate: (page: PageId) => void;
}

function triggerFileDownload(content: string, filename: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export const DownloadableReports: React.FC<DownloadableReportsProps> = ({
  dataset,
  evaluationRun,
  aiReport,
  onNavigate,
}) => {
  if (!dataset || !evaluationRun) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center dark:border-slate-800 dark:bg-[#111827]">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
          No Report Ready to Export
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-slate-500 dark:text-slate-400">
          Complete a model evaluation first to export structured HTML, Markdown, JSON, and prediction CSV reports.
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

  const baseName = evaluationRun.datasetName.replace(/\.csv$/i, '') || 'evaluation';
  const markdownPreview = buildMarkdownReport(dataset, evaluationRun, aiReport);

  return (
    <div className="space-y-8">
      {/* Export Actions Grid */}
      <section className="no-print rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
          Export Evaluation Report &amp; Artifacts
        </h2>
        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
          {aiReport
            ? 'Includes AI-generated narrative insights, exact metrics tables, and diagnostics.'
            : 'Includes exact metrics tables and automated diagnostics. Generate AI Analysis first if you want natural-language narrative sections included.'}
        </p>

        <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <button
            type="button"
            onClick={() =>
              triggerFileDownload(
                buildHtmlReport(dataset, evaluationRun, aiReport),
                `${baseName}-report.html`,
                'text/html;charset=utf-8'
              )
            }
            className="flex min-h-[48px] items-center justify-center gap-2 rounded-lg bg-blue-700 px-4 py-2.5 text-xs font-medium text-white hover:bg-blue-800 whitespace-nowrap"
          >
            <FileCode2 className="h-4 w-4" />
            Download HTML
          </button>

          <button
            type="button"
            onClick={() =>
              triggerFileDownload(
                markdownPreview,
                `${baseName}-report.md`,
                'text/markdown;charset=utf-8'
              )
            }
            className="flex min-h-[48px] items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800 whitespace-nowrap"
          >
            <FileText className="h-4 w-4" />
            Download Markdown
          </button>

          <button
            type="button"
            onClick={() =>
              triggerFileDownload(
                JSON.stringify({ evaluationRun, aiReport }, null, 2),
                `${baseName}-metrics.json`,
                'application/json;charset=utf-8'
              )
            }
            className="flex min-h-[48px] items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800 whitespace-nowrap"
          >
            <Download className="h-4 w-4" />
            Download JSON
          </button>

          <button
            type="button"
            onClick={() =>
              triggerFileDownload(
                buildPredictionsCsv(evaluationRun),
                `${baseName}-predictions.csv`,
                'text/csv;charset=utf-8'
              )
            }
            className="flex min-h-[48px] items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800 whitespace-nowrap"
          >
            <FileSpreadsheet className="h-4 w-4" />
            Predictions CSV
          </button>

          <button
            type="button"
            onClick={() => window.print()}
            className="flex min-h-[48px] items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800 whitespace-nowrap"
          >
            <Printer className="h-4 w-4" />
            Print / Save PDF
          </button>
        </div>
      </section>

      {/* Live Printable Report Preview */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827] sm:p-8">
        <div className="border-b border-slate-200 pb-4 dark:border-slate-800">
          <h3 className="text-xl font-bold text-slate-900 dark:text-slate-50">
            Evaluation Summary — {evaluationRun.datasetName}
          </h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
            Target: {evaluationRun.targetColumn} · Task: {evaluationRun.taskType} · Usable Rows:{' '}
            {evaluationRun.rowCount} (Train {evaluationRun.trainCount} / Test{' '}
            {evaluationRun.testCount})
          </p>
        </div>

        <div className="mt-6 space-y-6">
          <div>
            <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Model Benchmark Metrics
            </h4>
            <div className="mt-2 overflow-x-auto">
              <table className="w-full text-left text-xs font-mono tabular-nums">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <th className="py-2 pr-4 font-sans font-medium">Model</th>
                    {evaluationRun.taskType === 'classification' ? (
                      <>
                        <th className="py-2 pr-4 text-right font-sans font-medium">Accuracy</th>
                        <th className="py-2 pr-4 text-right font-sans font-medium">Precision</th>
                        <th className="py-2 pr-4 text-right font-sans font-medium">Recall</th>
                        <th className="py-2 pr-4 text-right font-sans font-medium">F1 Macro</th>
                        <th className="py-2 text-right font-sans font-medium">ROC-AUC</th>
                      </>
                    ) : (
                      <>
                        <th className="py-2 pr-4 text-right font-sans font-medium">R²</th>
                        <th className="py-2 pr-4 text-right font-sans font-medium">RMSE</th>
                        <th className="py-2 pr-4 text-right font-sans font-medium">MAE</th>
                        <th className="py-2 text-right font-sans font-medium">MSE</th>
                      </>
                    )}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {evaluationRun.results.map((r) => (
                    <tr key={r.algorithmId}>
                      <td className="py-2 pr-4 font-sans font-medium text-slate-900 dark:text-slate-100">
                        {r.algorithmName}
                      </td>
                      {evaluationRun.taskType === 'classification' && r.testClassification ? (
                        <>
                          <td className="py-2 pr-4 text-right">
                            {(r.testClassification.accuracy * 100).toFixed(2)}%
                          </td>
                          <td className="py-2 pr-4 text-right">
                            {(r.testClassification.precisionMacro * 100).toFixed(2)}%
                          </td>
                          <td className="py-2 pr-4 text-right">
                            {(r.testClassification.recallMacro * 100).toFixed(2)}%
                          </td>
                          <td className="py-2 pr-4 text-right font-semibold">
                            {(r.testClassification.f1Macro * 100).toFixed(2)}%
                          </td>
                          <td className="py-2 text-right">
                            {r.testClassification.rocAuc !== null
                              ? r.testClassification.rocAuc.toFixed(3)
                              : 'N/A'}
                          </td>
                        </>
                      ) : (
                        r.testRegression && (
                          <>
                            <td className="py-2 pr-4 text-right font-semibold">
                              {r.testRegression.r2.toFixed(4)}
                            </td>
                            <td className="py-2 pr-4 text-right">
                              {r.testRegression.rmse.toFixed(3)}
                            </td>
                            <td className="py-2 pr-4 text-right">
                              {r.testRegression.mae.toFixed(3)}
                            </td>
                            <td className="py-2 text-right">
                              {r.testRegression.mse.toFixed(2)}
                            </td>
                          </>
                        )
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Diagnostic Findings ({evaluationRun.diagnostics.length})
            </h4>
            <ul className="mt-2 space-y-2 text-xs text-slate-600 dark:text-slate-300">
              {evaluationRun.diagnostics.map((d) => (
                <li key={d.id}>
                  <strong className="uppercase text-slate-800 dark:text-slate-100">
                    [{d.severity}] {d.title}:
                  </strong>{' '}
                  {d.evidence}
                </li>
              ))}
            </ul>
          </div>

          {aiReport && (
            <div className="space-y-3 border-t border-slate-100 pt-5 dark:border-slate-800">
              <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                AI Executive Conclusion
              </h4>
              <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                {aiReport.finalConclusion}
              </p>
            </div>
          )}
        </div>
      </section>
    </div>
  );
};
