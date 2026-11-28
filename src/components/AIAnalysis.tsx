import React, { useState } from 'react';
import { ArrowRight, RefreshCw, Send, Sparkles } from 'lucide-react';
import { buildEvaluationPayloadForAI } from '../ml/reportBuilder';
import type { AIReportData, EvaluationRun, ParsedDataset } from '../ml/types';
import type { PageId } from './HomeDashboard';

interface AIAnalysisProps {
  dataset: ParsedDataset | null;
  evaluationRun: EvaluationRun | null;
  aiReport: AIReportData | null;
  onSaveAiReport: (report: AIReportData) => void;
  onNavigate: (page: PageId) => void;
}

const SUGGESTED_QUESTIONS = [
  'Why did the top model outperform the weaker models on this dataset?',
  'Do any models show signs of overfitting or underfitting, and how do I fix them?',
  'What data cleaning or feature engineering step will give the biggest gain next?',
];

export const AIAnalysis: React.FC<AIAnalysisProps> = ({
  dataset,
  evaluationRun,
  aiReport,
  onSaveAiReport,
  onNavigate,
}) => {
  const [isGenerating, setIsGenerating] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [question, setQuestion] = useState('');
  const [isAsking, setIsAsking] = useState(false);
  const [qaHistory, setQaHistory] = useState<Array<{ q: string; a: string }>>([]);

  if (!dataset || !evaluationRun) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center dark:border-slate-800 dark:bg-[#111827]">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
          Run an Evaluation First
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-slate-500 dark:text-slate-400">
          AI Analysis explains your real browser-computed metrics, diagnostics, and confusion patterns using Gemini—with zero fabricated numbers. Run a benchmark in the Model Testing Lab first.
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

  const handleGenerateReport = async () => {
    setIsGenerating(true);
    setErrorMsg(null);
    try {
      const payload = buildEvaluationPayloadForAI(dataset, evaluationRun);
      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ evaluationSummary: payload }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.error || `Server error (${res.status})`);
      }
      if (!data?.report) {
        throw new Error('Unexpected response structure from AI endpoint.');
      }
      onSaveAiReport(data.report);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to generate AI report.');
    } finally {
      setIsGenerating(false);
    }
  };

  const handleAsk = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!trimmed) return;
    setIsAsking(true);
    setErrorMsg(null);
    try {
      const payload = buildEvaluationPayloadForAI(dataset, evaluationRun);
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: trimmed, evaluationSummary: payload }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.error || `Server error (${res.status})`);
      }
      setQaHistory((prev) => [...prev, { q: trimmed, a: data.answer || '' }]);
      setQuestion('');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to answer question.');
    } finally {
      setIsAsking(false);
    }
  };

  const reportSections = aiReport
    ? [
        { title: '01. Dataset Overview', body: aiReport.datasetOverview },
        { title: '02. Algorithms Tested', body: aiReport.algorithmsTested },
        { title: '03. Model Evaluation Results', body: aiReport.modelEvaluationResults },
        { title: '04. Best-Performing Model', body: aiReport.bestPerformingModel },
        { title: '05. Model Weaknesses', body: aiReport.modelWeaknesses },
        { title: '06. Potential Data Quality Problems', body: aiReport.dataQualityProblems },
      ]
    : [];

  return (
    <div className="space-y-8">
      {/* Header Control Bar */}
      <section className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827] sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
            AI-Powered Evaluation Narrative
          </h2>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Strictly grounded in computed test metrics from {evaluationRun.datasetName} ({evaluationRun.results.length} model(s)).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={handleGenerateReport}
            disabled={isGenerating}
            className="inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-blue-800 disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            {aiReport ? <RefreshCw className="h-4 w-4" /> : <Sparkles className="h-4 w-4" />}
            {isGenerating
              ? 'Generating Insights...'
              : aiReport
              ? 'Regenerate AI Report'
              : 'Generate AI Explanation Report'}
          </button>

          {aiReport && (
            <button
              type="button"
              onClick={() => onNavigate('reports')}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-lg border border-slate-300 px-4 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-100 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
            >
              Export Report
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </section>

      {errorMsg && (
        <div
          role="alert"
          className="rounded-xl border border-red-200 bg-red-50 p-4 text-xs font-medium text-red-800 dark:border-red-900/60 dark:bg-red-950/30 dark:text-red-300"
        >
          {errorMsg}
        </div>
      )}

      {/* Loading Skeleton */}
      {isGenerating && (
        <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
          <div className="h-4 w-48 animate-pulse rounded bg-slate-200 dark:bg-slate-800" />
          <div className="h-3 w-full animate-pulse rounded bg-slate-100 dark:bg-slate-800/70" />
          <div className="h-3 w-5/6 animate-pulse rounded bg-slate-100 dark:bg-slate-800/70" />
          <div className="h-3 w-4/6 animate-pulse rounded bg-slate-100 dark:bg-slate-800/70" />
        </div>
      )}

      {/* Generated 8-Section Narrative Report */}
      {aiReport && !isGenerating && (
        <section className="divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white dark:divide-slate-800 dark:border-slate-800 dark:bg-[#111827]">
          {reportSections.map((sec) => (
            <div key={sec.title} className="p-6">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                {sec.title}
              </h3>
              <p className="mt-2 whitespace-pre-line text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                {sec.body}
              </p>
            </div>
          ))}

          <div className="p-6">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              07. Recommendations
            </h3>
            <ol className="mt-3 list-decimal space-y-2 pl-5 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
              {aiReport.recommendations.map((rec, i) => (
                <li key={i}>{rec}</li>
              ))}
            </ol>
          </div>

          <div className="p-6">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              08. Final Conclusion
            </h3>
            <p className="mt-2 whitespace-pre-line text-sm leading-relaxed text-slate-700 dark:text-slate-200">
              {aiReport.finalConclusion}
            </p>
          </div>
        </section>
      )}

      {/* Grounded Follow-Up Q&A */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
        <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
          Ask Follow-Up Questions About These Results
        </h3>
        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
          Responses cite only the metrics and diagnostics calculated in your current session.
        </p>

        <div className="mt-4 flex flex-wrap gap-2">
          {SUGGESTED_QUESTIONS.map((sq) => (
            <button
              key={sq}
              type="button"
              disabled={isAsking}
              onClick={() => handleAsk(sq)}
              className="min-h-[36px] rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-left text-xs text-slate-700 transition-colors hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              {sq}
            </button>
          ))}
        </div>

        {qaHistory.length > 0 && (
          <div className="mt-5 space-y-4 border-t border-slate-100 pt-5 dark:border-slate-800">
            {qaHistory.map((item, idx) => (
              <div key={idx} className="space-y-1.5">
                <p className="text-xs font-semibold text-blue-700 dark:text-blue-400">
                  Question: {item.q}
                </p>
                <p className="whitespace-pre-line text-sm leading-relaxed text-slate-700 dark:text-slate-200">
                  {item.a}
                </p>
              </div>
            ))}
          </div>
        )}

        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleAsk(question);
          }}
          className="mt-5 flex gap-2"
        >
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask why a metric is low, how to tune a model, or how to fix leakage..."
            className="min-h-[44px] flex-1 rounded-lg border border-slate-300 bg-white px-3.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          />
          <button
            type="submit"
            disabled={isAsking || !question.trim()}
            className="inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-blue-700 px-4 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <Send className="h-4 w-4" />
            {isAsking ? 'Asking...' : 'Ask'}
          </button>
        </form>
      </section>
    </div>
  );
};
