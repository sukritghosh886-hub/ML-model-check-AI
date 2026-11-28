import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Award, ArrowRight } from 'lucide-react';
import type { EvaluationRun } from '../ml/types';
import type { PageId } from './HomeDashboard';

interface PerformanceComparisonProps {
  evaluationRun: EvaluationRun | null;
  isDark: boolean;
  onNavigate: (page: PageId) => void;
}

export const PerformanceComparison: React.FC<PerformanceComparisonProps> = ({
  evaluationRun,
  isDark,
  onNavigate,
}) => {
  const [selectedModelId, setSelectedModelId] = useState<string>('');

  useEffect(() => {
    if (evaluationRun?.bestModel) {
      setSelectedModelId(evaluationRun.bestModel.algorithmId);
    }
  }, [evaluationRun]);

  if (!evaluationRun) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center dark:border-slate-800 dark:bg-[#111827]">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
          No Model Evaluation Results Yet
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-slate-500 dark:text-slate-400">
          Run one or more models in the Model Testing Lab to unlock side-by-side accuracy, precision/recall, F1, training vs. testing comparisons, confusion matrices, and feature importance charts.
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

  const isCls = evaluationRun.taskType === 'classification';
  const activeModel =
    evaluationRun.results.find((r) => r.algorithmId === selectedModelId) ||
    evaluationRun.bestModel ||
    evaluationRun.results[0];

  const axisColor = isDark ? '#94A3B8' : '#475569';
  const gridColor = isDark ? '#1E293B' : '#E2E8F0';
  const tooltipStyle = {
    backgroundColor: isDark ? '#0F172A' : '#FFFFFF',
    borderColor: isDark ? '#334155' : '#CBD5E1',
    color: isDark ? '#F1F5F9' : '#0F172A',
    fontSize: '12px',
    borderRadius: '8px',
  };

  // Chart datasets
  const clsComparisonData = evaluationRun.results.map((r) => ({
    name: r.algorithmName.replace(' Regression', ' Reg').replace('Gradient Boosting', 'Grad Boost').replace('Support Vector Machine', 'SVM').replace('K-Nearest Neighbors', 'KNN'),
    Accuracy: Number(((r.testClassification?.accuracy ?? 0) * 100).toFixed(2)),
    Precision: Number(((r.testClassification?.precisionMacro ?? 0) * 100).toFixed(2)),
    Recall: Number(((r.testClassification?.recallMacro ?? 0) * 100).toFixed(2)),
    'F1 Score': Number(((r.testClassification?.f1Macro ?? 0) * 100).toFixed(2)),
    'Train F1': Number(((r.trainClassification?.f1Macro ?? r.trainScorePrimary) * 100).toFixed(2)),
    'Test F1': Number(((r.testClassification?.f1Macro ?? r.testScorePrimary) * 100).toFixed(2)),
  }));

  const regComparisonData = evaluationRun.results.map((r) => ({
    name: r.algorithmName.replace(' Regression', ' Reg').replace('Gradient Boosting', 'Grad Boost').replace('Support Vector Machine', 'SVM').replace('K-Nearest Neighbors', 'KNN'),
    RMSE: Number((r.testRegression?.rmse ?? 0).toFixed(3)),
    MAE: Number((r.testRegression?.mae ?? 0).toFixed(3)),
    'Train R²': Number((r.trainScorePrimary * 100).toFixed(1)),
    'Test R²': Number((r.testScorePrimary * 100).toFixed(1)),
  }));

  const featureImpData =
    activeModel?.featureImportances.slice(0, 10).map((f) => ({
      feature: f.feature.length > 18 ? `${f.feature.slice(0, 16)}…` : f.feature,
      importance: Number((f.importance * 100).toFixed(1)),
    })) || [];

  const regScatterData =
    !isCls && activeModel
      ? activeModel.predictions.slice(0, 150).map((p) => ({
          actual: Number(p.actual),
          predicted: Number(Number(p.predicted).toFixed(3)),
        }))
      : [];

  return (
    <div className="space-y-8">
      {/* Best-Performing Model Winner Banner */}
      {evaluationRun.bestModel && (
        <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-blue-50 text-blue-700 dark:bg-blue-950/60 dark:text-blue-400">
                <Award className="h-5 w-5" />
              </div>
              <div>
                <p className="text-xs font-medium text-blue-700 dark:text-blue-400">
                  Best-Performing Model · {evaluationRun.datasetName}
                </p>
                <h2 className="mt-0.5 text-xl font-bold text-slate-900 dark:text-slate-50">
                  {evaluationRun.bestModel.algorithmName}
                </h2>
                <p className="mt-1 text-xs text-slate-600 dark:text-slate-300 font-mono tabular-nums">
                  Test {evaluationRun.bestModel.primaryMetricName}:{' '}
                  {isCls
                    ? `${(evaluationRun.bestModel.testScorePrimary * 100).toFixed(2)}%`
                    : evaluationRun.bestModel.testScorePrimary.toFixed(4)}
                  {' · '}
                  Baseline ({evaluationRun.baselineLabel}):{' '}
                  {isCls
                    ? `${(evaluationRun.baselineScore * 100).toFixed(1)}%`
                    : evaluationRun.baselineScore.toFixed(3)}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onNavigate('diagnostics')}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-lg border border-slate-300 px-4 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-100 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
            >
              Inspect Diagnostics
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </section>
      )}

      {/* Full Metrics Leaderboard Table */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
        <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
          Model Evaluation Leaderboard
        </h3>
        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
          All metrics computed on the held-out test split ({evaluationRun.testCount} rows). Click a model row to inspect its confusion matrix, ROC curve, or feature importance below.
        </p>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                <th className="py-3 pr-4 font-medium">Algorithm</th>
                {isCls ? (
                  <>
                    <th className="py-3 pr-4 font-medium text-right">Accuracy</th>
                    <th className="py-3 pr-4 font-medium text-right">Precision</th>
                    <th className="py-3 pr-4 font-medium text-right">Recall</th>
                    <th className="py-3 pr-4 font-medium text-right">F1 Macro</th>
                    <th className="py-3 pr-4 font-medium text-right">ROC-AUC</th>
                    <th className="py-3 pr-4 font-medium text-right">Train F1</th>
                  </>
                ) : (
                  <>
                    <th className="py-3 pr-4 font-medium text-right">R² Score</th>
                    <th className="py-3 pr-4 font-medium text-right">RMSE</th>
                    <th className="py-3 pr-4 font-medium text-right">MAE</th>
                    <th className="py-3 pr-4 font-medium text-right">MSE</th>
                    <th className="py-3 pr-4 font-medium text-right">Train R²</th>
                  </>
                )}
                <th className="py-3 pr-4 font-medium text-right">CV Mean ± Std</th>
                <th className="py-3 font-medium text-right">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {evaluationRun.results.map((r, idx) => {
                const isSelected = r.algorithmId === activeModel?.algorithmId;
                return (
                  <tr
                    key={r.algorithmId}
                    onClick={() => setSelectedModelId(r.algorithmId)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-blue-50/60 dark:bg-blue-950/30'
                        : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                    }`}
                  >
                    <td className="py-3 pr-4 font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                      {idx === 0 ? `★ ${r.algorithmName}` : r.algorithmName}
                    </td>
                    {isCls && r.testClassification ? (
                      <>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums">
                          {(r.testClassification.accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums">
                          {(r.testClassification.precisionMacro * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums">
                          {(r.testClassification.recallMacro * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums font-semibold text-blue-700 dark:text-blue-400">
                          {(r.testClassification.f1Macro * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums">
                          {r.testClassification.rocAuc !== null
                            ? r.testClassification.rocAuc.toFixed(3)
                            : 'N/A'}
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums text-slate-500 dark:text-slate-400">
                          {(r.trainScorePrimary * 100).toFixed(2)}%
                        </td>
                      </>
                    ) : (
                      r.testRegression && (
                        <>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums font-semibold text-blue-700 dark:text-blue-400">
                            {r.testRegression.r2.toFixed(4)}
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums">
                            {r.testRegression.rmse.toFixed(3)}
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums">
                            {r.testRegression.mae.toFixed(3)}
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums">
                            {r.testRegression.mse.toFixed(2)}
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums text-slate-500 dark:text-slate-400">
                            {r.trainScorePrimary.toFixed(4)}
                          </td>
                        </>
                      )
                    )}
                    <td className="py-3 pr-4 text-right font-mono tabular-nums text-slate-600 dark:text-slate-300">
                      {r.cvMean !== undefined
                        ? isCls
                          ? `${(r.cvMean * 100).toFixed(1)}% ± ${((r.cvStd ?? 0) * 100).toFixed(1)}`
                          : `${r.cvMean.toFixed(3)} ± ${(r.cvStd ?? 0).toFixed(3)}`
                        : '—'}
                    </td>
                    <td className="py-3 text-right font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      {r.trainingTimeMs}ms
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Primary Visual Comparison Charts */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Chart 1: Accuracy & F1 / Error Comparison */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            {isCls ? 'Accuracy & F1 Score Comparison (%)' : 'Error Metrics: RMSE vs MAE'}
          </h3>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              {isCls ? (
                <BarChart data={clsComparisonData}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                  <XAxis dataKey="name" tick={{ fill: axisColor, fontSize: 11 }} />
                  <YAxis tick={{ fill: axisColor, fontSize: 11 }} domain={[0, 100]} />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="Accuracy" fill="#2563EB" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="F1 Score" fill="#0EA5E9" radius={[4, 4, 0, 0]} />
                </BarChart>
              ) : (
                <BarChart data={regComparisonData}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                  <XAxis dataKey="name" tick={{ fill: axisColor, fontSize: 11 }} />
                  <YAxis tick={{ fill: axisColor, fontSize: 11 }} />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="RMSE" fill="#2563EB" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="MAE" fill="#0EA5E9" radius={[4, 4, 0, 0]} />
                </BarChart>
              )}
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 2: Precision & Recall / Train vs Test Gap */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            {isCls ? 'Precision vs Recall Comparison (%)' : 'Training vs Testing R² (%)'}
          </h3>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              {isCls ? (
                <BarChart data={clsComparisonData}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                  <XAxis dataKey="name" tick={{ fill: axisColor, fontSize: 11 }} />
                  <YAxis tick={{ fill: axisColor, fontSize: 11 }} domain={[0, 100]} />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="Precision" fill="#16A34A" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Recall" fill="#D97706" radius={[4, 4, 0, 0]} />
                </BarChart>
              ) : (
                <BarChart data={regComparisonData}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                  <XAxis dataKey="name" tick={{ fill: axisColor, fontSize: 11 }} />
                  <YAxis tick={{ fill: axisColor, fontSize: 11 }} />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="Train R²" fill="#64748B" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Test R²" fill="#2563EB" radius={[4, 4, 0, 0]} />
                </BarChart>
              )}
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Train vs Test Overfitting Gap Chart (for Classification & Multi-Model Internal Runs) */}
      {isCls && evaluationRun.mode === 'internal_training' && (
        <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Training vs Testing Performance (Overfitting Check, F1 %)
          </h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Large gaps between Training F1 and Testing F1 reveal memorization of training noise.
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={clsComparisonData}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                <XAxis dataKey="name" tick={{ fill: axisColor, fontSize: 11 }} />
                <YAxis tick={{ fill: axisColor, fontSize: 11 }} domain={[0, 100]} />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="Train F1" fill="#64748B" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Test F1" fill="#2563EB" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* Selected Model Deep Dive: Confusion Matrix / ROC / Feature Importance / Residuals */}
      {activeModel && (
        <section className="space-y-6 rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-slate-100 pb-4 dark:border-slate-800">
            <div>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Deep-Dive Diagnostics: {activeModel.algorithmName}
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Inspecting confusion patterns, probability discrimination, and feature weights.
              </p>
            </div>
            <select
              value={activeModel.algorithmId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              aria-label="Select model for deep dive"
              className="min-h-[40px] rounded-lg border border-slate-300 bg-white px-3 text-xs font-medium text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
            >
              {evaluationRun.results.map((r) => (
                <option key={r.algorithmId} value={r.algorithmId}>
                  {r.algorithmName}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* Confusion Matrix (Classification) OR Actual vs Predicted Scatter (Regression) */}
            {isCls && activeModel.testClassification ? (
              <div>
                <h4 className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Confusion Matrix (Rows = Actual, Columns = Predicted)
                </h4>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full border-collapse text-xs font-mono tabular-nums">
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-slate-500 dark:text-slate-400">
                          Actual \ Pred
                        </th>
                        {activeModel.testClassification.labels.map((l) => (
                          <th
                            key={l}
                            className="p-2 text-center font-medium text-slate-700 dark:text-slate-200"
                          >
                            {l}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {activeModel.testClassification.confusionMatrix.map((row, rIdx) => {
                        const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                        return (
                          <tr key={rIdx}>
                            <td className="p-2 font-medium text-slate-700 dark:text-slate-200">
                              {activeModel.testClassification!.labels[rIdx]}
                            </td>
                            {row.map((val, cIdx) => {
                              const isDiag = rIdx === cIdx;
                              const ratio = val / rowSum;
                              return (
                                <td
                                  key={cIdx}
                                  className={`border border-slate-200 p-2.5 text-center dark:border-slate-800 ${
                                    isDiag
                                      ? ratio >= 0.7
                                        ? 'bg-emerald-500/20 text-emerald-900 dark:text-emerald-200 font-semibold'
                                        : 'bg-blue-500/15 text-blue-900 dark:text-blue-200 font-semibold'
                                      : val > 0
                                      ? 'bg-red-500/15 text-red-900 dark:text-red-200'
                                      : 'text-slate-400'
                                  }`}
                                >
                                  <div>{val}</div>
                                  <div className="text-[10px] opacity-75">
                                    {(ratio * 100).toFixed(0)}%
                                  </div>
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : (
              <div>
                <h4 className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Actual vs. Predicted Values
                </h4>
                <div className="mt-3 h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                      <XAxis
                        type="number"
                        dataKey="actual"
                        name="Actual"
                        tick={{ fill: axisColor, fontSize: 11 }}
                      />
                      <YAxis
                        type="number"
                        dataKey="predicted"
                        name="Predicted"
                        tick={{ fill: axisColor, fontSize: 11 }}
                      />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Scatter name="Test Samples" data={regScatterData} fill="#2563EB" />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* Feature Importance OR ROC Curve */}
            <div>
              {featureImpData.length > 0 ? (
                <>
                  <h4 className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Relative Feature Importance (%)
                  </h4>
                  <div className="mt-3 h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={featureImpData} layout="vertical" margin={{ left: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                        <XAxis type="number" tick={{ fill: axisColor, fontSize: 11 }} />
                        <YAxis
                          type="category"
                          dataKey="feature"
                          width={110}
                          tick={{ fill: axisColor, fontSize: 11 }}
                        />
                        <Tooltip contentStyle={tooltipStyle} />
                        <Bar dataKey="importance" fill="#2563EB" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </>
              ) : isCls && activeModel.testClassification?.rocCurve ? (
                <>
                  <h4 className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                    ROC Curve (AUC = {activeModel.testClassification.rocAuc?.toFixed(3)})
                  </h4>
                  <div className="mt-3 h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={activeModel.testClassification.rocCurve}>
                        <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                        <XAxis
                          dataKey="fpr"
                          type="number"
                          domain={[0, 1]}
                          tick={{ fill: axisColor, fontSize: 11 }}
                        />
                        <YAxis
                          dataKey="tpr"
                          type="number"
                          domain={[0, 1]}
                          tick={{ fill: axisColor, fontSize: 11 }}
                        />
                        <Tooltip contentStyle={tooltipStyle} />
                        <Line
                          type="monotone"
                          dataKey="tpr"
                          stroke="#2563EB"
                          strokeWidth={2}
                          dot={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </>
              ) : (
                <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-slate-200 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  {activeModel.algorithmName} does not expose native parametric or split-impurity feature importances. Select a tree or linear model to view feature rankings.
                </div>
              )}
            </div>
          </div>

          {/* Also show ROC Curve separately if both Feature Importance & ROC Curve exist */}
          {featureImpData.length > 0 && isCls && activeModel.testClassification?.rocCurve && (
            <div className="border-t border-slate-100 pt-5 dark:border-slate-800">
              <h4 className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                ROC Discrimination Curve (ROC-AUC ={' '}
                {activeModel.testClassification.rocAuc?.toFixed(3)})
              </h4>
              <div className="mt-3 h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeModel.testClassification.rocCurve}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                    <XAxis
                      dataKey="fpr"
                      type="number"
                      domain={[0, 1]}
                      tick={{ fill: axisColor, fontSize: 11 }}
                    />
                    <YAxis
                      dataKey="tpr"
                      type="number"
                      domain={[0, 1]}
                      tick={{ fill: axisColor, fontSize: 11 }}
                    />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Line
                      type="monotone"
                      dataKey="tpr"
                      stroke="#2563EB"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
