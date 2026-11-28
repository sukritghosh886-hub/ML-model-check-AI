import type { AIReportData, EvaluationRun, ParsedDataset } from './types';

export function buildEvaluationPayloadForAI(dataset: ParsedDataset, run: EvaluationRun) {
  return {
    mode: run.mode,
    datasetName: run.datasetName,
    totalRowsInFile: dataset.rowCount,
    usableRowsEvaluated: run.rowCount,
    trainRows: run.trainCount,
    testRows: run.testCount,
    duplicateRowsDetected: dataset.duplicateRowCount,
    totalMissingCells: dataset.totalMissingCells,
    totalMissingPct: Number(dataset.totalMissingPct.toFixed(2)),
    targetColumn: run.targetColumn,
    taskType: run.taskType,
    selectedFeatures: run.selectedFeatures,
    validationConfig: run.validation,
    baselineLabel: run.baselineLabel,
    baselineScore: Number(run.baselineScore.toFixed(4)),
    leakageSuspects: run.leakageSuspects,
    columnSummary: dataset.profiles
      .filter((p) => p.name === run.targetColumn || run.selectedFeatures.includes(p.name))
      .map((p) => ({
        name: p.name,
        type: p.type,
        missingCount: p.missingCount,
        missingPct: Number(p.missingPct.toFixed(2)),
        uniqueCount: p.uniqueCount,
        isLikelyId: p.isLikelyId,
      })),
    models: run.results.map((r) => ({
      algorithmName: r.algorithmName,
      primaryMetricName: r.primaryMetricName,
      trainScorePrimary: Number(r.trainScorePrimary.toFixed(4)),
      testScorePrimary: Number(r.testScorePrimary.toFixed(4)),
      cvMean: r.cvMean !== undefined ? Number(r.cvMean.toFixed(4)) : null,
      cvStd: r.cvStd !== undefined ? Number(r.cvStd.toFixed(4)) : null,
      classificationMetrics: r.testClassification
        ? {
            accuracy: Number(r.testClassification.accuracy.toFixed(4)),
            precisionMacro: Number(r.testClassification.precisionMacro.toFixed(4)),
            recallMacro: Number(r.testClassification.recallMacro.toFixed(4)),
            f1Macro: Number(r.testClassification.f1Macro.toFixed(4)),
            rocAuc:
              r.testClassification.rocAuc !== null
                ? Number(r.testClassification.rocAuc.toFixed(4))
                : null,
            confusionMatrix: r.testClassification.confusionMatrix,
            labels: r.testClassification.labels,
          }
        : null,
      regressionMetrics: r.testRegression
        ? {
            mae: Number(r.testRegression.mae.toFixed(4)),
            mse: Number(r.testRegression.mse.toFixed(4)),
            rmse: Number(r.testRegression.rmse.toFixed(4)),
            r2: Number(r.testRegression.r2.toFixed(4)),
          }
        : null,
      topFeatures: r.featureImportances.slice(0, 6).map((f) => ({
        feature: f.feature,
        importance: Number(f.importance.toFixed(4)),
      })),
    })),
    bestModelName: run.bestModel?.algorithmName ?? null,
    bestModelTestScore: run.bestModel ? Number(run.bestModel.testScorePrimary.toFixed(4)) : null,
    diagnostics: run.diagnostics.map((d) => ({
      severity: d.severity,
      category: d.category,
      title: d.title,
      affectedTarget: d.affectedTarget,
      evidence: d.evidence,
      recommendation: d.recommendation,
    })),
  };
}

export function buildMarkdownReport(
  dataset: ParsedDataset,
  run: EvaluationRun,
  aiReport: AIReportData | null
): string {
  const lines: string[] = [];
  lines.push(`# ML Model Checker AI — Evaluation Report`);
  lines.push('');
  lines.push(`- **Dataset:** ${run.datasetName}`);
  lines.push(`- **Task Type:** ${run.taskType === 'classification' ? 'Classification' : 'Regression'}`);
  lines.push(`- **Target Column:** ${run.targetColumn}`);
  lines.push(`- **Evaluation Mode:** ${run.mode === 'external_predictions' ? 'External Prediction CSV' : 'Client-Side Cross-Validated Benchmark'}`);
  lines.push(`- **Generated:** ${new Date(run.timestamp).toLocaleString()}`);
  lines.push(`- **Sample Split:** ${run.rowCount} usable rows (Train: ${run.trainCount}, Test: ${run.testCount}, Seed: ${run.validation.seed})`);
  lines.push('');

  lines.push('## 1. Dataset Overview');
  lines.push(
    aiReport?.datasetOverview ||
      `The uploaded dataset contains ${dataset.rowCount} rows and ${dataset.columns.length} columns with ${dataset.totalMissingCells} missing cells (${dataset.totalMissingPct.toFixed(2)}%) and ${dataset.duplicateRowCount} duplicate rows.`
  );
  lines.push('');

  lines.push('## 2. Algorithms Tested');
  lines.push(
    aiReport?.algorithmsTested ||
      `Evaluated ${run.results.length} model(s): ${run.results.map((r) => r.algorithmName).join(', ')}.`
  );
  lines.push('');

  lines.push('## 3. Model Evaluation Results');
  if (run.taskType === 'classification') {
    lines.push('| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | ROC-AUC | Train F1 | CV Mean |');
    lines.push('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
    for (const r of run.results) {
      const m = r.testClassification!;
      lines.push(
        `| ${r.algorithmName} | ${(m.accuracy * 100).toFixed(2)}% | ${(m.precisionMacro * 100).toFixed(2)}% | ${(m.recallMacro * 100).toFixed(2)}% | ${(m.f1Macro * 100).toFixed(2)}% | ${m.rocAuc !== null ? m.rocAuc.toFixed(3) : 'N/A'} | ${(r.trainScorePrimary * 100).toFixed(2)}% | ${r.cvMean !== undefined ? `${(r.cvMean * 100).toFixed(2)}%` : '—'} |`
      );
    }
  } else {
    lines.push('| Model | R² Score | RMSE | MAE | MSE | Train R² | CV Mean |');
    lines.push('| --- | ---: | ---: | ---: | ---: | ---: | ---: |');
    for (const r of run.results) {
      const m = r.testRegression!;
      lines.push(
        `| ${r.algorithmName} | ${m.r2.toFixed(4)} | ${m.rmse.toFixed(3)} | ${m.mae.toFixed(3)} | ${m.mse.toFixed(3)} | ${r.trainScorePrimary.toFixed(4)} | ${r.cvMean !== undefined ? r.cvMean.toFixed(4) : '—'} |`
      );
    }
  }
  if (aiReport?.modelEvaluationResults) {
    lines.push('');
    lines.push(aiReport.modelEvaluationResults);
  }
  lines.push('');

  lines.push('## 4. Best-Performing Model');
  if (run.bestModel) {
    lines.push(
      `**${run.bestModel.algorithmName}** achieved the top ${run.bestModel.primaryMetricName} of **${run.taskType === 'classification' ? `${(run.bestModel.testScorePrimary * 100).toFixed(2)}%` : run.bestModel.testScorePrimary.toFixed(4)}** (Baseline: ${run.baselineLabel} = ${run.taskType === 'classification' ? `${(run.baselineScore * 100).toFixed(2)}%` : run.baselineScore.toFixed(4)}).`
    );
  }
  if (aiReport?.bestPerformingModel) {
    lines.push('');
    lines.push(aiReport.bestPerformingModel);
  }
  lines.push('');

  lines.push('## 5. Model Weaknesses & Diagnostics');
  for (const d of run.diagnostics) {
    lines.push(`- **[${d.severity.toUpperCase()}] ${d.title}** (${d.category}): ${d.evidence}`);
  }
  if (aiReport?.modelWeaknesses) {
    lines.push('');
    lines.push(aiReport.modelWeaknesses);
  }
  lines.push('');

  lines.push('## 6. Potential Data Quality Problems');
  lines.push(
    aiReport?.dataQualityProblems ||
      `Missing cells: ${dataset.totalMissingCells} (${dataset.totalMissingPct.toFixed(2)}%). Duplicate rows: ${dataset.duplicateRowCount}. Leakage suspects: ${run.leakageSuspects.length}.`
  );
  lines.push('');

  lines.push('## 7. Recommendations');
  if (aiReport?.recommendations?.length) {
    aiReport.recommendations.forEach((rec, i) => lines.push(`${i + 1}. ${rec}`));
  } else {
    run.diagnostics.forEach((d, i) => lines.push(`${i + 1}. ${d.recommendation}`));
  }
  lines.push('');

  lines.push('## 8. Final Conclusion');
  lines.push(
    aiReport?.finalConclusion ||
      'Review the diagnostic findings above and run cross-validation after addressing any leakage or class imbalance warnings.'
  );
  lines.push('');

  return lines.join('\n');
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function buildHtmlReport(
  dataset: ParsedDataset,
  run: EvaluationRun,
  aiReport: AIReportData | null
): string {
  const rowsHtml = run.results
    .map((r) => {
      if (run.taskType === 'classification' && r.testClassification) {
        const m = r.testClassification;
        return `<tr>
          <td><strong>${escapeHtml(r.algorithmName)}</strong></td>
          <td>${(m.accuracy * 100).toFixed(2)}%</td>
          <td>${(m.precisionMacro * 100).toFixed(2)}%</td>
          <td>${(m.recallMacro * 100).toFixed(2)}%</td>
          <td>${(m.f1Macro * 100).toFixed(2)}%</td>
          <td>${m.rocAuc !== null ? m.rocAuc.toFixed(3) : 'N/A'}</td>
          <td>${(r.trainScorePrimary * 100).toFixed(2)}%</td>
        </tr>`;
      }
      const m = r.testRegression!;
      return `<tr>
        <td><strong>${escapeHtml(r.algorithmName)}</strong></td>
        <td>${m.r2.toFixed(4)}</td>
        <td>${m.rmse.toFixed(3)}</td>
        <td>${m.mae.toFixed(3)}</td>
        <td>${m.mse.toFixed(3)}</td>
        <td>${r.trainScorePrimary.toFixed(4)}</td>
      </tr>`;
    })
    .join('');

  const headersHtml =
    run.taskType === 'classification'
      ? '<th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 Macro</th><th>ROC-AUC</th><th>Train F1</th>'
      : '<th>Model</th><th>R² Score</th><th>RMSE</th><th>MAE</th><th>MSE</th><th>Train R²</th>';

  const diagnosticsHtml = run.diagnostics
    .map(
      (d) =>
        `<li><strong>[${escapeHtml(d.severity.toUpperCase())}] ${escapeHtml(d.title)}</strong>: ${escapeHtml(d.evidence)}<br/><em>Recommendation:</em> ${escapeHtml(d.recommendation)}</li>`
    )
    .join('');

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ML Model Checker AI Report — ${escapeHtml(run.datasetName)}</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; color: #0f172a; max-width: 920px; margin: 40px auto; padding: 0 24px; line-height: 1.6; }
  h1 { font-size: 26px; margin-bottom: 4px; }
  h2 { font-size: 18px; margin-top: 28px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }
  .meta { color: #475569; font-size: 14px; margin-bottom: 24px; }
  table { width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 14px; }
  th, td { border: 1px solid #e2e8f0; padding: 8px 12px; text-align: left; font-variant-numeric: tabular-nums; }
  th { background: #f8fafc; font-weight: 600; }
  li { margin-bottom: 10px; }
</style>
</head>
<body>
  <h1>ML Model Checker AI — Evaluation Report</h1>
  <div class="meta">Dataset: ${escapeHtml(run.datasetName)} · Target: ${escapeHtml(run.targetColumn)} · Task: ${escapeHtml(run.taskType)} · Rows: ${run.rowCount} (Train ${run.trainCount} / Test ${run.testCount})</div>

  <h2>1. Dataset Overview</h2>
  <p>${escapeHtml(aiReport?.datasetOverview || `Dataset contains ${dataset.rowCount} rows, ${dataset.columns.length} columns, ${dataset.totalMissingCells} missing values, and ${dataset.duplicateRowCount} duplicate records.`)}</p>

  <h2>2. Model Evaluation Results</h2>
  <table><thead><tr>${headersHtml}</tr></thead><tbody>${rowsHtml}</tbody></table>
  ${aiReport?.modelEvaluationResults ? `<p>${escapeHtml(aiReport.modelEvaluationResults)}</p>` : ''}

  <h2>3. Best-Performing Model</h2>
  <p>${escapeHtml(aiReport?.bestPerformingModel || (run.bestModel ? `${run.bestModel.algorithmName} led with ${run.bestModel.primaryMetricName} = ${run.bestModel.testScorePrimary.toFixed(4)}.` : 'N/A'))}</p>

  <h2>4. Diagnostics & Model Weaknesses</h2>
  <ul>${diagnosticsHtml}</ul>
  ${aiReport?.modelWeaknesses ? `<p>${escapeHtml(aiReport.modelWeaknesses)}</p>` : ''}

  <h2>5. Data Quality & Recommendations</h2>
  ${aiReport?.dataQualityProblems ? `<p>${escapeHtml(aiReport.dataQualityProblems)}</p>` : ''}
  <ul>${(aiReport?.recommendations || run.diagnostics.map((d) => d.recommendation)).map((r) => `<li>${escapeHtml(r)}</li>`).join('')}</ul>

  <h2>6. Final Conclusion</h2>
  <p>${escapeHtml(aiReport?.finalConclusion || 'Evaluation complete. Address critical warnings prior to deployment.')}</p>
</body>
</html>`;
}

export function buildPredictionsCsv(run: EvaluationRun): string {
  const best = run.bestModel;
  if (!best) return '';
  const isCls = run.taskType === 'classification';
  const header = isCls
    ? 'row_index,actual,predicted,confidence,is_correct'
    : 'row_index,actual,predicted,residual';

  const rows = best.predictions.map((p) => {
    if (isCls) {
      return `${p.rowIndex},"${String(p.actual).replace(/"/g, '""')}","${String(p.predicted).replace(/"/g, '""')}",${p.probability !== undefined ? p.probability.toFixed(4) : ''},${p.isCorrect ? 'true' : 'false'}`;
    }
    return `${p.rowIndex},${p.actual},${Number(p.predicted).toFixed(4)},${p.residual !== undefined ? p.residual.toFixed(4) : ''}`;
  });
  return [header, ...rows].join('\n');
}
