import React, { useMemo, useState } from 'react';
import { ArrowRight, CheckSquare, Search, Square } from 'lucide-react';
import { isMissingValue } from '../ml/csvProcessor';
import type { ParsedDataset, TaskType } from '../ml/types';
import type { PageId } from './HomeDashboard';

interface DatasetExplorerProps {
  dataset: ParsedDataset | null;
  targetColumn: string;
  taskType: TaskType;
  selectedFeatures: string[];
  onChangeTarget: (col: string) => void;
  onChangeTaskType: (task: TaskType) => void;
  onToggleFeature: (col: string) => void;
  onSelectAllValidFeatures: () => void;
  onNavigate: (page: PageId) => void;
}

export const DatasetExplorer: React.FC<DatasetExplorerProps> = ({
  dataset,
  targetColumn,
  taskType,
  selectedFeatures,
  onChangeTarget,
  onChangeTaskType,
  onToggleFeature,
  onSelectAllValidFeatures,
  onNavigate,
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [previewPage, setPreviewPage] = useState(0);
  const rowsPerPage = 10;

  const filteredProfiles = useMemo(() => {
    if (!dataset) return [];
    const q = searchQuery.trim().toLowerCase();
    if (!q) return dataset.profiles;
    return dataset.profiles.filter(
      (p) => p.name.toLowerCase().includes(q) || p.type.toLowerCase().includes(q)
    );
  }, [dataset, searchQuery]);

  if (!dataset) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center dark:border-slate-800 dark:bg-[#111827]">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
          No Dataset Loaded Yet
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-slate-500 dark:text-slate-400">
          Upload a CSV file or load a benchmark dataset from the Home Dashboard to inspect column types, missing values, duplicates, and target settings.
        </p>
        <button
          type="button"
          onClick={() => onNavigate('home')}
          className="mt-5 inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-sm font-medium text-white hover:bg-blue-800"
        >
          Go to Home Dashboard
        </button>
      </div>
    );
  }

  const totalPages = Math.max(1, Math.ceil(dataset.rowCount / rowsPerPage));
  const safePage = Math.min(previewPage, totalPages - 1);
  const pageRows = dataset.rows.slice(safePage * rowsPerPage, (safePage + 1) * rowsPerPage);

  const numericCount = dataset.profiles.filter((p) => p.type === 'numeric').length;
  const categoricalCount = dataset.profiles.length - numericCount;
  const idSuspectCount = dataset.profiles.filter((p) => p.isLikelyId).length;

  return (
    <div className="space-y-8">
      {/* Dataset Audit Summary Strip */}
      <section className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#111827]">
          <p className="text-xs text-slate-500 dark:text-slate-400">Total Records</p>
          <p className="mt-1 text-xl font-bold text-slate-900 dark:text-slate-50 font-mono tabular-nums">
            {dataset.rowCount}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#111827]">
          <p className="text-xs text-slate-500 dark:text-slate-400">Schema Columns</p>
          <p className="mt-1 text-xl font-bold text-slate-900 dark:text-slate-50 font-mono tabular-nums">
            {dataset.columns.length}
          </p>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            {numericCount} numeric · {categoricalCount} cat
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#111827]">
          <p className="text-xs text-slate-500 dark:text-slate-400">Missing Cells</p>
          <p
            className={`mt-1 text-xl font-bold font-mono tabular-nums ${
              dataset.totalMissingCells > 0
                ? 'text-amber-600 dark:text-amber-400'
                : 'text-emerald-600 dark:text-emerald-400'
            }`}
          >
            {dataset.totalMissingCells}
          </p>
          <p className="text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
            {dataset.totalMissingPct.toFixed(2)}% of cells
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#111827]">
          <p className="text-xs text-slate-500 dark:text-slate-400">Duplicate Rows</p>
          <p
            className={`mt-1 text-xl font-bold font-mono tabular-nums ${
              dataset.duplicateRowCount > 0
                ? 'text-amber-600 dark:text-amber-400'
                : 'text-emerald-600 dark:text-emerald-400'
            }`}
          >
            {dataset.duplicateRowCount}
          </p>
        </div>
        <div className="col-span-2 rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#111827] lg:col-span-1">
          <p className="text-xs text-slate-500 dark:text-slate-400">ID / Constant Flags</p>
          <p className="mt-1 text-xl font-bold text-slate-900 dark:text-slate-50 font-mono tabular-nums">
            {idSuspectCount}
          </p>
          <p className="text-xs text-slate-500 dark:text-slate-400">Auto-excluded if ID</p>
        </div>
      </section>

      {/* Target & Task Configuration */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
          <div className="grid flex-1 grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="target-col-select"
                className="block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Target Column (Variable to Predict)
              </label>
              <select
                id="target-col-select"
                value={targetColumn}
                onChange={(e) => onChangeTarget(e.target.value)}
                className="mt-1.5 block min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              >
                {dataset.columns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <span className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Problem Task Type
              </span>
              <div className="mt-1.5 flex rounded-lg bg-slate-100 p-1 dark:bg-slate-900">
                <button
                  type="button"
                  onClick={() => onChangeTaskType('classification')}
                  className={`flex-1 min-h-[36px] rounded-md px-3 text-xs font-medium transition-colors whitespace-nowrap ${
                    taskType === 'classification'
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  Classification
                </button>
                <button
                  type="button"
                  onClick={() => onChangeTaskType('regression')}
                  className={`flex-1 min-h-[36px] rounded-md px-3 text-xs font-medium transition-colors whitespace-nowrap ${
                    taskType === 'regression'
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  Regression
                </button>
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={() => onNavigate('lab')}
            className="inline-flex min-h-[44px] items-center justify-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-blue-800 whitespace-nowrap shrink-0"
          >
            Configure &amp; Train Models
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </section>

      {/* Column Statistical Profiles & Feature Selection */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
              Column Profiles &amp; Feature Selection
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {selectedFeatures.length} feature(s) included · Toggle checkboxes to exclude IDs or leakage columns before training.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filter columns..."
                className="min-h-[40px] rounded-lg border border-slate-300 bg-white pl-9 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>
            <button
              type="button"
              onClick={onSelectAllValidFeatures}
              className="min-h-[40px] rounded-lg border border-slate-300 px-3 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap"
            >
              Reset Safe Features
            </button>
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                <th className="py-3 pr-3 font-medium">Use</th>
                <th className="py-3 pr-4 font-medium">Column Name</th>
                <th className="py-3 pr-4 font-medium">Type</th>
                <th className="py-3 pr-4 font-medium text-right">Missing</th>
                <th className="py-3 pr-4 font-medium text-right">Unique</th>
                <th className="py-3 font-medium">Distribution / Summary</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {filteredProfiles.map((col) => {
                const isTarget = col.name === targetColumn;
                const isChecked = selectedFeatures.includes(col.name);
                return (
                  <tr
                    key={col.name}
                    className="hover:bg-slate-50/80 dark:hover:bg-slate-800/40"
                  >
                    <td className="py-2.5 pr-3">
                      {isTarget ? (
                        <span className="font-mono text-[11px] font-semibold text-blue-700 dark:text-blue-400">
                          TARGET
                        </span>
                      ) : (
                        <button
                          type="button"
                          onClick={() => onToggleFeature(col.name)}
                          aria-label={`Toggle feature ${col.name}`}
                          className="inline-flex min-h-[36px] min-w-[36px] items-center justify-center rounded text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                        >
                          {isChecked ? (
                            <CheckSquare className="h-4 w-4 text-blue-600 dark:text-blue-400" />
                          ) : (
                            <Square className="h-4 w-4 text-slate-400" />
                          )}
                        </button>
                      )}
                    </td>
                    <td className="py-2.5 pr-4 font-medium text-slate-900 dark:text-slate-100">
                      <span>{col.name}</span>
                      {col.isLikelyId && (
                        <span className="ml-2 text-[11px] font-medium text-amber-600 dark:text-amber-400">
                          · ID-like
                        </span>
                      )}
                      {col.isConstant && (
                        <span className="ml-2 text-[11px] font-medium text-red-600 dark:text-red-400">
                          · Constant
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 pr-4 capitalize text-slate-600 dark:text-slate-300">
                      {col.type}
                    </td>
                    <td
                      className={`py-2.5 pr-4 text-right font-mono tabular-nums ${
                        col.missingCount > 0
                          ? 'text-amber-600 dark:text-amber-400'
                          : 'text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {col.missingCount} ({col.missingPct.toFixed(1)}%)
                    </td>
                    <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {col.uniqueCount}
                    </td>
                    <td className="py-2.5 text-slate-600 dark:text-slate-300 font-mono tabular-nums">
                      {col.type === 'numeric'
                        ? `mean ${col.mean?.toFixed(2)} · std ${col.std?.toFixed(2)} · [${col.min?.toFixed(1)} .. ${col.max?.toFixed(1)}]`
                        : col.topValues
                            ?.slice(0, 3)
                            .map((tv) => `${tv.value} (${tv.pct.toFixed(0)}%)`)
                            .join(' · ') || '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Raw Data Preview Table */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
              Data Preview
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
              Showing rows {safePage * rowsPerPage + 1}–
              {Math.min((safePage + 1) * rowsPerPage, dataset.rowCount)} of {dataset.rowCount}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={safePage === 0}
              onClick={() => setPreviewPage((p) => Math.max(0, p - 1))}
              className="min-h-[40px] rounded-lg border border-slate-300 px-3 text-xs font-medium text-slate-700 disabled:opacity-40 dark:border-slate-700 dark:text-slate-200"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={safePage >= totalPages - 1}
              onClick={() => setPreviewPage((p) => Math.min(totalPages - 1, p + 1))}
              className="min-h-[40px] rounded-lg border border-slate-300 px-3 text-xs font-medium text-slate-700 disabled:opacity-40 dark:border-slate-700 dark:text-slate-200"
            >
              Next
            </button>
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                <th className="py-2.5 pr-3 font-mono font-medium">#</th>
                {dataset.columns.map((col) => (
                  <th
                    key={col}
                    className={`py-2.5 pr-4 font-medium whitespace-nowrap ${
                      col === targetColumn ? 'text-blue-700 dark:text-blue-400' : ''
                    }`}
                  >
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {pageRows.map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-50/80 dark:hover:bg-slate-800/40">
                  <td className="py-2 pr-3 font-mono tabular-nums text-slate-400">
                    {safePage * rowsPerPage + idx + 1}
                  </td>
                  {dataset.columns.map((col) => {
                    const missing = isMissingValue(row[col]);
                    return (
                      <td
                        key={col}
                        className={`py-2 pr-4 whitespace-nowrap font-mono tabular-nums ${
                          missing
                            ? 'text-amber-600 dark:text-amber-400'
                            : 'text-slate-700 dark:text-slate-200'
                        }`}
                      >
                        {missing ? 'MISSING' : row[col]}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
