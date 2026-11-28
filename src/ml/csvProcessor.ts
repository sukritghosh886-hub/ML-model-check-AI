import Papa from 'papaparse';
import type { ColumnProfile, ColumnType, ParsedDataset, TaskType } from './types';

const MISSING_TOKENS = new Set(['', 'na', 'n/a', 'null', 'nan', 'none', '?', 'undefined', '-']);

export function isMissingValue(raw: unknown): boolean {
  if (raw === null || raw === undefined) return true;
  const trimmed = String(raw).trim();
  return MISSING_TOKENS.has(trimmed.toLowerCase());
}

export function parseNumericValue(raw: unknown): number | null {
  if (isMissingValue(raw)) return null;
  const cleaned = String(raw).trim().replace(/,/g, '');
  if (!cleaned) return null;
  const num = Number(cleaned);
  return Number.isFinite(num) ? num : null;
}

function quantile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

export function parseCsvString(csvText: string, fileName: string): ParsedDataset {
  const result = Papa.parse<Record<string, unknown>>(csvText, {
    header: true,
    skipEmptyLines: 'greedy',
    dynamicTyping: false,
    transformHeader: (header) => header.trim(),
  });

  if (result.errors.length > 0 && result.data.length === 0) {
    throw new Error(`CSV parsing failed: ${result.errors[0]?.message || 'Malformed CSV format.'}`);
  }

  const rawColumns = (result.meta.fields || []).filter((col) => col.length > 0);
  if (rawColumns.length < 2) {
    throw new Error('Dataset must contain at least 2 columns (features and a target/prediction column).');
  }

  // Deduplicate identical header names if any exist
  const columns: string[] = [];
  const seenHeaders = new Map<string, number>();
  for (const col of rawColumns) {
    const count = seenHeaders.get(col) || 0;
    seenHeaders.set(col, count + 1);
    columns.push(count === 0 ? col : `${col}_${count + 1}`);
  }

  const rows: Record<string, string>[] = result.data.map((rawRow) => {
    const normalized: Record<string, string> = {};
    columns.forEach((col, i) => {
      const sourceKey = rawColumns[i];
      const val = rawRow[sourceKey];
      normalized[col] = val === undefined || val === null ? '' : String(val).trim();
    });
    return normalized;
  });

  if (rows.length === 0) {
    throw new Error('The uploaded CSV file has no data rows.');
  }

  // Duplicate row detection
  const rowSignatures = new Set<string>();
  let duplicateRowCount = 0;
  for (const row of rows) {
    const sig = columns.map((c) => row[c]).join('\u0001');
    if (rowSignatures.has(sig)) {
      duplicateRowCount += 1;
    } else {
      rowSignatures.add(sig);
    }
  }

  // Profile each column
  let totalMissingCells = 0;
  const profiles: ColumnProfile[] = columns.map((col) => {
    let missingCount = 0;
    const rawValues: string[] = [];
    const numericValues: number[] = [];

    for (const row of rows) {
      const raw = row[col];
      if (isMissingValue(raw)) {
        missingCount += 1;
      } else {
        rawValues.push(raw);
        const num = parseNumericValue(raw);
        if (num !== null) numericValues.push(num);
      }
    }

    totalMissingCells += missingCount;
    const nonNullCount = rows.length - missingCount;
    const missingPct = rows.length > 0 ? (missingCount / rows.length) * 100 : 0;

    // Infer numeric vs categorical: >= 90% of non-missing values parse cleanly as finite numbers
    const isNumeric = nonNullCount > 0 && numericValues.length / nonNullCount >= 0.9;
    const type: ColumnType = isNumeric ? 'numeric' : 'categorical';

    const freqMap = new Map<string, number>();
    for (const val of rawValues) {
      freqMap.set(val, (freqMap.get(val) || 0) + 1);
    }
    const uniqueCount = freqMap.size;
    const isConstant = uniqueCount <= 1;

    const lowerName = col.toLowerCase();
    const idNameMatch =
      lowerName === 'id' ||
      lowerName.endsWith('_id') ||
      lowerName.startsWith('id_') ||
      lowerName === 'uuid' ||
      lowerName === 'index' ||
      lowerName === 'row_id';
    const isLikelyId =
      (idNameMatch && uniqueCount >= nonNullCount * 0.9) ||
      (!isNumeric && nonNullCount >= 20 && uniqueCount === nonNullCount && uniqueCount > 15);

    if (isNumeric && numericValues.length > 0) {
      const sorted = [...numericValues].sort((a, b) => a - b);
      const n = sorted.length;
      const mean = sorted.reduce((acc, v) => acc + v, 0) / n;
      const variance =
        n > 1 ? sorted.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / n : 0;
      const std = Math.sqrt(variance);
      const skewness =
        std > 1e-12 && n > 2
          ? sorted.reduce((acc, v) => acc + Math.pow((v - mean) / std, 3), 0) / n
          : 0;

      return {
        name: col,
        type,
        nonNullCount,
        missingCount,
        missingPct,
        uniqueCount,
        mean,
        std,
        min: sorted[0],
        q25: quantile(sorted, 0.25),
        median: quantile(sorted, 0.5),
        q75: quantile(sorted, 0.75),
        max: sorted[n - 1],
        skewness,
        isConstant,
        isLikelyId,
      };
    }

    const topValues = Array.from(freqMap.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6)
      .map(([value, count]) => ({
        value,
        count,
        pct: nonNullCount > 0 ? (count / nonNullCount) * 100 : 0,
      }));

    return {
      name: col,
      type: 'categorical',
      nonNullCount,
      missingCount,
      missingPct,
      uniqueCount,
      topValues,
      isConstant,
      isLikelyId,
    };
  });

  const totalCells = rows.length * columns.length;
  const totalMissingPct = totalCells > 0 ? (totalMissingCells / totalCells) * 100 : 0;

  return {
    fileName,
    rows,
    columns,
    rowCount: rows.length,
    duplicateRowCount,
    totalMissingCells,
    totalMissingPct,
    profiles,
  };
}

export function inferTaskType(dataset: ParsedDataset, targetColumn: string): TaskType {
  const profile = dataset.profiles.find((p) => p.name === targetColumn);
  if (!profile) return 'classification';
  if (profile.type === 'categorical') return 'classification';

  // Numeric target: if very few distinct integer-like classes (<= 10 and < 15% of rows), treat as classification
  if (profile.uniqueCount <= 10 && profile.uniqueCount < Math.max(12, dataset.rowCount * 0.15)) {
    const allIntegers = dataset.rows.every((r) => {
      const val = parseNumericValue(r[targetColumn]);
      return val === null || Number.isInteger(val);
    });
    if (allIntegers) return 'classification';
  }
  return 'regression';
}
