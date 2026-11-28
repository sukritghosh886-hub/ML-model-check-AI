import { isMissingValue, parseNumericValue } from './csvProcessor';
import { createRng, shuffleIndices } from './random';
import type { ColumnProfile, ParsedDataset, TaskType } from './types';

export interface EncodedDataset {
  X: number[][];
  featureNames: string[];
  // Maps each encoded column back to its original dataset column name for aggregated importance
  sourceFeatureMap: string[];
}

export interface LeakageSuspect {
  column: string;
  reason: string;
  score: number;
}

/**
 * Leakage-free preprocessor: fits imputers, one-hot categories, and z-score scalers
 * STRICTLY on training indices, then transforms any split using training-fitted parameters.
 */
export class LeakageFreePreprocessor {
  private selectedFeatures: string[];
  private profilesMap: Map<string, ColumnProfile>;
  private numericMedians = new Map<string, number>();
  private numericMeans = new Map<string, number>();
  private numericStds = new Map<string, number>();
  private categoricalModes = new Map<string, string>();
  private categoricalCategories = new Map<string, string[]>();
  private encodedFeatureNames: string[] = [];
  private sourceFeatureMap: string[] = [];

  constructor(selectedFeatures: string[], profiles: ColumnProfile[]) {
    this.selectedFeatures = selectedFeatures;
    this.profilesMap = new Map(profiles.map((p) => [p.name, p]));
  }

  fit(rows: Record<string, string>[], trainIndices: number[]): void {
    this.numericMedians.clear();
    this.numericMeans.clear();
    this.numericStds.clear();
    this.categoricalModes.clear();
    this.categoricalCategories.clear();
    this.encodedFeatureNames = [];
    this.sourceFeatureMap = [];

    for (const col of this.selectedFeatures) {
      const profile = this.profilesMap.get(col);
      if (!profile) continue;

      if (profile.type === 'numeric') {
        const vals: number[] = [];
        for (const idx of trainIndices) {
          const num = parseNumericValue(rows[idx]?.[col]);
          if (num !== null) vals.push(num);
        }
        const sorted = [...vals].sort((a, b) => a - b);
        const median =
          sorted.length > 0 ? sorted[Math.floor(sorted.length / 2)] : 0;
        this.numericMedians.set(col, median);

        // Impute train values with median before computing train mean & std
        const imputed = trainIndices.map((idx) => {
          const num = parseNumericValue(rows[idx]?.[col]);
          return num !== null ? num : median;
        });
        const mean =
          imputed.length > 0
            ? imputed.reduce((a, b) => a + b, 0) / imputed.length
            : 0;
        const variance =
          imputed.length > 1
            ? imputed.reduce((a, b) => a + (b - mean) * (b - mean), 0) /
              imputed.length
            : 1;
        const std = Math.sqrt(variance) > 1e-9 ? Math.sqrt(variance) : 1;

        this.numericMeans.set(col, mean);
        this.numericStds.set(col, std);
        this.encodedFeatureNames.push(col);
        this.sourceFeatureMap.push(col);
      } else {
        // Categorical: compute mode and top categories (max 12 per feature to prevent feature explosion)
        const counts = new Map<string, number>();
        for (const idx of trainIndices) {
          const raw = rows[idx]?.[col];
          if (!isMissingValue(raw)) {
            counts.set(raw, (counts.get(raw) || 0) + 1);
          }
        }
        const sortedCats = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
        const mode = sortedCats[0]?.[0] ?? 'MISSING';
        this.categoricalModes.set(col, mode);

        const keptCats = sortedCats.slice(0, 12).map(([cat]) => cat);
        this.categoricalCategories.set(col, keptCats);

        if (keptCats.length <= 1) {
          // Single-value binary fallback
          this.encodedFeatureNames.push(col);
          this.sourceFeatureMap.push(col);
        } else {
          for (const cat of keptCats) {
            this.encodedFeatureNames.push(`${col}=${cat}`);
            this.sourceFeatureMap.push(col);
          }
        }
      }
    }
  }

  transform(rows: Record<string, string>[], indices: number[]): EncodedDataset {
    const X: number[][] = [];

    for (const idx of indices) {
      const row = rows[idx];
      const vec: number[] = [];

      for (const col of this.selectedFeatures) {
        const profile = this.profilesMap.get(col);
        if (!profile) continue;

        if (profile.type === 'numeric') {
          const median = this.numericMedians.get(col) ?? 0;
          const mean = this.numericMeans.get(col) ?? 0;
          const std = this.numericStds.get(col) ?? 1;
          const parsed = parseNumericValue(row?.[col]);
          const val = parsed !== null ? parsed : median;
          vec.push((val - mean) / std);
        } else {
          const mode = this.categoricalModes.get(col) ?? 'MISSING';
          const raw = row?.[col];
          const val = isMissingValue(raw) ? mode : raw;
          const cats = this.categoricalCategories.get(col) || [];
          if (cats.length <= 1) {
            vec.push(val === cats[0] ? 1 : 0);
          } else {
            for (const cat of cats) {
              vec.push(val === cat ? 1 : 0);
            }
          }
        }
      }

      X.push(vec);
    }

    return {
      X,
      featureNames: [...this.encodedFeatureNames],
      sourceFeatureMap: [...this.sourceFeatureMap],
    };
  }
}

export function extractValidRowIndices(
  dataset: ParsedDataset,
  targetColumn: string,
  taskType: TaskType
): { validIndices: number[]; droppedTargetRows: number } {
  const validIndices: number[] = [];
  let droppedTargetRows = 0;

  dataset.rows.forEach((row, idx) => {
    const rawTarget = row[targetColumn];
    if (isMissingValue(rawTarget)) {
      droppedTargetRows += 1;
      return;
    }
    if (taskType === 'regression') {
      const num = parseNumericValue(rawTarget);
      if (num === null) {
        droppedTargetRows += 1;
        return;
      }
    }
    validIndices.push(idx);
  });

  return { validIndices, droppedTargetRows };
}

export function splitTrainTest(
  validIndices: number[],
  dataset: ParsedDataset,
  targetColumn: string,
  taskType: TaskType,
  testSize: number,
  seed: number,
  stratified: boolean
): { trainIndices: number[]; testIndices: number[]; usedStratified: boolean } {
  const rng = createRng(seed);

  if (taskType === 'classification' && stratified) {
    const groups = new Map<string, number[]>();
    for (const idx of validIndices) {
      const label = dataset.rows[idx][targetColumn];
      const arr = groups.get(label) || [];
      arr.push(idx);
      groups.set(label, arr);
    }

    // Only stratify if every class has at least 2 samples
    const canStratify = Array.from(groups.values()).every((g) => g.length >= 2);
    if (canStratify && groups.size >= 2) {
      const trainIndices: number[] = [];
      const testIndices: number[] = [];

      for (const group of groups.values()) {
        const shuffledOrder = shuffleIndices(group.length, rng);
        const testCount = Math.max(1, Math.round(group.length * testSize));
        const clampedTestCount = Math.min(testCount, group.length - 1);
        shuffledOrder.forEach((pos, k) => {
          if (k < clampedTestCount) testIndices.push(group[pos]);
          else trainIndices.push(group[pos]);
        });
      }

      // Shuffle combined splits
      const trainShuffled = shuffleIndices(trainIndices.length, rng).map((i) => trainIndices[i]);
      const testShuffled = shuffleIndices(testIndices.length, rng).map((i) => testIndices[i]);
      return { trainIndices: trainShuffled, testIndices: testShuffled, usedStratified: true };
    }
  }

  const order = shuffleIndices(validIndices.length, rng);
  const testCount = Math.max(1, Math.min(validIndices.length - 2, Math.round(validIndices.length * testSize)));
  const testIndices = order.slice(0, testCount).map((pos) => validIndices[pos]);
  const trainIndices = order.slice(testCount).map((pos) => validIndices[pos]);

  return { trainIndices, testIndices, usedStratified: false };
}

export function createKFoldSplits(
  validIndices: number[],
  dataset: ParsedDataset,
  targetColumn: string,
  taskType: TaskType,
  folds: number,
  seed: number,
  stratified: boolean
): Array<{ train: number[]; val: number[] }> {
  const rng = createRng(seed + 101);
  const bucketed: number[][] = Array.from({ length: folds }, () => []);

  if (taskType === 'classification' && stratified) {
    const groups = new Map<string, number[]>();
    for (const idx of validIndices) {
      const label = dataset.rows[idx][targetColumn];
      const arr = groups.get(label) || [];
      arr.push(idx);
      groups.set(label, arr);
    }
    let pointer = 0;
    for (const group of groups.values()) {
      const shuffled = shuffleIndices(group.length, rng);
      for (const pos of shuffled) {
        bucketed[pointer % folds].push(group[pos]);
        pointer += 1;
      }
    }
  } else {
    const shuffled = shuffleIndices(validIndices.length, rng);
    shuffled.forEach((pos, idx) => {
      bucketed[idx % folds].push(validIndices[pos]);
    });
  }

  return bucketed.map((val, foldIdx) => {
    const train: number[] = [];
    bucketed.forEach((b, j) => {
      if (j !== foldIdx) train.push(...b);
    });
    return { train, val };
  });
}

export function detectLeakageSuspects(
  dataset: ParsedDataset,
  selectedFeatures: string[],
  targetColumn: string,
  taskType: TaskType,
  trainIndices: number[],
  testIndices: number[]
): LeakageSuspect[] {
  const suspects: LeakageSuspect[] = [];
  const profilesMap = new Map(dataset.profiles.map((p) => [p.name, p]));
  const targetLower = targetColumn.toLowerCase();

  for (const col of selectedFeatures) {
    const profile = profilesMap.get(col);
    if (!profile) continue;

    // 1. Identifier-like columns
    if (profile.isLikelyId) {
      suspects.push({
        column: col,
        reason: `Acts like a unique row identifier (${profile.uniqueCount} unique values across ${profile.nonNullCount} rows), which can cause spurious memorization.`,
        score: 0.9,
      });
      continue;
    }

    // 2. Suspicious column naming mirroring target
    const colLower = col.toLowerCase();
    if (
      colLower.includes('target') ||
      colLower.includes('label') ||
      colLower.includes('actual') ||
      colLower.includes('predicted') ||
      colLower.includes('leak') ||
      (targetLower.length > 3 && colLower.includes(targetLower))
    ) {
      suspects.push({
        column: col,
        reason: `Column name "${col}" closely resembles a target or post-outcome variable ("${targetColumn}"). Verify it is known prior to prediction time.`,
        score: 0.78,
      });
    }

    // 3. Extreme correlation / target dominance check
    if (taskType === 'regression' && profile.type === 'numeric') {
      const xs: number[] = [];
      const ys: number[] = [];
      for (const row of dataset.rows) {
        const xv = parseNumericValue(row[col]);
        const yv = parseNumericValue(row[targetColumn]);
        if (xv !== null && yv !== null) {
          xs.push(xv);
          ys.push(yv);
        }
      }
      if (xs.length >= 10) {
        const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
        const my = ys.reduce((a, b) => a + b, 0) / ys.length;
        let num = 0;
        let dx = 0;
        let dy = 0;
        for (let i = 0; i < xs.length; i++) {
          const ax = xs[i] - mx;
          const ay = ys[i] - my;
          num += ax * ay;
          dx += ax * ax;
          dy += ay * ay;
        }
        const denom = Math.sqrt(dx * dy);
        const corr = denom > 1e-12 ? Math.abs(num / denom) : 0;
        if (corr > 0.96) {
          suspects.push({
            column: col,
            reason: `Near-deterministic Pearson correlation (|r| = ${corr.toFixed(3)}) with "${targetColumn}". Check whether "${col}" is derived from the target.`,
            score: corr,
          });
        }
      }
    } else if (taskType === 'classification' && profile.type === 'categorical') {
      // Check if each category maps almost 100% deterministically to a single target class
      const catTargetCounts = new Map<string, Map<string, number>>();
      for (const row of dataset.rows) {
        const fv = row[col];
        const tv = row[targetColumn];
        if (isMissingValue(fv) || isMissingValue(tv)) continue;
        const inner = catTargetCounts.get(fv) || new Map<string, number>();
        inner.set(tv, (inner.get(tv) || 0) + 1);
        catTargetCounts.set(fv, inner);
      }
      let pureCorrect = 0;
      let total = 0;
      for (const inner of catTargetCounts.values()) {
        let maxC = 0;
        let sumC = 0;
        for (const c of inner.values()) {
          sumC += c;
          if (c > maxC) maxC = c;
        }
        pureCorrect += maxC;
        total += sumC;
      }
      const purity = total > 0 ? pureCorrect / total : 0;
      if (total >= 20 && profile.uniqueCount <= Math.max(15, total * 0.35) && purity > 0.98) {
        suspects.push({
          column: col,
          reason: `Single feature "${col}" predicts "${targetColumn}" with ${(purity * 100).toFixed(1)}% purity on its own — strong data leakage risk.`,
          score: purity,
        });
      }
    }
  }

  // 4. Cross-split duplicate check (exact feature+target duplicates appearing in both train and test)
  const trainSet = new Set<string>();
  for (const idx of trainIndices) {
    const sig = selectedFeatures.map((c) => dataset.rows[idx][c]).join('\u0001');
    trainSet.add(sig);
  }
  let overlapCount = 0;
  for (const idx of testIndices) {
    const sig = selectedFeatures.map((c) => dataset.rows[idx][c]).join('\u0001');
    if (trainSet.has(sig)) overlapCount += 1;
  }
  if (overlapCount > 0) {
    suspects.push({
      column: 'Cross-Split Duplicates',
      reason: `${overlapCount} test sample(s) have identical feature vectors to training samples, which can inflate test metrics.`,
      score: Math.min(1, overlapCount / Math.max(1, testIndices.length)),
    });
  }

  return suspects;
}
