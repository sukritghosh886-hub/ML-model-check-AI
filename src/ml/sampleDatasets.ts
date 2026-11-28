import { createRng } from './random';

export interface SampleDatasetEntry {
  id: string;
  name: string;
  kind: 'classification' | 'regression' | 'external_predictions';
  description: string;
  targetColumn: string;
  csvText: string;
}

function buildHeartRiskCsv(): string {
  const rng = createRng(2026);
  const rows = [
    'age,resting_bp,cholesterol,max_hr,st_depression,chest_pain_type,exercise_angina,risk_label',
  ];
  const painTypes = ['typical', 'atypical', 'non_anginal', 'asymptomatic'];

  for (let i = 0; i < 220; i++) {
    const age = Math.round(32 + rng() * 43);
    const cp = painTypes[Math.floor(rng() * painTypes.length)];
    const exAngina = rng() < (cp === 'asymptomatic' ? 0.58 : 0.22) ? 'yes' : 'no';
    const bp = Math.round(105 + age * 0.45 + (rng() - 0.5) * 28);
    const chol = i % 29 === 0 ? 'NA' : Math.round(170 + age * 0.9 + (rng() - 0.45) * 65);
    const maxHr = Math.round(195 - age * 0.72 + (exAngina === 'yes' ? -18 : 6) + (rng() - 0.5) * 24);
    const stDep = Math.max(
      0,
      Number(((exAngina === 'yes' ? 1.4 : 0.4) + (cp === 'asymptomatic' ? 0.9 : 0) + (rng() - 0.4) * 1.4).toFixed(2))
    );

    const riskScore =
      (age - 52) * 0.045 +
      (bp - 132) * 0.02 +
      (148 - maxHr) * 0.032 +
      stDep * 0.85 +
      (cp === 'asymptomatic' ? 1.15 : -0.3) +
      (exAngina === 'yes' ? 1.1 : -0.25) +
      (rng() - 0.5) * 0.9;

    const label = riskScore > 0.35 ? 'High Risk' : 'Low Risk';
    rows.push(`${age},${bp},${chol},${maxHr},${stDep},${cp},${exAngina},${label}`);
  }
  return rows.join('\n');
}

function buildCustomerChurnCsv(): string {
  const rng = createRng(7741);
  const rows = [
    'customer_id,tenure_months,monthly_spend,support_tickets,contract_type,autopay,churn_status',
  ];
  const contracts = ['month_to_month', 'one_year', 'two_year'];

  for (let i = 0; i < 240; i++) {
    const custId = `CUST-${10000 + i}`;
    const contract = contracts[Math.floor(rng() * contracts.length)];
    const tenure =
      contract === 'month_to_month'
        ? Math.round(1 + rng() * 22)
        : Math.round(10 + rng() * 58);
    const spend = Number((35 + rng() * 95).toFixed(2));
    const tickets = Math.max(0, Math.round((contract === 'month_to_month' ? 2.4 : 0.7) + (rng() - 0.3) * 3));
    const autopay = rng() < 0.62 ? 'enabled' : 'manual';

    const logit =
      -1.25 +
      (contract === 'month_to_month' ? 1.35 : -0.95) +
      (tickets >= 3 ? 1.15 : -0.3) +
      (tenure < 12 ? 0.85 : -0.6) +
      (autopay === 'manual' ? 0.45 : -0.35) +
      (spend > 95 ? 0.45 : 0) +
      (rng() - 0.5) * 0.7;

    const churn = logit > 0.65 ? 'Churned' : 'Retained';
    rows.push(`${custId},${tenure},${spend},${tickets},${contract},${autopay},${churn}`);
  }
  // Inject 3 duplicate rows intentionally for data quality detection demo
  rows.push(rows[5], rows[14], rows[27]);
  return rows.join('\n');
}

function buildHousingRegressionCsv(): string {
  const rng = createRng(9103);
  const rows = [
    'sqft,bedrooms,bathrooms,age_years,distance_transit_km,neighborhood_tier,school_score,price_usd',
  ];
  const tiers = ['Standard', 'Suburban', 'Prime'];

  for (let i = 0; i < 200; i++) {
    const sqft = Math.round(850 + rng() * 2400);
    const beds = Math.max(1, Math.min(6, Math.round(sqft / 620 + (rng() - 0.5))));
    const baths = Number(Math.max(1, Math.min(4.5, beds * 0.75 + (rng() - 0.5) * 0.5)).toFixed(1));
    const age = Math.round(rng() * 55);
    const transit = Number((0.4 + rng() * 9.5).toFixed(2));
    const tier = tiers[Math.floor(rng() * tiers.length)];
    const school = i % 35 === 0 ? 'NA' : Number((4.5 + rng() * 5.2).toFixed(1));
    const schoolVal = school === 'NA' ? 7.0 : Number(school);

    const tierBonus = tier === 'Prime' ? 115000 : tier === 'Suburban' ? 42000 : 0;
    const price = Math.round(
      95000 +
        sqft * 185 +
        beds * 14000 +
        baths * 18500 -
        age * 1150 -
        transit * 6400 +
        schoolVal * 12500 +
        tierBonus +
        (rng() - 0.5) * 32000
    );
    rows.push(`${sqft},${beds},${baths},${age},${transit},${tier},${school},${price}`);
  }
  return rows.join('\n');
}

function buildExternalPythonPredictionsCsv(): string {
  const rng = createRng(5512);
  const rows = ['sample_id,actual_label,predicted_label,prob_positive,region'];
  const regions = ['North', 'South', 'East', 'West'];

  for (let i = 0; i < 160; i++) {
    const isPos = rng() < 0.34;
    const actual = isPos ? 'Positive' : 'Negative';
    const rawProb = isPos ? 0.45 + rng() * 0.54 : 0.04 + rng() * 0.55;
    const prob = Number(Math.min(0.99, Math.max(0.01, rawProb)).toFixed(4));
    const predicted = prob >= 0.5 ? 'Positive' : 'Negative';
    const region = regions[i % regions.length];
    rows.push(`EXT-${100 + i},${actual},${predicted},${prob},${region}`);
  }
  return rows.join('\n');
}

export const SAMPLE_DATASETS: SampleDatasetEntry[] = [
  {
    id: 'heart_risk',
    name: 'Heart Risk Clinical Dataset',
    kind: 'classification',
    description: '220 patient records with clinical vitals, missing values, and binary cardiovascular risk.',
    targetColumn: 'risk_label',
    csvText: buildHeartRiskCsv(),
  },
  {
    id: 'customer_churn',
    name: 'Customer Churn Telemetry',
    kind: 'classification',
    description: '243 SaaS account records featuring class imbalance, ID column leakage risk, and duplicate rows.',
    targetColumn: 'churn_status',
    csvText: buildCustomerChurnCsv(),
  },
  {
    id: 'housing_prices',
    name: 'Residential Housing Valuation',
    kind: 'regression',
    description: '200 property listings predicting sale price from structural, location, and school features.',
    targetColumn: 'price_usd',
    csvText: buildHousingRegressionCsv(),
  },
  {
    id: 'external_python_preds',
    name: 'External Scikit-Learn Predictions',
    kind: 'external_predictions',
    description: '160 exported test predictions (actual_label, predicted_label, prob_positive) from an external Python model.',
    targetColumn: 'actual_label',
    csvText: buildExternalPythonPredictionsCsv(),
  },
];
