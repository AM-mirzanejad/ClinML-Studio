const UI_I18N = {
  en: {
    uiSubtitle: 'No-Code Tabular ML • Live Predictor • Stratified CV • Batch CSV Scoring',
    uiUploadCsv: '📂 Upload CSV',
    btnDownloadCsv: '⬇ Sample CSV',
    btnRunBench: '▶ Run Benchmark',
    btnExportScoredCsv: 'Scored CSV',
    btnExportJson: 'JSON',
    btnExportMd: 'Markdown',
    lblChampion: 'Champion Model',
    lblAuc: 'Best ROC-AUC',
    lblSamples: 'Samples & Features',
    lblPrevalence: 'Positive Class Rate',
    hInsights: '💡 Plain-Language Insights & Data Health',
    hPredictor: '🔮 Live What-If Predictor (Test Any New Case)',
    lblPredProb: 'Predicted Positive Probability',
    hLeaderboard: '🏆 Model Leaderboard (Leakage-Free Stratified CV)',
    thModel: 'Model',
    thAcc: 'Accuracy',
    thPrec: 'Precision',
    thRec: 'Recall',
    thBrier: 'Brier ↓',
    hRoc: '📈 ROC Curves (Multi-Model Overlay)',
    hImportance: '🧬 Permutation Feature Importance',
    hThreshold: '🎚️ Decision Threshold & Confusion Matrix',
    hPreview: '🔬 Dataset Preview (First 6 Rows)',
    tp: 'True Pos', fp: 'False Pos', fn: 'False Neg', tn: 'True Neg',
  },
  fa: {
    uiSubtitle: 'یادگیری ماشین بدون کد • پیش‌بینی زنده • اعتبارسنجی متقاطع • خروجی CSV امتیازدهی‌شده',
    uiUploadCsv: '📂 آپلود CSV',
    btnDownloadCsv: '⬇ دانلود نمونه CSV',
    btnRunBench: '▶ اجرای بنچمارک',
    btnExportScoredCsv: 'خروجی CSV پیش‌بینی',
    btnExportJson: 'خروجی JSON',
    btnExportMd: 'گزارش Markdown',
    lblChampion: 'مدل برتر',
    lblAuc: 'بهترین ROC-AUC',
    lblSamples: 'تعداد نمونه و ویژگی',
    lblPrevalence: 'نرخ کلاس مثبت',
    hInsights: '💡 تحلیل ساده و سلامت داده‌ها',
    hPredictor: '🔮 پیش‌بینی زنده (تست یک نمونه یا بیمار جدید)',
    lblPredProb: 'احتمال پیش‌بینی‌شدهٔ کلاس مثبت',
    hLeaderboard: '🏆 جدول رتبه‌بندی مدل‌ها (بدون نشت داده)',
    thModel: 'مدل',
    thAcc: 'دقت (Accuracy)',
    thPrec: 'Precision',
    thRec: 'حساسیت (Recall)',
    thBrier: 'امتیاز Brier ↓',
    hRoc: '📈 نمودار ROC (مقایسه مدل‌ها)',
    hImportance: '🧬 اهمیت ویژگی‌ها (Permutation Importance)',
    hThreshold: '🎚️ آستانه تصمیم‌گیری و ماتریس درهم‌ریختگی',
    hPreview: '🔬 پیش‌نمایش دیتاست (۶ ردیف اول)',
    tp: 'مثبت درست (TP)', fp: 'مثبت کاذب (FP)', fn: 'منفی کاذب (FN)', tn: 'منفی درست (TN)',
  },
};

const MODEL_COLORS = ['#38bdf8', '#34d399', '#fbbf24', '#f472b6'];
const el = (id) => document.getElementById(id);

let currentDataset = null;
let currentSuite = null;
let currentLang = 'en';
let fullChampionPredict = null;

function node(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function svgNode(tag, attrs) {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, String(v)));
  return n;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  return Math.sqrt(-2 * Math.log(Math.max(rng(), 1e-9))) * Math.cos(2 * Math.PI * rng());
}

function generateClinicalDataset(name) {
  const seeds = { heart_failure: 42, stroke_risk: 108, diabetes_readmit: 256, hr_churn: 314, credit_risk: 512, student_success: 777 };
  const rng = mulberry32(seeds[name] || 42);
  const rows = [];

  if (name === 'heart_failure') {
    for (let i = 0; i < 360; i++) {
      const age = Math.round(45 + rng() * 42);
      const ejection_fraction = Math.round(20 + rng() * 45);
      const serum_creatinine = Number((0.6 + rng() * 2.4).toFixed(2));
      const serum_sodium = Math.round(126 + rng() * 18);
      const anaemia = rng() < 0.42 ? 1 : 0;
      const logit = 0.045 * (age - 62) - 0.09 * (ejection_fraction - 38) + 0.75 * (serum_creatinine - 1.3) - 0.07 * (serum_sodium - 136) + 0.35 * anaemia + randn(rng) * 0.7;
      rows.push({ age, ejection_fraction, serum_creatinine, serum_sodium, anaemia, DEATH_EVENT: 1 / (1 + Math.exp(-logit)) > 0.5 ? 1 : 0 });
    }
    return { name, target: 'DEATH_EVENT', rows };
  }
  if (name === 'stroke_risk') {
    const workTypes = ['Private', 'Self-employed', 'Govt_job'];
    for (let i = 0; i < 320; i++) {
      const age = Math.round(28 + rng() * 54);
      const avg_glucose_level = Number((72 + rng() * 155).toFixed(1));
      const bmi = Number((19 + rng() * 19).toFixed(1));
      const hypertension = rng() < 0.28 ? 1 : 0;
      const work_type = workTypes[Math.floor(rng() * workTypes.length)];
      const logit = 0.06 * (age - 56) + 0.012 * (avg_glucose_level - 115) + 0.85 * hypertension + 0.03 * (bmi - 28) + (work_type === 'Self-employed' ? 0.25 : 0) + randn(rng) * 0.75;
      rows.push({ age, avg_glucose_level, bmi, hypertension, work_type, stroke: 1 / (1 + Math.exp(-logit)) > 0.52 ? 1 : 0 });
    }
    return { name, target: 'stroke', rows };
  }
  if (name === 'hr_churn') {
    const depts = ['Engineering', 'Sales', 'Operations', 'Support'];
    for (let i = 0; i < 340; i++) {
      const satisfaction = Number((0.2 + rng() * 0.78).toFixed(2));
      const monthly_hours = Math.round(130 + rng() * 165);
      const tenure_years = Math.round(1 + rng() * 9);
      const overtime = rng() < 0.35 ? 1 : 0;
      const department = depts[Math.floor(rng() * depts.length)];
      const logit = -2.8 * (satisfaction - 0.55) + 0.015 * (monthly_hours - 205) + 0.9 * overtime - 0.14 * (tenure_years - 4) + randn(rng) * 0.65;
      rows.push({ satisfaction, monthly_hours, tenure_years, overtime, department, left_company: 1 / (1 + Math.exp(-logit)) > 0.5 ? 1 : 0 });
    }
    return { name, target: 'left_company', rows };
  }
  if (name === 'credit_risk') {
    for (let i = 0; i < 350; i++) {
      const credit_score = Math.round(480 + rng() * 340);
      const debt_to_income = Number((0.08 + rng() * 0.62).toFixed(2));
      const loan_amount_k = Math.round(5 + rng() * 85);
      const late_payments = Math.round(rng() * 5);
      const home_owner = rng() < 0.52 ? 'Mortgage' : 'Rent';
      const logit = -0.014 * (credit_score - 650) + 2.6 * (debt_to_income - 0.35) + 0.48 * (late_payments - 1.5) + 0.012 * (loan_amount_k - 35) + randn(rng) * 0.65;
      rows.push({ credit_score, debt_to_income, loan_amount_k, late_payments, home_owner, default_risk: 1 / (1 + Math.exp(-logit)) > 0.5 ? 1 : 0 });
    }
    return { name, target: 'default_risk', rows };
  }
  if (name === 'student_success') {
    for (let i = 0; i < 320; i++) {
      const attendance_pct = Math.round(45 + rng() * 55);
      const study_hours_wk = Number((2 + rng() * 24).toFixed(1));
      const midterm_score = Math.round(35 + rng() * 63);
      const assignments_done = Math.round(3 + rng() * 7);
      const logit = 0.06 * (attendance_pct - 72) + 0.14 * (study_hours_wk - 11) + 0.07 * (midterm_score - 64) + 0.25 * (assignments_done - 6) + randn(rng) * 0.65;
      rows.push({ attendance_pct, study_hours_wk, midterm_score, assignments_done, passed: 1 / (1 + Math.exp(-logit)) > 0.5 ? 1 : 0 });
    }
    return { name, target: 'passed', rows };
  }
  for (let i = 0; i < 300; i++) {
    const hba1c = Number((5.2 + rng() * 5.8).toFixed(1));
    const time_in_hospital = Math.round(1 + rng() * 11);
    const prior_visits = Math.round(rng() * 5);
    const num_medications = Math.round(4 + rng() * 22);
    const insulin = rng() < 0.45 ? 'Up' : 'Steady';
    const logit = 0.45 * (hba1c - 7.5) + 0.14 * (time_in_hospital - 5) + 0.35 * (prior_visits - 1.5) + 0.04 * (num_medications - 12) + (insulin === 'Up' ? 0.4 : 0) + randn(rng) * 0.7;
    rows.push({ hba1c, time_in_hospital, prior_visits, num_medications, insulin, readmitted: 1 / (1 + Math.exp(-logit)) > 0.5 ? 1 : 0 });
  }
  return { name: 'diabetes_readmit', target: 'readmitted', rows };
}

function parseCsvText(text) {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 10) throw new Error('CSV must contain header + at least 10 rows.');
  const headers = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
  const rows = lines.slice(1).map((line) => {
    const vals = line.split(',').map((v) => v.trim().replace(/^"|"$/g, ''));
    const obj = {};
    headers.forEach((h, idx) => {
      const raw = vals[idx] ?? '';
      const num = Number(raw);
      obj[h] = raw !== '' && !Number.isNaN(num) ? num : raw;
    });
    return obj;
  });
  return { headers, rows };
}

function buildEncoder(trainRows, featureCols) {
  const numCols = [];
  const catCols = [];
  featureCols.forEach((col) => {
    const numCount = trainRows.filter((r) => typeof r[col] === 'number' && !Number.isNaN(r[col])).length;
    if (numCount >= trainRows.length * 0.7) numCols.push(col);
    else catCols.push(col);
  });

  const stats = numCols.map((col) => {
    const vals = trainRows.map((r) => Number(r[col])).filter((v) => !Number.isNaN(v)).sort((a, b) => a - b);
    const med = vals.length ? vals[Math.floor(vals.length / 2)] : 0;
    const mean = vals.reduce((s, v) => s + v, 0) / Math.max(vals.length, 1);
    const std = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(vals.length, 1)) || 1;
    const min = vals[0] ?? 0;
    const max = vals[vals.length - 1] ?? 1;
    return { col, med, mean, std, min, max };
  });

  const catMaps = catCols.map((col) => ({
    col,
    uniq: Array.from(new Set(trainRows.map((r) => String(r[col] ?? '')))).slice(0, 8),
  }));

  const transform = (rows) => rows.map((r) => {
    const vec = [];
    stats.forEach((s) => {
      const v = typeof r[s.col] === 'number' && !Number.isNaN(r[s.col]) ? r[s.col] : s.med;
      vec.push((v - s.mean) / s.std);
    });
    catMaps.forEach((m) => {
      const val = String(r[m.col] ?? '');
      m.uniq.forEach((u) => vec.push(val === u ? 1 : 0));
    });
    return vec;
  });

  return { stats, catMaps, transform };
}

function trainLogistic(X, y) {
  const d = X[0].length;
  const w = new Array(d).fill(0);
  let b = 0;
  for (let epoch = 0; epoch < 120; epoch++) {
    const gw = new Array(d).fill(0);
    let gb = 0;
    for (let i = 0; i < X.length; i++) {
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * X[i][j];
      const err = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z)))) - y[i];
      gb += err;
      for (let j = 0; j < d; j++) gw[j] += err * X[i][j];
    }
    b -= (0.12 * gb) / X.length;
    for (let j = 0; j < d; j++) w[j] -= 0.12 * (gw[j] / X.length + 0.02 * w[j]);
  }
  return (Xtest) => Xtest.map((row) => {
    let z = b;
    for (let j = 0; j < d; j++) z += w[j] * row[j];
    return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
  });
}

function trainGaussianNB(X, y) {
  const d = X[0].length;
  const stats = [0, 1].map((cls) => {
    const sub = X.filter((_, i) => y[i] === cls);
    const prior = sub.length / Math.max(X.length, 1);
    const mean = new Array(d).fill(0);
    const varr = new Array(d).fill(1);
    if (sub.length) {
      for (let j = 0; j < d; j++) {
        mean[j] = sub.reduce((s, r) => s + r[j], 0) / sub.length;
        varr[j] = sub.reduce((s, r) => s + (r[j] - mean[j]) ** 2, 0) / sub.length + 1e-4;
      }
    }
    return { prior, mean, varr };
  });
  return (Xtest) => Xtest.map((row) => {
    const lp = stats.map((st) => {
      let s = Math.log(Math.max(st.prior, 1e-6));
      for (let j = 0; j < d; j++) s -= 0.5 * (Math.log(2 * Math.PI * st.varr[j]) + ((row[j] - st.mean[j]) ** 2) / st.varr[j]);
      return s;
    });
    const m = Math.max(lp[0], lp[1]);
    return Math.exp(lp[1] - m) / (Math.exp(lp[0] - m) + Math.exp(lp[1] - m));
  });
}

function trainBaggedStumps(X, y) {
  const rng = mulberry32(77);
  const d = X[0].length;
  const stumps = [];
  for (let t = 0; t < 25; t++) {
    const idx = Array.from({ length: X.length }, () => Math.floor(rng() * X.length));
    let best = { feat: 0, thr: 0, pLeft: 0.5, pRight: 0.5, gini: 999 };
    for (let f = 0; f < d; f++) {
      const thr = X[idx[Math.floor(rng() * idx.length)]][f];
      let l1 = 0, l0 = 0, r1 = 0, r0 = 0;
      idx.forEach((i) => {
        if (X[i][f] <= thr) { if (y[i] === 1) l1++; else l0++; }
        else { if (y[i] === 1) r1++; else r0++; }
      });
      const nl = l1 + l0 || 1, nr = r1 + r0 || 1;
      const g = (nl * (1 - (l1 / nl) ** 2 - (l0 / nl) ** 2) + nr * (1 - (r1 / nr) ** 2 - (r0 / nr) ** 2)) / idx.length;
      if (g < best.gini) best = { feat: f, thr, pLeft: l1 / nl, pRight: r1 / nr, gini: g };
    }
    stumps.push(best);
  }
  return (Xtest) => Xtest.map((row) => stumps.reduce((s, st) => s + (row[st.feat] <= st.thr ? st.pLeft : st.pRight), 0) / stumps.length);
}

function trainKNN(X, y, k = 7) {
  return (Xtest) => Xtest.map((row) => {
    const dists = X.map((tr, i) => {
      let s = 0;
      for (let j = 0; j < row.length; j++) s += (row[j] - tr[j]) ** 2;
      return { d: Math.sqrt(s) + 1e-4, y: y[i] };
    }).sort((a, b) => a.d - b.d).slice(0, k);
    let wSum = 0, ySum = 0;
    dists.forEach((it) => { const w = 1 / it.d; wSum += w; ySum += w * it.y; });
    return ySum / wSum;
  });
}

function computeMetrics(yTrue, yProb, threshold = 0.5) {
  let tp = 0, fp = 0, tn = 0, fn = 0, brier = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const pred = yProb[i] >= threshold ? 1 : 0;
    if (pred === 1 && yTrue[i] === 1) tp++;
    else if (pred === 1 && yTrue[i] === 0) fp++;
    else if (pred === 0 && yTrue[i] === 0) tn++;
    else fn++;
    brier += (yProb[i] - yTrue[i]) ** 2;
  }
  const acc = (tp + tn) / Math.max(yTrue.length, 1);
  const prec = tp / Math.max(tp + fp, 1);
  const rec = tp / Math.max(tp + fn, 1);
  const f1 = (2 * prec * rec) / Math.max(prec + rec, 1e-9);
  const spec = tn / Math.max(tn + fp, 1);

  const pairs = yProb.map((p, i) => ({ p, y: yTrue[i] })).sort((a, b) => b.p - a.p);
  const P = yTrue.filter((v) => v === 1).length || 1;
  const N = yTrue.length - P || 1;
  let rocAuc = 0, prAuc = 0, cumTp = 0, cumFp = 0, prevFpr = 0, prevTpr = 0, prevRec = 0;
  const rocPts = [[0, 0]];
  pairs.forEach((item) => {
    if (item.y === 1) cumTp++; else cumFp++;
    const tpr = cumTp / P;
    const fpr = cumFp / N;
    const pr = cumTp / (cumTp + cumFp);
    rocAuc += (fpr - prevFpr) * (tpr + prevTpr) * 0.5;
    prAuc += (tpr - prevRec) * pr;
    rocPts.push([fpr, tpr]);
    prevFpr = fpr; prevTpr = tpr; prevRec = tpr;
  });
  rocPts.push([1, 1]);
  return { tp, fp, tn, fn, acc, prec, rec, f1, spec, brier: brier / Math.max(yTrue.length, 1), rocAuc, prAuc, rocPts };
}

function runSuite(dataset, kFolds) {
  const rows = dataset.rows;
  const target = dataset.target;
  const featureCols = Object.keys(rows[0]).filter((c) => c !== target);
  const missingCells = rows.reduce((cnt, r) => cnt + featureCols.filter((c) => r[c] === '' || r[c] === null || r[c] === undefined).length, 0);

  const posIdx = [], negIdx = [];
  rows.forEach((r, i) => (Number(r[target]) === 1 ? posIdx : negIdx).push(i));
  const folds = Array.from({ length: kFolds }, () => []);
  posIdx.forEach((id, i) => folds[i % kFolds].push(id));
  negIdx.forEach((id, i) => folds[i % kFolds].push(id));

  const specs = [
    { name: 'Logistic Regression (L2)', fn: trainLogistic },
    { name: 'Gaussian Naive Bayes', fn: trainGaussianNB },
    { name: 'Bagged Stump Ensemble', fn: trainBaggedStumps },
    { name: 'Distance-Weighted KNN (k=7)', fn: trainKNN },
  ];

  const results = specs.map((spec) => {
    const oofTrue = [], oofProb = [];
    for (let f = 0; f < kFolds; f++) {
      const testSet = new Set(folds[f]);
      const trRows = rows.filter((_, i) => !testSet.has(i));
      const teRows = rows.filter((_, i) => testSet.has(i));
      const enc = buildEncoder(trRows, featureCols);
      const yTr = trRows.map((r) => (Number(r[target]) === 1 ? 1 : 0));
      const yTe = teRows.map((r) => (Number(r[target]) === 1 ? 1 : 0));
      const probs = spec.fn(enc.transform(trRows), yTr)(enc.transform(teRows));
      oofTrue.push(...yTe);
      oofProb.push(...probs);
    }
    return { name: spec.name, yTrue: oofTrue, yProb: oofProb, metrics: computeMetrics(oofTrue, oofProb, 0.5) };
  }).sort((a, b) => b.metrics.rocAuc - a.metrics.rocAuc);

  // Train full champion model for Live What-If Predictor
  const fullEnc = buildEncoder(rows, featureCols);
  const champSpec = specs.find((s) => s.name === results[0].name) || specs[0];
  const fullPredictFn = champSpec.fn(fullEnc.transform(rows), rows.map((r) => (Number(r[target]) === 1 ? 1 : 0)));
  fullChampionPredict = (rowObj) => fullPredictFn(fullEnc.transform([rowObj]))[0];

  // Permutation Importance
  const testSet = new Set(folds[0]);
  const trRows = rows.filter((_, i) => !testSet.has(i));
  const teRows = rows.filter((_, i) => testSet.has(i));
  const enc0 = buildEncoder(trRows, featureCols);
  const yTe0 = teRows.map((r) => (Number(r[target]) === 1 ? 1 : 0));
  const m0 = champSpec.fn(enc0.transform(trRows), trRows.map((r) => (Number(r[target]) === 1 ? 1 : 0)));
  const baseAuc = computeMetrics(yTe0, m0(enc0.transform(teRows))).rocAuc;
  const rng = mulberry32(99);
  const importance = featureCols.map((col) => {
    const permTe = teRows.map((r) => ({ ...r }));
    const colVals = permTe.map((r) => r[col]);
    for (let i = colVals.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [colVals[i], colVals[j]] = [colVals[j], colVals[i]];
    }
    permTe.forEach((r, i) => { r[col] = colVals[i]; });
    return { feature: col, drop: Math.max(0, baseAuc - computeMetrics(yTe0, m0(enc0.transform(permTe))).rocAuc) };
  }).sort((a, b) => b.drop - a.drop);

  return { datasetName: dataset.name, target, featureCols, fullEnc, nSamples: rows.length, nFeatures: featureCols.length, missingCells, posRate: posIdx.length / rows.length, kFolds, results, importance };
}

function renderInsights() {
  if (!currentSuite) return;
  const s = currentSuite;
  const champ = s.results[0];
  const auc = champ.metrics.rocAuc;
  const top1 = s.importance[0]?.feature || '—';
  const top2 = s.importance[1]?.feature || '—';
  const isFa = currentLang === 'fa';
  const balanced = s.posRate >= 0.25 && s.posRate <= 0.75;

  el('qualityBadge').textContent = isFa
    ? (s.missingCells === 0 && balanced ? 'سلامت داده: عالی' : `گمشده: ${s.missingCells}`)
    : (s.missingCells === 0 && balanced ? 'Data Health: Optimal' : `Missing cells: ${s.missingCells}`);

  const bullets = isFa ? [
    `مدل برتر «${champ.name}» با امتیاز ROC-AUC برابر ${auc.toFixed(3)} است (${auc >= 0.8 ? 'دقت قوی' : auc >= 0.7 ? 'دقت قابل قبول' : 'نیاز به ویژگی‌های بیشتر'}).`,
    `دو عامل کلیدی که بیشترین نقش را در پیش‌بینی دارند: «${top1}» و «${top2}».`,
    balanced ? `توازن کلاس‌ها مناسب است (${(s.posRate * 100).toFixed(1)}٪ مثبت) و داده گمشده‌ای نشت‌زا وجود ندارد.` : `هشدار عدم توازن کلاس (${(s.posRate * 100).toFixed(1)}٪ مثبت) — تنظیم اسلایدر آستانه پیشنهاد می‌شود.`,
  ] : [
    `Winner: ${champ.name} achieved ROC-AUC ${auc.toFixed(3)} (${auc >= 0.8 ? 'strong discrimination' : auc >= 0.7 ? 'moderate signal' : 'weak signal — consider adding features'}).`,
    `Top 2 drivers explaining the outcome: "${top1}" and "${top2}".`,
    balanced ? `Class balance is healthy (${(s.posRate * 100).toFixed(1)}% positive) with ${s.missingCells} missing cells.` : `Class imbalance detected (${(s.posRate * 100).toFixed(1)}% positive) — tune the threshold slider below.`,
  ];

  const list = el('insightsList');
  list.replaceChildren();
  bullets.forEach((b) => list.appendChild(node('li', '', b)));
}

function renderPredictor() {
  if (!currentSuite || !fullChampionPredict) return;
  const s = currentSuite;
  el('predictorModelHint').textContent = `${s.results[0].name} • Target: ${s.target}`;
  const form = el('predictForm');
  form.replaceChildren();

  const sampleInput = {};
  const evaluate = () => {
    const prob = fullChampionPredict(sampleInput);
    const pct = (prob * 100).toFixed(1);
    el('predictProb').textContent = `${pct}%`;
    const gauge = el('predictGauge');
    gauge.style.width = `${pct}%`;
    gauge.style.background = prob >= 0.65 ? '#ef4444' : prob >= 0.35 ? '#f59e0b' : '#22c55e';

    const badge = el('predictBadge');
    const isFa = currentLang === 'fa';
    if (prob >= 0.65) {
      badge.className = 'risk-pill risk-high';
      badge.textContent = isFa ? 'ریسک بالا / مثبت (High)' : 'High Probability (Positive)';
    } else if (prob >= 0.35) {
      badge.className = 'risk-pill risk-mid';
      badge.textContent = isFa ? 'ریسک متوسط / مرزی (Borderline)' : 'Moderate / Borderline';
    } else {
      badge.className = 'risk-pill risk-low';
      badge.textContent = isFa ? 'ریسک پایین / منفی (Low)' : 'Low Probability (Negative)';
    }
    el('predictExplain').textContent = isFa
      ? `بر اساس مقادیر واردشده، مدل «${s.results[0].name}» احتمال ${s.target} را ${pct}٪ برآورد کرد.`
      : `Based on these inputs, ${s.results[0].name} estimates ${pct}% probability for "${s.target}".`;
  };

  s.fullEnc.stats.forEach((st) => {
    const box = node('div', 'field-box');
    const lbl = node('label', '', st.col);
    const inp = document.createElement('input');
    inp.type = 'number';
    inp.step = Number.isInteger(st.med) && st.max - st.min > 5 ? '1' : '0.1';
    inp.value = String(Number(st.med.toFixed(2)));
    sampleInput[st.col] = Number(inp.value);
    inp.addEventListener('input', () => {
      sampleInput[st.col] = Number(inp.value || st.med);
      evaluate();
    });
    box.append(lbl, inp);
    form.appendChild(box);
  });

  s.fullEnc.catMaps.forEach((cm) => {
    const box = node('div', 'field-box');
    const lbl = node('label', '', cm.col);
    const sel = document.createElement('select');
    cm.uniq.forEach((u) => {
      const o = node('option', '', u);
      o.value = u;
      sel.appendChild(o);
    });
    sampleInput[cm.col] = cm.uniq[0] || '';
    sel.addEventListener('change', () => {
      sampleInput[cm.col] = sel.value;
      evaluate();
    });
    box.append(lbl, sel);
    form.appendChild(box);
  });

  evaluate();
}

function renderDashboard() {
  if (!currentSuite || !currentDataset) return;
  const s = currentSuite;
  const champ = s.results[0];

  el('kpiChampion').textContent = champ.name;
  el('kpiAuc').textContent = champ.metrics.rocAuc.toFixed(4);
  el('kpiShape').textContent = `${s.nSamples} × ${s.nFeatures}`;
  el('kpiRate').textContent = `${(s.posRate * 100).toFixed(1)}%`;
  el('runStatus').textContent = `${s.datasetName} • ${s.kFolds}-Fold Stratified CV`;

  const tbody = el('leaderboardBody');
  tbody.replaceChildren();
  s.results.forEach((r, idx) => {
    const tr = node('tr', idx === 0 ? 'champion-row' : '');
    const m = r.metrics;
    [r.name, m.rocAuc.toFixed(4), m.prAuc.toFixed(4), m.f1.toFixed(4), m.acc.toFixed(4), m.prec.toFixed(4), m.rec.toFixed(4), m.brier.toFixed(4)].forEach((val, ci) => {
      const td = node('td', '');
      if (ci === 0 || ci === 1) td.appendChild(node('b', '', val));
      else td.textContent = val;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });

  const svg = el('rocSvg');
  const legend = el('rocLegend');
  svg.replaceChildren();
  legend.replaceChildren();
  svg.appendChild(svgNode('rect', { x: 32, y: 16, width: 308, height: 236, fill: '#061021', stroke: '#1e3a8a' }));
  svg.appendChild(svgNode('line', { x1: 32, y1: 252, x2: 340, y2: 16, stroke: '#475569', 'stroke-dasharray': '4 4' }));

  s.results.forEach((r, idx) => {
    const color = MODEL_COLORS[idx % MODEL_COLORS.length];
    const pts = r.metrics.rocPts.map(([fpr, tpr]) => `${(32 + fpr * 308).toFixed(1)},${(252 - tpr * 236).toFixed(1)}`).join(' ');
    svg.appendChild(svgNode('polyline', { points: pts, fill: 'none', stroke: color, 'stroke-width': idx === 0 ? 2.8 : 1.8, opacity: idx === 0 ? 1 : 0.8 }));
    const item = node('span', 'legend-item');
    const dot = node('span', 'legend-dot');
    dot.style.background = color;
    item.append(dot, node('span', '', `${r.name} (${r.metrics.rocAuc.toFixed(3)})`));
    legend.appendChild(item);
  });

  const impWrap = el('importanceBars');
  impWrap.replaceChildren();
  const maxImp = Math.max(...s.importance.map((x) => x.drop), 1e-4);
  s.importance.slice(0, 8).forEach((item) => {
    const row = node('div', 'bar-row');
    const meta = node('div', 'bar-meta');
    meta.append(node('span', '', item.feature), node('b', '', item.drop.toFixed(4)));
    const track = node('div', 'bar-track');
    const fill = node('div', 'bar-fill');
    fill.style.width = `${Math.max(4, (item.drop / maxImp) * 100)}%`;
    track.appendChild(fill);
    row.append(meta, track);
    impWrap.appendChild(row);
  });

  renderInsights();
  renderPredictor();
  renderThresholdMatrix();
  renderPreviewTable();
}

function renderThresholdMatrix() {
  if (!currentSuite) return;
  const thr = Number(el('threshSlider').value || 0.5);
  el('threshVal').textContent = thr.toFixed(2);
  const m = computeMetrics(currentSuite.results[0].yTrue, currentSuite.results[0].yProb, thr);
  const dict = UI_I18N[currentLang];
  const cmGrid = el('cmGrid');
  cmGrid.replaceChildren();
  [[m.tn, dict.tn], [m.fp, dict.fp], [m.fn, dict.fn], [m.tp, dict.tp]].forEach(([val, lbl]) => {
    const cell = node('div', 'cm-cell');
    cell.append(node('strong', '', String(val)), node('span', '', lbl));
    cmGrid.appendChild(cell);
  });
  el('cmMetrics').textContent = `Sensitivity: ${(m.rec * 100).toFixed(1)}% • Specificity: ${(m.spec * 100).toFixed(1)}% • F1: ${m.f1.toFixed(4)}`;
}

function renderPreviewTable() {
  const tbl = el('previewTable');
  tbl.replaceChildren();
  const rows = currentDataset.rows.slice(0, 6);
  if (!rows.length) return;
  const cols = Object.keys(rows[0]);
  const thead = document.createElement('thead');
  const htr = document.createElement('tr');
  cols.forEach((c) => htr.appendChild(node('th', '', c)));
  thead.appendChild(htr);
  const tbody = document.createElement('tbody');
  rows.forEach((r) => {
    const tr = document.createElement('tr');
    cols.forEach((c) => tr.appendChild(node('td', '', String(r[c]))));
    tbody.appendChild(tr);
  });
  tbl.append(thead, tbody);
}

function applyLang() {
  const dir = currentLang === 'fa' ? 'rtl' : 'ltr';
  document.documentElement.lang = currentLang;
  document.documentElement.dir = dir;
  document.body.dir = dir;
  const dict = UI_I18N[currentLang];
  Object.keys(dict).forEach((id) => {
    const target = el(id);
    if (target) target.textContent = dict[id];
  });
  renderInsights();
  renderPredictor();
  renderThresholdMatrix();
}

function downloadFile(name, content, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function executeBenchmark() {
  const folds = Number(el('foldsSelect').value || 5);
  currentSuite = runSuite(currentDataset, folds);
  renderDashboard();
}

el('datasetSelect').addEventListener('change', (e) => {
  el('targetSelect').hidden = true;
  currentDataset = generateClinicalDataset(e.target.value);
  executeBenchmark();
});

el('foldsSelect').addEventListener('change', executeBenchmark);
el('btnRunBench').addEventListener('click', executeBenchmark);
el('threshSlider').addEventListener('input', renderThresholdMatrix);
el('langSelect').addEventListener('change', (e) => { currentLang = e.target.value; applyLang(); });

el('btnDownloadCsv').addEventListener('click', () => {
  if (!currentDataset || !currentDataset.rows.length) return;
  const cols = Object.keys(currentDataset.rows[0]);
  const csv = [cols.join(','), ...currentDataset.rows.map((r) => cols.map((c) => r[c]).join(','))].join('\n');
  downloadFile(`${currentDataset.name}.csv`, csv, 'text/csv;charset=utf-8');
});

el('btnExportScoredCsv').addEventListener('click', () => {
  if (!currentDataset || !fullChampionPredict) return;
  const thr = Number(el('threshSlider').value || 0.5);
  const cols = Object.keys(currentDataset.rows[0]);
  const lines = [
    [...cols, 'predicted_prob', 'predicted_label'].join(','),
    ...currentDataset.rows.map((r) => {
      const p = fullChampionPredict(r);
      return [...cols.map((c) => r[c]), p.toFixed(4), p >= thr ? 1 : 0].join(',');
    }),
  ];
  downloadFile(`${currentDataset.name}-scored.csv`, lines.join('\n'), 'text/csv;charset=utf-8');
});

el('csvInput').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    const { headers, rows } = parseCsvText(await file.text());
    const sel = el('targetSelect');
    sel.replaceChildren();
    headers.forEach((h) => {
      const opt = node('option', '', `Target: ${h}`);
      opt.value = h;
      sel.appendChild(opt);
    });
    sel.value = headers[headers.length - 1];
    sel.hidden = false;
    currentDataset = { name: file.name, target: sel.value, rows };
    executeBenchmark();
  } catch (err) {
    el('runStatus').textContent = err.message;
  }
});

el('targetSelect').addEventListener('change', (e) => {
  if (!currentDataset) return;
  currentDataset.target = e.target.value;
  executeBenchmark();
});

el('btnExportJson').addEventListener('click', () => {
  if (!currentSuite) return;
  downloadFile(`${currentSuite.datasetName}-clinml.json`, JSON.stringify(currentSuite, null, 2), 'application/json');
});

el('btnExportMd').addEventListener('click', () => {
  if (!currentSuite) return;
  const lines = [
    `# ClinML Studio Report — ${currentSuite.datasetName}`,
    `- Samples: ${currentSuite.nSamples} | Features: ${currentSuite.nFeatures} | Folds: ${currentSuite.kFolds}`,
    '',
    '| Model | ROC-AUC | PR-AUC | F1 | Accuracy | Precision | Recall | Brier |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...currentSuite.results.map((r) => `| ${r.name} | ${r.metrics.rocAuc.toFixed(4)} | ${r.metrics.prAuc.toFixed(4)} | ${r.metrics.f1.toFixed(4)} | ${r.metrics.acc.toFixed(4)} | ${r.metrics.prec.toFixed(4)} | ${r.metrics.rec.toFixed(4)} | ${r.metrics.brier.toFixed(4)} |`),
  ];
  downloadFile(`${currentSuite.datasetName}-clinml.md`, lines.join('\n'), 'text/markdown;charset=utf-8');
});

currentDataset = generateClinicalDataset('heart_failure');
applyLang();
executeBenchmark();
