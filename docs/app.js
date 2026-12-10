const UI_I18N = {
  en: {
    uiSubtitle: 'Stratified K-Fold CV • Multi-Model Benchmark • Permutation Explainability',
    uiUploadCsv: '📂 Upload CSV',
    btnRunBench: '▶ Run Benchmark',
    btnExportJson: 'JSON',
    btnExportMd: 'Markdown',
    lblChampion: 'Champion Model',
    lblAuc: 'Best ROC-AUC',
    lblSamples: 'Samples & Features',
    lblPrevalence: 'Positive Class Rate',
    hLeaderboard: '🏆 Model Leaderboard (Leakage-Free Stratified CV)',
    thModel: 'Model',
    thAcc: 'Accuracy',
    thPrec: 'Precision',
    thRec: 'Recall',
    thBrier: 'Brier ↓',
    hRoc: '📈 ROC Curves (Multi-Model Overlay)',
    hImportance: '🧬 Permutation Feature Importance',
    hThreshold: '🎚️ Clinical Decision Threshold & Confusion Matrix',
    hPreview: '🔬 Dataset Preview (First 6 Rows)',
    tp: 'True Pos', fp: 'False Pos', fn: 'False Neg', tn: 'True Neg',
  },
  fa: {
    uiSubtitle: 'اعتبارسنجی متقاطع طبقه‌بندی‌شده • بنچمارک چندمدلی • تفسیرپذیری جایگشتی',
    uiUploadCsv: '📂 آپلود CSV',
    btnRunBench: '▶ اجرای بنچمارک',
    btnExportJson: 'خروجی JSON',
    btnExportMd: 'گزارش Markdown',
    lblChampion: 'مدل برتر',
    lblAuc: 'بهترین ROC-AUC',
    lblSamples: 'تعداد نمونه و ویژگی',
    lblPrevalence: 'نرخ کلاس مثبت',
    hLeaderboard: '🏆 جدول رتبه‌بندی مدل‌ها (بدون نشت داده)',
    thModel: 'مدل',
    thAcc: 'دقت (Accuracy)',
    thPrec: 'Precision',
    thRec: 'حساسیت (Recall)',
    thBrier: 'امتیاز Brier ↓',
    hRoc: '📈 نمودار ROC (مقایسه مدل‌ها)',
    hImportance: '🧬 اهمیت ویژگی‌ها (Permutation Importance)',
    hThreshold: '🎚️ آستانه تصمیم‌گیری بالینی و ماتریس درهم‌ریختگی',
    hPreview: '🔬 پیش‌نمایش دیتاست (۶ ردیف اول)',
    tp: 'مثبت درست (TP)', fp: 'مثبت کاذب (FP)', fn: 'منفی کاذب (FN)', tn: 'منفی درست (TN)',
  },
};

const MODEL_COLORS = ['#38bdf8', '#34d399', '#fbbf24', '#f472b6'];
const el = (id) => document.getElementById(id);

let currentDataset = null;
let currentSuite = null;
let currentLang = 'en';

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
  const u1 = Math.max(rng(), 1e-9);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateClinicalDataset(name) {
  const rng = mulberry32(name === 'heart_failure' ? 42 : name === 'stroke_risk' ? 108 : 256);
  const rows = [];
  if (name === 'heart_failure') {
    for (let i = 0; i < 360; i++) {
      const age = Math.round(45 + rng() * 42);
      const ef = Math.round(20 + rng() * 45);
      const creat = Number((0.6 + rng() * 2.4).toFixed(2));
      const sodium = Math.round(126 + rng() * 18);
      const anaemia = rng() < 0.42 ? 1 : 0;
      const logit = 0.045 * (age - 62) - 0.09 * (ef - 38) + 0.75 * (creat - 1.3) - 0.07 * (sodium - 136) + 0.35 * anaemia + randn(rng) * 0.7;
      const death = 1 / (1 + Math.exp(-logit)) > 0.5 ? 1 : 0;
      rows.push({ age, ejection_fraction: ef, serum_creatinine: creat, serum_sodium: sodium, anaemia, DEATH_EVENT: death });
    }
    return { name: 'heart_failure', target: 'DEATH_EVENT', rows };
  }
  if (name === 'stroke_risk') {
    const workTypes = ['Private', 'Self-employed', 'Govt_job'];
    for (let i = 0; i < 320; i++) {
      const age = Math.round(28 + rng() * 54);
      const glucose = Number((72 + rng() * 155).toFixed(1));
      const bmi = Number((19 + rng() * 19).toFixed(1));
      const hypertension = rng() < 0.28 ? 1 : 0;
      const work_type = workTypes[Math.floor(rng() * workTypes.length)];
      const logit = 0.06 * (age - 56) + 0.012 * (glucose - 115) + 0.85 * hypertension + 0.03 * (bmi - 28) + (work_type === 'Self-employed' ? 0.25 : 0) + randn(rng) * 0.75;
      const stroke = 1 / (1 + Math.exp(-logit)) > 0.52 ? 1 : 0;
      rows.push({ age, avg_glucose_level: glucose, bmi, hypertension, work_type, stroke });
    }
    return { name: 'stroke_risk', target: 'stroke', rows };
  }
  for (let i = 0; i < 300; i++) {
    const a1c = Number((5.2 + rng() * 5.8).toFixed(1));
    const los = Math.round(1 + rng() * 11);
    const visits = Math.round(rng() * 5);
    const meds = Math.round(4 + rng() * 22);
    const insulin = rng() < 0.45 ? 'Up' : 'Steady';
    const logit = 0.45 * (a1c - 7.5) + 0.14 * (los - 5) + 0.35 * (visits - 1.5) + 0.04 * (meds - 12) + (insulin === 'Up' ? 0.4 : 0) + randn(rng) * 0.7;
    const readmitted = 1 / (1 + Math.exp(-logit)) > 0.5 ? 1 : 0;
    rows.push({ hba1c: a1c, time_in_hospital: los, prior_visits: visits, num_medications: meds, insulin, readmitted });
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

function encodeSplit(trainRows, testRows, featureCols) {
  const numCols = [];
  const catCols = [];
  featureCols.forEach((col) => {
    const isNum = trainRows.every((r) => typeof r[col] === 'number' && !Number.isNaN(r[col]));
    if (isNum) numCols.push(col);
    else catCols.push(col);
  });

  const stats = numCols.map((col) => {
    const vals = trainRows.map((r) => Number(r[col])).filter((v) => !Number.isNaN(v)).sort((a, b) => a - b);
    const med = vals.length ? vals[Math.floor(vals.length / 2)] : 0;
    const mean = vals.reduce((s, v) => s + v, 0) / Math.max(vals.length, 1);
    const std = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(vals.length, 1)) || 1;
    return { col, med, mean, std };
  });

  const catMaps = catCols.map((col) => {
    const uniq = Array.from(new Set(trainRows.map((r) => String(r[col] ?? '')))).slice(0, 8);
    return { col, uniq };
  });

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

  return { Xtr: transform(trainRows), Xte: transform(testRows) };
}

function trainLogistic(X, y) {
  const d = X[0].length;
  const w = new Array(d).fill(0);
  let b = 0;
  const lr = 0.12;
  const l2 = 0.02;
  for (let epoch = 0; epoch < 120; epoch++) {
    const gw = new Array(d).fill(0);
    let gb = 0;
    for (let i = 0; i < X.length; i++) {
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * X[i][j];
      const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const err = p - y[i];
      gb += err;
      for (let j = 0; j < d; j++) gw[j] += err * X[i][j];
    }
    b -= (lr * gb) / X.length;
    for (let j = 0; j < d; j++) w[j] -= lr * (gw[j] / X.length + l2 * w[j]);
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
      for (let j = 0; j < d; j++) {
        s -= 0.5 * (Math.log(2 * Math.PI * st.varr[j]) + ((row[j] - st.mean[j]) ** 2) / st.varr[j]);
      }
      return s;
    });
    const m = Math.max(lp[0], lp[1]);
    const p1 = Math.exp(lp[1] - m) / (Math.exp(lp[0] - m) + Math.exp(lp[1] - m));
    return p1;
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
  return (Xtest) => Xtest.map((row) => {
    const sum = stumps.reduce((s, st) => s + (row[st.feat] <= st.thr ? st.pLeft : st.pRight), 0);
    return sum / stumps.length;
  });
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
    const oofTrue = [];
    const oofProb = [];
    for (let f = 0; f < kFolds; f++) {
      const testSet = new Set(folds[f]);
      const trRows = rows.filter((_, i) => !testSet.has(i));
      const teRows = rows.filter((_, i) => testSet.has(i));
      const yTr = trRows.map((r) => (Number(r[target]) === 1 ? 1 : 0));
      const yTe = teRows.map((r) => (Number(r[target]) === 1 ? 1 : 0));
      const { Xtr, Xte } = encodeSplit(trRows, teRows, featureCols);
      const predict = spec.fn(Xtr, yTr);
      const probs = predict(Xte);
      oofTrue.push(...yTe);
      oofProb.push(...probs);
    }
    return { name: spec.name, yTrue: oofTrue, yProb: oofProb, metrics: computeMetrics(oofTrue, oofProb, 0.5) };
  }).sort((a, b) => b.metrics.rocAuc - a.metrics.rocAuc);

  // Permutation Importance on Champion (using last fold split)
  const testSet = new Set(folds[0]);
  const trRows = rows.filter((_, i) => !testSet.has(i));
  const teRows = rows.filter((_, i) => testSet.has(i));
  const yTr = trRows.map((r) => (Number(r[target]) === 1 ? 1 : 0));
  const yTe = teRows.map((r) => (Number(r[target]) === 1 ? 1 : 0));
  const champSpec = specs.find((s) => s.name === results[0].name) || specs[0];
  const { Xtr, Xte } = encodeSplit(trRows, teRows, featureCols);
  const champModel = champSpec.fn(Xtr, yTr);
  const baseAuc = computeMetrics(yTe, champModel(Xte)).rocAuc;

  const rng = mulberry32(99);
  const importance = featureCols.map((col) => {
    const permTe = teRows.map((r) => ({ ...r }));
    const colVals = permTe.map((r) => r[col]);
    for (let i = colVals.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [colVals[i], colVals[j]] = [colVals[j], colVals[i]];
    }
    permTe.forEach((r, i) => { r[col] = colVals[i]; });
    const { Xte: Xperm } = encodeSplit(trRows, permTe, featureCols);
    const permAuc = computeMetrics(yTe, champModel(Xperm)).rocAuc;
    return { feature: col, drop: Math.max(0, baseAuc - permAuc) };
  }).sort((a, b) => b.drop - a.drop);

  return { datasetName: dataset.name, target, nSamples: rows.length, nFeatures: featureCols.length, posRate: posIdx.length / rows.length, kFolds, results, importance };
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
    [
      r.name,
      m.rocAuc.toFixed(4),
      m.prAuc.toFixed(4),
      m.f1.toFixed(4),
      m.acc.toFixed(4),
      m.prec.toFixed(4),
      m.rec.toFixed(4),
      m.brier.toFixed(4),
    ].forEach((val, ci) => {
      const td = node('td', '');
      if (ci === 0 || ci === 1) td.appendChild(node('b', '', val));
      else td.textContent = val;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });

  // ROC SVG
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

  // Importance Bars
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

  renderThresholdMatrix();
  renderPreviewTable();
}

function renderThresholdMatrix() {
  if (!currentSuite) return;
  const thr = Number(el('threshSlider').value || 0.5);
  el('threshVal').textContent = thr.toFixed(2);
  const champ = currentSuite.results[0];
  const m = computeMetrics(champ.yTrue, champ.yProb, thr);
  const dict = UI_I18N[currentLang];

  const cmGrid = el('cmGrid');
  cmGrid.replaceChildren();
  [
    [m.tn, dict.tn],
    [m.fp, dict.fp],
    [m.fn, dict.fn],
    [m.tp, dict.tp],
  ].forEach(([val, lbl]) => {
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
