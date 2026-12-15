// One entry per process: its controls, how to simulate it, how to draw it,
// and the theory shown under the plots.

import {
  simulateRandomWalk,
  randomWalkMoments,
  simulateAR1,
  ar1Variance,
  ar1Autocorrelation,
  ar1Psd,
  ringMarkovMatrix,
  simulateMarkov,
  stationaryDistribution,
  poissonArrivals,
} from './processes.js';
import {
  mean,
  variance,
  autocorrelation,
  periodogram,
  histogram,
  integerFrequencies,
  normalPdf,
  poissonPmf,
} from './stats.js';

// ---- helpers ---------------------------------------------------------------

const fixed = (d) => (v) => Number(v).toFixed(d).replace('-', '−');
const num = (v, d = 3) => fixed(d)(v);
const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));

function extent(...arrays) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const a of arrays) {
    for (const v of a) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  return [lo, hi];
}

function pad([lo, hi], f = 0.06) {
  const d = hi - lo || 1;
  return [lo - d * f, hi + d * f];
}

function maxOf(...arrays) {
  return extent(...arrays)[1];
}

const ensembleAlpha = (count) => (count <= 1 ? 1 : Math.min(0.55, Math.max(0.12, 4 / count)));

function compareTable(caption, rows) {
  const body = rows
    .map(([label, theory, observed]) => `<tr><th scope="row">${label}</th><td>${theory}</td><td>${observed}</td></tr>`)
    .join('');
  return `<table class="compare"><caption>${caption}</caption>
    <thead><tr><th scope="col">Quantity</th><th scope="col">Theory</th><th scope="col">Simulated</th></tr></thead>
    <tbody>${body}</tbody></table>`;
}

// ---- Random walk -----------------------------------------------------------

const randomWalk = {
  id: 'random-walk',
  name: 'Random walk',
  summary: 'Coin flips that add up to diffusion',
  blurb:
    'Each step goes up by one with probability p and down by one otherwise. The cloud of paths spreads like √n, so the walk never settles down.',
  controls: [
    { key: 'p', label: 'Chance of an up-step, <span class="math">p</span>', min: 0.05, max: 0.95, step: 0.01, value: 0.5, format: fixed(2) },
    { key: 'steps', label: 'Number of steps, <span class="math">n</span>', min: 50, max: 2000, step: 50, value: 500, format: fixed(0) },
    { key: 'paths', label: 'Paths drawn', min: 1, max: 100, step: 1, value: 30, format: fixed(0) },
  ],
  legend: [
    { label: 'Sample paths', color: 'ink', kind: 'line' },
    { label: 'One path picked out', color: 'cobalt', kind: 'line' },
    { label: 'Theoretical mean', color: 'signal', kind: 'line' },
    { label: 'Mean ± 2 standard deviations', color: 'signal', kind: 'dash' },
  ],
  captions: {
    a: '<strong>Where 1,000 walks end up</strong>Bars are the simulated final positions; the curve is the Gaussian the central limit theorem predicts.',
    b: '<strong>Spread over time</strong>Variance across 1,000 walks at each step, against the straight line 4p(1−p)n.',
  },
  compute(p, rng) {
    return simulateRandomWalk(rng, { steps: p.steps, paths: p.paths, p: p.p, ensemble: 1000 });
  },
  draw(d, p, plots, opts) {
    const n = p.steps;
    const q = 4 * p.p * (1 - p.p);
    const ts = linspace(0, n, 200);
    const mu = ts.map((t) => t * (2 * p.p - 1));
    const upper = ts.map((t, i) => mu[i] + 2 * Math.sqrt(q * t));
    const lower = ts.map((t, i) => mu[i] - 2 * Math.sqrt(q * t));
    const alpha = ensembleAlpha(d.paths.length);
    plots.main.render(
      {
        x: [0, n],
        y: pad(extent(...d.paths, upper, lower)),
        xLabel: 'Step n',
        yLabel: 'Position Sₙ',
        layers: [
          ...d.paths.slice(1).map((y) => ({ type: 'line', y, color: 'ink', alpha, width: 1 })),
          { type: 'line', y: d.paths[0], color: 'cobalt', width: 1.8 },
          { type: 'line', x: ts, y: mu, color: 'signal', width: 1.6 },
          { type: 'line', x: ts, y: upper, color: 'signal', width: 1.6, dash: [6, 4] },
          { type: 'line', x: ts, y: lower, color: 'signal', width: 1.6, dash: [6, 4] },
        ],
      },
      opts,
    );

    const { mean: m, variance: v } = randomWalkMoments(n, p.p);
    const s = Math.sqrt(v);
    const freq = integerFrequencies(d.finals);
    // Final positions share the parity of n, so neighbours are 2 apart.
    const density = freq.shares.map((share) => share / 2);
    const gx = linspace(m - 4 * s, m + 4 * s, 240);
    const gy = gx.map((x) => normalPdf(x, m, s));
    plots.a.render(
      {
        x: pad(extent(freq.values, [m - 4 * s, m + 4 * s]), 0.02),
        y: [0, maxOf(density, gy) * 1.12],
        xLabel: 'Final position Sₙ',
        yLabel: 'Density',
        layers: [
          { type: 'bars', x: freq.values, y: density, width: 1.5, color: 'ink', alpha: 0.8 },
          { type: 'line', x: gx, y: gy, color: 'signal', width: 2 },
        ],
      },
      opts,
    );

    plots.b.render(
      {
        x: [0, n],
        y: [0, maxOf(d.ensembleVariance, [q * n]) * 1.08],
        xLabel: 'Step n',
        yLabel: 'Variance',
        layers: [
          { type: 'line', y: d.ensembleVariance, color: 'ink', width: 1.6 },
          { type: 'line', x: [0, n], y: [0, q * n], color: 'signal', width: 1.6, dash: [6, 4] },
        ],
      },
      opts,
    );
  },
  notes(p, d) {
    const { mean: m, variance: v } = randomWalkMoments(p.steps, p.p);
    return `
      <p>Write the position after <span class="math">n</span> steps as
      <span class="math">S<sub>n</sub> = X<sub>1</sub> + … + X<sub>n</sub></span>, where each
      <span class="math">X<sub>i</sub></span> is +1 with probability <span class="math">p</span> and −1 otherwise,
      independently of the others. Adding up independent steps gives
      <span class="math">E[S<sub>n</sub>] = n(2p − 1)</span> and
      <span class="math">Var[S<sub>n</sub>] = 4p(1 − p)n</span>.</p>
      ${compareTable(`After n = ${p.steps} steps, across 1,000 walks`, [
        ['Mean', num(m, 2), num(mean(d.finals), 2)],
        ['Variance', num(v, 1), num(variance(d.finals), 1)],
      ])}
      <p>The variance grows without limit, so the walk is not stationary: there is no single distribution it
      settles into. Squeeze time and space together in the right ratio and the walk becomes Brownian motion.
      The bell shape in the histogram is the central limit theorem at work, even though every step is just a coin flip.</p>
      <p>Set <span class="math">p</span> away from 0.5 to add drift. The paths then lean in one direction, and the
      spread is narrower because each step is more predictable.</p>`;
  },
};

// ---- AR(1) -----------------------------------------------------------------

const ar1 = {
  id: 'ar1',
  name: 'AR(1) process',
  summary: 'Filtered noise with memory',
  blurb:
    'Each sample keeps a fraction φ of the previous one and adds fresh Gaussian noise. φ sets how long the process remembers, and that memory shapes its spectrum.',
  controls: [
    { key: 'phi', label: 'Memory, <span class="math">φ</span>', min: -0.95, max: 0.98, step: 0.01, value: 0.8, format: fixed(2) },
    { key: 'sigma', label: 'Noise level, <span class="math">σ</span>', min: 0.1, max: 2, step: 0.1, value: 1, format: fixed(1) },
    { key: 'n', label: 'Samples per realization', min: 256, max: 4096, step: 256, value: 1024, format: fixed(0) },
    { key: 'K', label: 'Realizations averaged for the spectrum', min: 1, max: 64, step: 1, value: 16, format: fixed(0) },
  ],
  legend: [
    { label: 'One realization X[n]', color: 'ink', kind: 'line' },
    { label: '±2 stationary standard deviations', color: 'signal', kind: 'dash' },
  ],
  captions: {
    a: '<strong>Autocorrelation from one realization</strong>Bars are a time average over a single path; red dots are φ<sup>k</sup>.',
    b: '<strong>Power spectral density</strong>Averaged periodogram in dB against the exact spectrum. Set realizations to 1 to see how noisy a single periodogram is.',
  },
  compute(p, rng) {
    const paths = [];
    for (let k = 0; k < p.K; k++) paths.push(simulateAR1(rng, { n: p.n, phi: p.phi, sigma: p.sigma }));
    const maxLag = Math.min(40, p.n - 1);
    const acf = autocorrelation(paths[0], maxLag);
    let psd = null;
    let freq = null;
    for (const x of paths) {
      const pg = periodogram(x);
      if (!psd) {
        psd = new Float64Array(pg.power.length);
        freq = pg.freq;
      }
      for (let i = 0; i < psd.length; i++) psd[i] += pg.power[i] / p.K;
    }
    return { paths, acf, freq, psd };
  },
  draw(d, p, plots, opts) {
    const x = d.paths[0];
    const sd = Math.sqrt(ar1Variance(p.phi, p.sigma));
    const [lo, hi] = extent(x);
    const reach = Math.max(Math.abs(lo), Math.abs(hi), 2.5 * sd) * 1.08;
    plots.main.render(
      {
        x: [0, p.n - 1],
        y: [-reach, reach],
        xLabel: 'Sample n',
        yLabel: 'X[n]',
        layers: [
          { type: 'hline', y: 0, color: 'graphite', alpha: 0.6 },
          { type: 'line', y: x, color: 'ink', width: 1.1 },
          { type: 'hline', y: 2 * sd, color: 'signal', width: 1.6, dash: [6, 4] },
          { type: 'hline', y: -2 * sd, color: 'signal', width: 1.6, dash: [6, 4] },
        ],
      },
      opts,
    );

    const lags = Array.from(d.acf, (_, k) => k);
    const theory = lags.map((k) => ar1Autocorrelation(p.phi, k));
    const L = lags.length - 1;
    plots.a.render(
      {
        x: [-0.8, L + 0.8],
        y: [Math.min(0, ...d.acf, ...theory) - 0.08, 1.08],
        xLabel: 'Lag k',
        yLabel: 'Autocorrelation',
        layers: [
          { type: 'hline', y: 0, color: 'graphite', alpha: 0.6 },
          { type: 'bars', x: lags, y: d.acf, width: 0.55, color: 'ink', alpha: 0.8 },
          { type: 'points', x: lags, y: theory, color: 'signal', r: 3 },
        ],
      },
      opts,
    );

    const f = d.freq.slice(1);
    const empirical = Array.from(d.psd.slice(1), (v) => 10 * Math.log10(v));
    const exact = Array.from(f, (fr) => 10 * Math.log10(ar1Psd(p.phi, p.sigma, fr)));
    plots.b.render(
      {
        x: [0, 0.5],
        y: pad(extent(empirical, exact), 0.05),
        xLabel: 'Frequency f (cycles per sample)',
        yLabel: 'Power (dB)',
        layers: [
          { type: 'line', x: f, y: empirical, color: 'ink', width: 1, alpha: 0.85 },
          { type: 'line', x: f, y: exact, color: 'signal', width: 2 },
        ],
      },
      opts,
    );
  },
  notes(p, d) {
    const x = d.paths[0];
    const character =
      p.phi > 0.05
        ? 'With φ above zero, neighbouring samples agree, the path wanders slowly, and power piles up at low frequencies: a low-pass filter applied to white noise.'
        : p.phi < -0.05
          ? 'With φ below zero, neighbouring samples tend to flip sign, the path zig-zags, and power moves to high frequencies: a high-pass filter applied to white noise.'
          : 'With φ near zero the process forgets immediately. It is close to white noise, and its spectrum is close to flat.';
    return `
      <p>The process is <span class="math">X[n] = φ X[n−1] + W[n]</span>, where
      <span class="math">W[n]</span> is white Gaussian noise with variance <span class="math">σ²</span>.
      For <span class="math">|φ| &lt; 1</span> it is wide-sense stationary with
      <span class="math">R(k) = σ² φ<sup>|k|</sup> / (1 − φ²)</span> and
      <span class="math">S(f) = σ² / (1 − 2φ cos 2πf + φ²)</span>.</p>
      ${compareTable(`Time averages over one realization of ${p.n} samples`, [
        ['Variance', num(ar1Variance(p.phi, p.sigma), 3), num(variance(x), 3)],
        ['Correlation at lag 1', num(p.phi, 3), num(d.acf[1] ?? 0, 3)],
      ])}
      <p>${character}</p>
      <p>The bars in the autocorrelation plot come from a single path, yet they match the ensemble formula.
      That is ergodicity: for this process, averaging over time gives the same answer as averaging over many
      realizations. Push φ close to 1 and the match gets worse, because the path needs far longer to forget
      where it started.</p>
      <p>A single periodogram does not get smoother as you add samples; its variance stays the size of the
      spectrum itself. Averaging the periodograms of independent realizations (Bartlett's method) is what
      brings it down onto the red curve.</p>`;
  },
};

// ---- Markov chain ----------------------------------------------------------

const STATES = ['A', 'B', 'C'];
const STATE_COLORS = ['cobalt', 'ink', 'ochre'];

const markov = {
  id: 'markov',
  name: 'Markov chain',
  summary: 'Three states, and where the chain spends its time',
  blurb:
    'The chain hops between states A, B and C, looking only at where it is now. However it starts, the share of time it spends in each state settles to the stationary distribution π.',
  controls: [
    { key: 'stayA', label: 'Chance of staying in A', min: 0, max: 0.98, step: 0.01, value: 0.7, format: fixed(2) },
    { key: 'stayB', label: 'Chance of staying in B', min: 0, max: 0.98, step: 0.01, value: 0.5, format: fixed(2) },
    { key: 'stayC', label: 'Chance of staying in C', min: 0, max: 0.98, step: 0.01, value: 0.3, format: fixed(2) },
    { key: 'drift', label: 'On leaving, chance of moving forward (A→B→C→A)', min: 0, max: 1, step: 0.01, value: 0.5, format: fixed(2) },
    { key: 'steps', label: 'Number of steps', min: 50, max: 5000, step: 50, value: 500, format: fixed(0) },
  ],
  legend: [{ label: 'State at each step, starting in A', color: 'ink', kind: 'line' }],
  captions: {
    a: '<strong>Share of time in each state</strong>Dark bars are what the simulation observed; red bars are the stationary distribution π.',
    b: '<strong>Running share of time</strong>A in blue, B in dark ink, C in ochre. Dashed lines mark π for each state.',
  },
  compute(p, rng) {
    const P = ringMarkovMatrix([p.stayA, p.stayB, p.stayC], p.drift);
    const pi = stationaryDistribution(P);
    const path = simulateMarkov(rng, P, p.steps, 0);
    const counts = [0, 0, 0];
    const running = STATES.map(() => new Float64Array(p.steps + 1));
    for (let t = 0; t <= p.steps; t++) {
      counts[path[t]]++;
      for (let s = 0; s < 3; s++) running[s][t] = counts[s] / (t + 1);
    }
    return { P, pi, path, running, occupancy: counts.map((c) => c / (p.steps + 1)) };
  },
  draw(d, p, plots, opts) {
    const stateTicks = STATES.map((label, v) => ({ v, label }));
    plots.main.render(
      {
        x: [0, p.steps],
        y: [-0.35, 2.35],
        yTicks: stateTicks,
        xLabel: 'Step n',
        yLabel: 'State',
        layers: [{ type: 'line', y: Array.from(d.path), step: true, color: 'ink', width: 1.3 }],
      },
      opts,
    );

    plots.a.render(
      {
        x: [-0.6, 2.6],
        y: [0, Math.max(...d.occupancy, ...d.pi) * 1.18],
        xTicks: stateTicks,
        xLabel: 'State',
        yLabel: 'Share of time',
        layers: [
          { type: 'bars', x: [-0.17, 0.83, 1.83], y: d.occupancy, width: 0.32, color: 'ink', alpha: 0.85 },
          { type: 'bars', x: [0.17, 1.17, 2.17], y: d.pi, width: 0.32, color: 'signal', alpha: 0.85 },
        ],
      },
      opts,
    );

    plots.b.render(
      {
        x: [0, p.steps],
        y: [0, 1],
        xLabel: 'Step n',
        yLabel: 'Share of time so far',
        layers: [
          ...d.pi.map((v, s) => ({ type: 'hline', y: v, color: STATE_COLORS[s], width: 1.2, dash: [5, 4], alpha: 0.9 })),
          ...d.running.map((y, s) => ({ type: 'line', y, color: STATE_COLORS[s], width: 1.6 })),
        ],
      },
      opts,
    );
  },
  notes(p, d) {
    const header = STATES.map((s) => `<th scope="col">to ${s}</th>`).join('');
    const rows = d.P.map(
      (row, i) => `<tr><th scope="row">from ${STATES[i]}</th>${row.map((v) => `<td>${num(v, 2)}</td>`).join('')}</tr>`,
    ).join('');
    const periodic = p.stayA === 0 && p.stayB === 0 && p.stayC === 0 && (p.drift === 1 || p.drift === 0);
    return `
      <p>Row <span class="math">i</span> of the transition matrix <span class="math">P</span> holds the
      probabilities of moving from state <span class="math">i</span> to each state on the next step. The sliders
      set the diagonal and how the rest of each row is split between the two neighbours on the ring.</p>
      <table class="compare"><caption>Transition matrix P</caption>
        <thead><tr><th scope="col"></th>${header}</tr></thead><tbody>${rows}</tbody></table>
      <p>The stationary distribution solves <span class="math">π = πP</span>. Here it is</p>
      ${compareTable(`Long-run share of time over ${p.steps} steps`, STATES.map((s, i) => [s, num(d.pi[i], 3), num(d.occupancy[i], 3)]))}
      <p>${
        periodic
          ? 'This chain is periodic: it marches around the ring and is in a fixed state at every step, so the distribution at time n never converges. The share of time still settles to one third each, which is why the running averages flatten out.'
          : 'Because every state can reach every other, the chain is irreducible and π is unique. States with a high chance of staying get more of the time. To see a periodic chain, set all three stay sliders to 0 and the forward slider to 1.'
      }</p>`;
  },
};

// ---- Poisson process -------------------------------------------------------

const POISSON_ENSEMBLE = 3000;

const poisson = {
  id: 'poisson',
  name: 'Poisson process',
  summary: 'Random arrivals at a steady rate',
  blurb:
    'Events arrive one at a time, at rate λ, with no memory of when the last one came. N(t) counts the arrivals so far.',
  controls: [
    { key: 'rate', label: 'Arrival rate, <span class="math">λ</span> per unit time', min: 0.2, max: 10, step: 0.1, value: 2, format: fixed(1) },
    { key: 'T', label: 'Time horizon, <span class="math">T</span>', min: 1, max: 50, step: 1, value: 10, format: fixed(0) },
    { key: 'paths', label: 'Paths drawn', min: 1, max: 50, step: 1, value: 12, format: fixed(0) },
  ],
  legend: [
    { label: 'Counting paths N(t)', color: 'ink', kind: 'line' },
    { label: 'One path picked out', color: 'cobalt', kind: 'line' },
    { label: 'Mean λt', color: 'signal', kind: 'line' },
    { label: 'λt ± 2√(λt)', color: 'signal', kind: 'dash' },
  ],
  captions: {
    a: '<strong>Arrivals by time T, across 3,000 runs</strong>Bars are simulated counts; red dots are the Poisson(λT) probabilities.',
    b: '<strong>Time between arrivals</strong>Histogram of the gaps against the exponential density λe<sup>−λx</sup>.',
  },
  compute(p, rng) {
    const shown = [];
    for (let k = 0; k < p.paths; k++) shown.push(poissonArrivals(rng, p.rate, p.T));
    const counts = new Int32Array(POISSON_ENSEMBLE);
    const gaps = [];
    for (let e = 0; e < POISSON_ENSEMBLE; e++) {
      const arrivals = poissonArrivals(rng, p.rate, p.T);
      counts[e] = arrivals.length;
      if (gaps.length < 20000) {
        let prev = 0;
        for (const t of arrivals) {
          gaps.push(t - prev);
          prev = t;
        }
      }
    }
    return { shown, counts, gaps };
  },
  draw(d, p, plots, opts) {
    const { rate, T } = p;
    const ts = linspace(0, T, 200);
    const mu = ts.map((t) => rate * t);
    const upper = ts.map((t) => rate * t + 2 * Math.sqrt(rate * t));
    const lower = ts.map((t) => Math.max(0, rate * t - 2 * Math.sqrt(rate * t)));
    const steps = d.shown.map((a) => ({
      x: [0, ...a, T],
      y: [0, ...a.map((_, i) => i + 1), a.length],
    }));
    const alpha = ensembleAlpha(steps.length);
    const top = Math.max(...d.shown.map((a) => a.length), upper[upper.length - 1]);
    plots.main.render(
      {
        x: [0, T],
        y: [0, top * 1.06],
        xLabel: 'Time t',
        yLabel: 'Arrivals N(t)',
        layers: [
          ...steps.slice(1).map((s) => ({ type: 'line', ...s, step: true, color: 'ink', alpha, width: 1 })),
          { type: 'line', ...steps[0], step: true, color: 'cobalt', width: 1.8 },
          { type: 'line', x: ts, y: mu, color: 'signal', width: 1.6 },
          { type: 'line', x: ts, y: upper, color: 'signal', width: 1.6, dash: [6, 4] },
          { type: 'line', x: ts, y: lower, color: 'signal', width: 1.6, dash: [6, 4] },
        ],
      },
      opts,
    );

    const lam = rate * T;
    const freq = integerFrequencies(d.counts);
    const kLo = Math.max(0, Math.min(freq.values[0], Math.floor(lam - 4.5 * Math.sqrt(lam))));
    const kHi = Math.max(freq.values[freq.values.length - 1], Math.ceil(lam + 4.5 * Math.sqrt(lam)));
    const ks = Array.from({ length: kHi - kLo + 1 }, (_, i) => kLo + i);
    const pmf = ks.map((k) => poissonPmf(k, lam));
    plots.a.render(
      {
        x: [kLo - 1, kHi + 1],
        y: [0, maxOf(freq.shares, pmf) * 1.15],
        xLabel: 'Arrivals by time T',
        yLabel: 'Probability',
        layers: [
          { type: 'bars', x: freq.values, y: freq.shares, width: 0.7, color: 'ink', alpha: 0.8 },
          { type: 'points', x: ks, y: pmf, color: 'signal', r: ks.length > 60 ? 2 : 3 },
        ],
      },
      opts,
    );

    const xmax = 6 / rate;
    const h = histogram(d.gaps, { bins: 40, min: 0, max: xmax });
    const gx = linspace(0, xmax, 200);
    const gy = gx.map((x) => rate * Math.exp(-rate * x));
    plots.b.render(
      {
        x: [0, xmax],
        y: [0, maxOf(h.density, gy) * 1.08],
        xLabel: 'Time between arrivals',
        yLabel: 'Density',
        layers: [
          { type: 'bars', x: h.centers, y: h.density, width: h.width * 0.88, color: 'ink', alpha: 0.8 },
          { type: 'line', x: gx, y: gy, color: 'signal', width: 2 },
        ],
      },
      opts,
    );
  },
  notes(p, d) {
    const lam = p.rate * p.T;
    return `
      <p>A Poisson process with rate <span class="math">λ</span> has independent increments, and the number of
      arrivals in any window of length <span class="math">t</span> is Poisson with mean
      <span class="math">λt</span>. So <span class="math">N(T)</span> has mean and variance both equal to
      <span class="math">λT</span>, and the gaps between arrivals are exponential with mean
      <span class="math">1/λ</span>.</p>
      ${compareTable(`Over ${POISSON_ENSEMBLE.toLocaleString('en')} runs up to T = ${p.T}`, [
        ['Mean of N(T)', num(lam, 2), num(mean(d.counts), 2)],
        ['Variance of N(T)', num(lam, 2), num(variance(d.counts), 2)],
        ['Mean gap', num(1 / p.rate, 3), num(mean(d.gaps), 3)],
      ])}
      <p>The exponential gap is memoryless: having waited for a while does not make the next arrival any
      sooner. That is why the process restarts afresh at every moment, and why it models calls reaching a
      switchboard, packets reaching a router, or photons hitting a detector.</p>
      <p>Raise <span class="math">λT</span> and the count histogram turns into a bell curve, because a Poisson
      count is a sum of many small independent pieces.</p>`;
  },
};

export const modules = [randomWalk, ar1, markov, poisson];
