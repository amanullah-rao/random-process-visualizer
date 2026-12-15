// Simulators and closed-form results for each process. Pure functions, no DOM.

// ---- Random walk -----------------------------------------------------------

/**
 * Simple ±1 random walk. Simulates `ensemble` walks, keeps the first `paths`
 * for drawing, and tracks the ensemble variance at every step.
 */
export function simulateRandomWalk(rng, { steps, paths, p, ensemble = 1000 }) {
  const total = Math.max(ensemble, paths);
  const shown = [];
  const sum = new Float64Array(steps + 1);
  const sumSq = new Float64Array(steps + 1);
  const finals = new Float64Array(total);
  for (let k = 0; k < total; k++) {
    const keep = k < paths;
    const y = keep ? new Float64Array(steps + 1) : null;
    let s = 0;
    for (let t = 1; t <= steps; t++) {
      s += rng.uniform() < p ? 1 : -1;
      if (keep) y[t] = s;
      sum[t] += s;
      sumSq[t] += s * s;
    }
    finals[k] = s;
    if (keep) shown.push(y);
  }
  const ensembleVariance = new Float64Array(steps + 1);
  for (let t = 0; t <= steps; t++) {
    const m = sum[t] / total;
    ensembleVariance[t] = sumSq[t] / total - m * m;
  }
  return { paths: shown, finals, ensembleVariance };
}

export function randomWalkMoments(n, p) {
  return { mean: n * (2 * p - 1), variance: 4 * p * (1 - p) * n };
}

// ---- AR(1) -----------------------------------------------------------------

/** X[n] = phi X[n-1] + W[n], W ~ N(0, sigma^2), started in its stationary law. */
export function simulateAR1(rng, { n, phi, sigma }) {
  const x = new Float64Array(n);
  x[0] = Math.sqrt(ar1Variance(phi, sigma)) * rng.normal();
  for (let t = 1; t < n; t++) x[t] = phi * x[t - 1] + sigma * rng.normal();
  return x;
}

export const ar1Variance = (phi, sigma) => (sigma * sigma) / (1 - phi * phi);
export const ar1Autocorrelation = (phi, k) => phi ** Math.abs(k);
export const ar1Psd = (phi, sigma, f) =>
  (sigma * sigma) / (1 - 2 * phi * Math.cos(2 * Math.PI * f) + phi * phi);

// ---- Markov chain ----------------------------------------------------------

/**
 * Ring-shaped chain: stay in state i with probability stay[i]; when leaving,
 * move forward (i -> i+1) with probability `drift`, otherwise backward.
 */
export function ringMarkovMatrix(stay, drift) {
  const n = stay.length;
  const P = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    P[i][i] += stay[i];
    P[i][(i + 1) % n] += (1 - stay[i]) * drift;
    P[i][(i + n - 1) % n] += (1 - stay[i]) * (1 - drift);
  }
  return P;
}

export function simulateMarkov(rng, P, steps, start = 0) {
  const s = new Uint8Array(steps + 1);
  s[0] = start;
  for (let t = 1; t <= steps; t++) s[t] = rng.choice(P[s[t - 1]]);
  return s;
}

/**
 * Stationary distribution by power iteration on the lazy chain (P + I) / 2,
 * which has the same stationary law but cannot be periodic.
 */
export function stationaryDistribution(P, { tol = 1e-13, maxIter = 100000 } = {}) {
  const n = P.length;
  let pi = new Array(n).fill(1 / n);
  for (let it = 0; it < maxIter; it++) {
    const next = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      next[i] += 0.5 * pi[i];
      for (let j = 0; j < n; j++) next[j] += 0.5 * pi[i] * P[i][j];
    }
    let diff = 0;
    for (let i = 0; i < n; i++) diff += Math.abs(next[i] - pi[i]);
    pi = next;
    if (diff < tol) break;
  }
  return pi;
}

// ---- Poisson process -------------------------------------------------------

/** Arrival times on [0, T] for a homogeneous Poisson process. */
export function poissonArrivals(rng, rate, T) {
  const arrivals = [];
  let t = rng.exponential(rate);
  while (t <= T) {
    arrivals.push(t);
    t += rng.exponential(rate);
  }
  return arrivals;
}
