// Estimators and reference distributions. Pure functions, no DOM.

export function mean(x) {
  let s = 0;
  for (const v of x) s += v;
  return s / x.length;
}

/** Unbiased sample variance. */
export function variance(x) {
  const m = mean(x);
  let s = 0;
  for (const v of x) s += (v - m) ** 2;
  return s / (x.length - 1);
}

/** Normalised (biased) sample autocorrelation for lags 0..maxLag. */
export function autocorrelation(x, maxLag) {
  const n = x.length;
  const m = mean(x);
  let c0 = 0;
  for (const v of x) c0 += (v - m) ** 2;
  const out = new Float64Array(maxLag + 1);
  if (c0 === 0) return out;
  for (let k = 0; k <= maxLag; k++) {
    let s = 0;
    for (let t = 0; t + k < n; t++) s += (x[t] - m) * (x[t + k] - m);
    out[k] = s / c0;
  }
  return out;
}

/** In-place iterative radix-2 FFT. Length must be a power of two. */
export function fft(re, im) {
  const n = re.length;
  if (n & (n - 1)) throw new Error('fft length must be a power of two');
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < half; k++) {
        const a = i + k;
        const b = a + half;
        const xr = re[b] * cr - im[b] * ci;
        const xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

/**
 * Periodogram |X(f)|^2 / N on f in [0, 0.5] cycles per sample.
 * The signal is zero-padded to a power of two; the scale still estimates the PSD.
 */
export function periodogram(x, { demean = true } = {}) {
  const n = x.length;
  let size = 1;
  while (size < n) size <<= 1;
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  const m = demean ? mean(x) : 0;
  for (let i = 0; i < n; i++) re[i] = x[i] - m;
  fft(re, im);
  const half = size / 2;
  const freq = new Float64Array(half + 1);
  const power = new Float64Array(half + 1);
  for (let k = 0; k <= half; k++) {
    freq[k] = k / size;
    power[k] = (re[k] ** 2 + im[k] ** 2) / n;
  }
  return { freq, power };
}

/** Histogram as a density: bars integrate to the share of data inside [min, max]. */
export function histogram(data, { bins, min, max }) {
  const width = (max - min) / bins;
  const counts = new Float64Array(bins);
  for (const v of data) {
    if (v < min || v > max) continue;
    const i = Math.min(bins - 1, Math.floor((v - min) / width));
    counts[i]++;
  }
  const centers = new Float64Array(bins);
  const density = new Float64Array(bins);
  for (let i = 0; i < bins; i++) {
    centers[i] = min + (i + 0.5) * width;
    density[i] = counts[i] / (data.length * width);
  }
  return { centers, density, width };
}

/** Relative frequency of each integer value. Returns sorted values and shares. */
export function integerFrequencies(data) {
  const counts = new Map();
  for (const v of data) counts.set(v, (counts.get(v) || 0) + 1);
  const values = [...counts.keys()].sort((a, b) => a - b);
  return { values, shares: values.map((v) => counts.get(v) / data.length) };
}

export function normalPdf(x, mu, sigma) {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

const logFactorials = [0];
function logFactorial(k) {
  for (let i = logFactorials.length; i <= k; i++) {
    logFactorials[i] = logFactorials[i - 1] + Math.log(i);
  }
  return logFactorials[k];
}

export function poissonPmf(k, lambda) {
  if (k < 0) return 0;
  if (lambda === 0) return k === 0 ? 1 : 0;
  return Math.exp(k * Math.log(lambda) - lambda - logFactorial(k));
}
