import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Rng } from '../js/rng.js';
import {
  mean,
  variance,
  autocorrelation,
  fft,
  periodogram,
  histogram,
  integerFrequencies,
  normalPdf,
  poissonPmf,
} from '../js/stats.js';
import { niceTicks, formatTick } from '../js/ticks.js';

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} expected ${b}, got ${a}`);

test('same seed gives the same sequence', () => {
  const a = new Rng(42);
  const b = new Rng(42);
  for (let i = 0; i < 100; i++) assert.equal(a.uniform(), b.uniform());
});

test('normal draws have mean 0 and variance 1', () => {
  const rng = new Rng(7);
  const x = Array.from({ length: 200000 }, () => rng.normal());
  close(mean(x), 0, 0.01, 'mean');
  close(variance(x), 1, 0.02, 'variance');
});

test('exponential draws have mean 1 / rate', () => {
  const rng = new Rng(3);
  const x = Array.from({ length: 200000 }, () => rng.exponential(2.5));
  close(mean(x), 0.4, 0.005);
});

test('choice follows the given probabilities', () => {
  const rng = new Rng(11);
  const counts = [0, 0, 0];
  const n = 100000;
  for (let i = 0; i < n; i++) counts[rng.choice([0.2, 0.5, 0.3])]++;
  close(counts[0] / n, 0.2, 0.01);
  close(counts[1] / n, 0.5, 0.01);
  close(counts[2] / n, 0.3, 0.01);
});

test('autocorrelation is 1 at lag 0', () => {
  const rng = new Rng(5);
  const x = Array.from({ length: 500 }, () => rng.normal());
  assert.equal(autocorrelation(x, 5)[0], 1);
});

test('fft matches a direct DFT', () => {
  const rng = new Rng(9);
  const n = 16;
  const x = Array.from({ length: n }, () => rng.normal());
  const re = Float64Array.from(x);
  const im = new Float64Array(n);
  fft(re, im);
  for (let k = 0; k < n; k++) {
    let sr = 0;
    let si = 0;
    for (let t = 0; t < n; t++) {
      sr += x[t] * Math.cos((-2 * Math.PI * k * t) / n);
      si += x[t] * Math.sin((-2 * Math.PI * k * t) / n);
    }
    close(re[k], sr, 1e-9, `re[${k}]`);
    close(im[k], si, 1e-9, `im[${k}]`);
  }
});

test('fft rejects lengths that are not a power of two', () => {
  assert.throws(() => fft(new Float64Array(6), new Float64Array(6)));
});

test('periodogram of white noise averages to its variance', () => {
  const rng = new Rng(21);
  const K = 200;
  let total = 0;
  let count = 0;
  for (let k = 0; k < K; k++) {
    const x = Array.from({ length: 256 }, () => 2 * rng.normal());
    const { power } = periodogram(x);
    for (let i = 1; i < power.length - 1; i++) {
      total += power[i];
      count++;
    }
  }
  close(total / count, 4, 0.1);
});

test('histogram density integrates to one when all data is in range', () => {
  const rng = new Rng(4);
  const x = Array.from({ length: 10000 }, () => rng.uniform());
  const h = histogram(x, { bins: 20, min: 0, max: 1 });
  const area = h.density.reduce((s, d) => s + d * h.width, 0);
  close(area, 1, 1e-12);
});

test('integerFrequencies returns sorted values and shares summing to one', () => {
  const { values, shares } = integerFrequencies([3, 1, 3, 2, 3]);
  assert.deepEqual(values, [1, 2, 3]);
  assert.deepEqual(shares, [0.2, 0.2, 0.6]);
});

test('normalPdf peaks at 1 / (σ√(2π))', () => {
  close(normalPdf(2, 2, 3), 1 / (3 * Math.sqrt(2 * Math.PI)), 1e-12);
});

test('poissonPmf sums to one and has mean λ', () => {
  const lambda = 7.5;
  let s = 0;
  let m = 0;
  for (let k = 0; k < 100; k++) {
    s += poissonPmf(k, lambda);
    m += k * poissonPmf(k, lambda);
  }
  close(s, 1, 1e-10);
  close(m, lambda, 1e-8);
});

test('niceTicks lands on a 1-2-5 grid inside the range', () => {
  const { ticks, step } = niceTicks(-3.2, 17.8, 5);
  assert.equal(step, 5);
  assert.deepEqual(ticks, [0, 5, 10, 15]);
});

test('formatTick uses a true minus sign and the right decimals', () => {
  assert.equal(formatTick(-0.5, 0.5), '−0.5');
  assert.equal(formatTick(1e-17, 0.1), '0.0');
  assert.equal(formatTick(20, 10), '20');
});
