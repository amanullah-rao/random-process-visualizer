import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Rng } from '../js/rng.js';
import { mean, variance, autocorrelation } from '../js/stats.js';
import {
  simulateRandomWalk,
  randomWalkMoments,
  simulateAR1,
  ar1Variance,
  ar1Psd,
  ringMarkovMatrix,
  simulateMarkov,
  stationaryDistribution,
  poissonArrivals,
} from '../js/processes.js';

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} expected ${b}, got ${a}`);

test('random walk final positions match the theoretical mean and variance', () => {
  const rng = new Rng(1);
  const steps = 400;
  const p = 0.6;
  const { finals, paths, ensembleVariance } = simulateRandomWalk(rng, { steps, paths: 5, p, ensemble: 8000 });
  const { mean: m, variance: v } = randomWalkMoments(steps, p);
  assert.equal(paths.length, 5);
  assert.equal(paths[0].length, steps + 1);
  close(mean(finals), m, 0.6, 'mean');
  close(variance(finals) / v, 1, 0.05, 'variance ratio');
  close(ensembleVariance[steps] / v, 1, 0.05, 'ensemble variance ratio');
});

test('random walk positions keep the parity of the step count', () => {
  const { finals } = simulateRandomWalk(new Rng(2), { steps: 51, paths: 1, p: 0.5, ensemble: 200 });
  for (const s of finals) assert.equal(Math.abs(s) % 2, 1);
});

test('AR(1) matches its stationary variance and lag-1 correlation', () => {
  const rng = new Rng(3);
  const phi = 0.7;
  const sigma = 1.5;
  const x = simulateAR1(rng, { n: 200000, phi, sigma });
  close(variance(x) / ar1Variance(phi, sigma), 1, 0.03, 'variance ratio');
  close(autocorrelation(x, 1)[1], phi, 0.01, 'lag 1');
});

test('AR(1) spectrum integrates to its variance', () => {
  const phi = -0.4;
  const sigma = 0.8;
  const n = 20000;
  let s = 0;
  for (let i = 0; i < n; i++) s += ar1Psd(phi, sigma, -0.5 + (i + 0.5) / n) / n;
  close(s, ar1Variance(phi, sigma), 1e-6);
});

test('ring Markov matrix rows sum to one', () => {
  const P = ringMarkovMatrix([0.7, 0.2, 0], 0.3);
  for (const row of P) close(row.reduce((a, b) => a + b, 0), 1, 1e-12);
});

test('stationary distribution solves π = πP', () => {
  const P = ringMarkovMatrix([0.7, 0.5, 0.3], 0.8);
  const pi = stationaryDistribution(P);
  close(pi.reduce((a, b) => a + b, 0), 1, 1e-12, 'sum');
  for (let j = 0; j < 3; j++) {
    let s = 0;
    for (let i = 0; i < 3; i++) s += pi[i] * P[i][j];
    close(s, pi[j], 1e-10, `component ${j}`);
  }
});

test('stationary distribution of a periodic cycle is uniform', () => {
  const pi = stationaryDistribution(ringMarkovMatrix([0, 0, 0], 1));
  for (const v of pi) close(v, 1 / 3, 1e-10);
});

test('Markov chain occupancy converges to π', () => {
  const P = ringMarkovMatrix([0.6, 0.3, 0.1], 0.5);
  const pi = stationaryDistribution(P);
  const path = simulateMarkov(new Rng(8), P, 200000, 0);
  const counts = [0, 0, 0];
  for (const s of path) counts[s]++;
  for (let i = 0; i < 3; i++) close(counts[i] / path.length, pi[i], 0.01, `state ${i}`);
});

test('Poisson counts have mean and variance λT', () => {
  const rng = new Rng(13);
  const rate = 3;
  const T = 4;
  const counts = Array.from({ length: 20000 }, () => poissonArrivals(rng, rate, T).length);
  close(mean(counts), rate * T, 0.1, 'mean');
  close(variance(counts), rate * T, 0.4, 'variance');
});

test('Poisson arrivals are increasing and inside [0, T]', () => {
  const a = poissonArrivals(new Rng(14), 5, 10);
  for (let i = 0; i < a.length; i++) {
    assert.ok(a[i] > 0 && a[i] <= 10);
    if (i > 0) assert.ok(a[i] > a[i - 1]);
  }
});
