# Random processes, drawn live

An interactive visualizer for four core random processes from a first course in probability and stochastic processes. Move a slider and the simulated samples redraw instantly next to the exact theory, so you can see when the two agree and when they don't.

It runs entirely in the browser: plain JavaScript and the canvas API, with no framework, no build step and no runtime dependencies.

<!-- Add a screenshot after the first deploy: docs/screenshot.png -->

## What's inside

| Process | Main plot | Supporting plots | Ideas it shows |
| --- | --- | --- | --- |
| **Random walk** | Up to 100 paths with the theoretical mean and ±2σ envelope | Histogram of final positions vs. Gaussian; ensemble variance vs. `4p(1−p)n` | Non-stationarity, diffusion, central limit theorem |
| **AR(1) process** | One realization with ±2σ stationary bounds | Autocorrelation from one path vs. `φᵏ`; averaged periodogram vs. exact PSD | Wide-sense stationarity, ergodicity, Wiener–Khinchin, Bartlett averaging |
| **Markov chain** | State trajectory of a 3-state ring chain | Observed occupancy vs. stationary π; running share of time per state | `π = πP`, irreducibility, periodic chains |
| **Poisson process** | Counting paths `N(t)` with `λt ± 2√(λt)` | Distribution of `N(T)` vs. Poisson pmf; inter-arrival histogram vs. exponential | Independent increments, memorylessness |

Each process also gets a short write-up below the plots, with a live table that compares the theoretical values against the simulated ones.

### Reproducible figures

Every simulation uses a seeded generator (Mulberry32 plus Box–Muller). The current process, all slider values and the seed are kept in the page address, for example:

```
#ar1?phi=0.95&sigma=1&n=2048&K=1&seed=1234
```

Share that link and the other person sees exactly the same figure. Moving a slider keeps the seed, so the paths change smoothly instead of jumping to a new random draw.

## Run it locally

You need Node.js 20 or newer. Nothing has to be installed.

```bash
npm start      # serves the site at http://localhost:5173
npm test       # runs the unit tests with node:test
```

Any static file server works too, for example `python -m http.server`.

## Tests

`tests/` checks the numerical core against the theory: the FFT against a direct DFT, random-walk and AR(1) moments, the AR(1) spectrum integrating to its variance, `π = πP` for the Markov chain, Poisson counts with mean and variance `λT`, and more. The tests run on every push and pull request.

## Deploy to GitHub Pages

`.github/workflows/ci.yml` runs the tests, then publishes `index.html`, `css/` and `js/` to GitHub Pages on every push to `main`. To turn it on:

1. Push the repository to GitHub.
2. Open **Settings → Pages** and set **Source** to **GitHub Actions**.
3. Push to `main`. The site address appears in the workflow run.

## Project layout

```
index.html          page structure
css/style.css       graph-paper theme, blueprint theme in dark mode
js/rng.js           seeded uniform, normal, exponential and discrete draws
js/stats.js         mean, variance, autocorrelation, FFT, periodogram, histograms, pmf/pdf
js/processes.js     simulators and closed-form results for each process
js/modules.js       controls, plots and write-up for each process
js/plot.js          small canvas plotting layer
js/ticks.js         axis tick placement and labels
js/main.js          state, URL handling and wiring
tests/              node:test unit tests
scripts/serve.js    dependency-free dev server
```

## Ideas for next steps

- Brownian motion and geometric Brownian motion
- Random-phase sinusoid, to show wide-sense stationarity and ergodicity in the mean
- Filtering white noise through a user-defined FIR/IIR filter
- Gaussian processes with selectable kernels
- Exporting the current figure as PNG or SVG

## Author

Developed by [Amanullah](https://github.com/amanullah-rao).

## License

[MIT](LICENSE)
