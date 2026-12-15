import { modules } from './modules.js';
import { Plot } from './plot.js';
import { Rng, randomSeed } from './rng.js';

const $ = (selector) => document.querySelector(selector);

const plots = {
  main: new Plot($('#plot-main')),
  a: new Plot($('#plot-a')),
  b: new Plot($('#plot-b')),
};

const state = { mod: null, params: {}, seed: 0 };

function snap(control, value) {
  const clamped = Math.min(control.max, Math.max(control.min, value));
  const steps = Math.round((clamped - control.min) / control.step);
  return Number((control.min + steps * control.step).toFixed(6));
}

/** Read "#module-id?key=value&seed=123" into the current state. */
function loadFromHash() {
  const [id, query = ''] = location.hash.slice(1).split('?');
  const mod = modules.find((m) => m.id === id) ?? modules[0];
  const qs = new URLSearchParams(query);
  const params = {};
  for (const c of mod.controls) {
    const v = parseFloat(qs.get(c.key));
    params[c.key] = Number.isFinite(v) ? snap(c, v) : c.value;
  }
  const seed = parseInt(qs.get('seed'), 10);
  state.mod = mod;
  state.params = params;
  state.seed = Number.isFinite(seed) && seed >= 0 ? seed : randomSeed();
}

function writeHash() {
  const qs = new URLSearchParams();
  for (const c of state.mod.controls) qs.set(c.key, String(state.params[c.key]));
  qs.set('seed', String(state.seed));
  history.replaceState(null, '', `#${state.mod.id}?${qs}`);
}

function buildNav() {
  const nav = $('#process-list');
  nav.innerHTML = modules
    .map(
      (m) => `<a href="#${m.id}" data-id="${m.id}">
        <span class="name">${m.name}</span>
        <span class="summary">${m.summary}</span>
      </a>`,
    )
    .join('');
}

function markNav() {
  for (const a of document.querySelectorAll('#process-list a')) {
    if (a.dataset.id === state.mod.id) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
}

function buildControls() {
  const grid = $('#control-grid');
  grid.innerHTML = state.mod.controls
    .map(
      (c) => `<div class="control">
        <label for="c-${c.key}">${c.label}</label>
        <output id="o-${c.key}" for="c-${c.key}">${c.format(state.params[c.key])}</output>
        <input type="range" id="c-${c.key}" name="${c.key}"
          min="${c.min}" max="${c.max}" step="${c.step}" value="${state.params[c.key]}">
      </div>`,
    )
    .join('');
  for (const c of state.mod.controls) {
    const input = $(`#c-${c.key}`);
    input.addEventListener('input', () => {
      state.params[c.key] = Number(input.value);
      $(`#o-${c.key}`).textContent = c.format(state.params[c.key]);
      scheduleUpdate();
    });
  }
}

function buildLegend() {
  $('#legend').innerHTML = state.mod.legend
    .map(
      (item) => `<li style="color: var(--${item.color})">
        <span class="swatch ${item.kind}" aria-hidden="true"></span>
        <span style="color: var(--graphite)">${item.label}</span>
      </li>`,
    )
    .join('');
}

function showModule() {
  const mod = state.mod;
  document.title = `${mod.name} · Random processes, drawn live`;
  $('#process-title').textContent = mod.name;
  $('#process-blurb').textContent = mod.blurb;
  $('#caption-a').innerHTML = mod.captions.a;
  $('#caption-b').innerHTML = mod.captions.b;
  markNav();
  buildControls();
  buildLegend();
  update(true);
}

function update(animate) {
  const rng = new Rng(state.seed);
  const data = state.mod.compute(state.params, rng);
  state.mod.draw(data, state.params, plots, { animate });
  $('#notes').innerHTML = state.mod.notes(state.params, data);
  $('#seed').textContent = state.seed;
  writeHash();
}

let pending = false;
function scheduleUpdate() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    update(false);
  });
}

$('#resample').addEventListener('click', () => {
  state.seed = randomSeed();
  update(true);
});

window.addEventListener('hashchange', () => {
  const previous = state.mod;
  loadFromHash();
  if (state.mod !== previous) showModule();
});

const redrawAll = () => Object.values(plots).forEach((p) => p.redraw());
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redrawAll);
document.fonts?.ready.then(redrawAll);

buildNav();
loadFromHash();
showModule();
