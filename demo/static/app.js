import {CTMeshViewer} from './mesh.js?v=3';

const $ = id => document.getElementById(id);
const state = {scene: null, meta: null, axis: 1, index: 0, epoch: 0, renderSequence: 0, sliceSequence: 0,
  ready: false, hosted: false, device: null, showUsage: false, view: {azimuth: 35, elevation: 15}, errors: [], render: null, slice: null};

async function refreshUsage() {
  try {
    const data = await api('/api/usage');
    $('usage-month').textContent = data.available ? Number(data.last_30_days).toLocaleString('en-US') : '—';
    $('usage-today').textContent = data.available ? Number(data.today).toLocaleString('en-US') : '—';
  } catch {} // Statistics must not interrupt reconstruction viewing.
}

function error(message) {
  $('error').hidden = false;
  $('error').querySelector('span').textContent = message;
  state.errors.push(message);
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let text = 'Unable to load the selected scene. Check the local terminal and retry.';
    try {text = (await response.json()).detail || text;} catch {}
    throw new Error(text);
  }
  return response.json();
}

function disableLink(id) {
  const element = $(id);
  element.removeAttribute('href');
  element.removeAttribute('download');
  element.classList.add('disabled');
  element.setAttribute('aria-disabled', 'true');
}

function link(id, href, filename) {
  const element = $(id);
  element.href = href;
  if (filename) element.download = filename;
  element.classList.remove('disabled');
  element.setAttribute('aria-disabled', 'false');
}

function cameraChanged(view) {
  state.view = view;
  $('view-angle').textContent = view.azimuth.toFixed(1) + '° / ' + view.elevation.toFixed(1) + '°';
  if (state.ready && state.render && (Math.abs(state.render.azimuth - view.azimuth) > .3 || Math.abs(state.render.elevation - view.elevation) > .3)) {
    $('render-info').textContent = 'View changed · Render to update';
  }
}

let viewer;
try {
  viewer = new CTMeshViewer($('mesh-canvas'), cameraChanged, index => setSlice(index));
} catch (exception) {
  error('The 3D mesh needs WebGL. Enable hardware acceleration in your browser and reload.');
  throw exception;
}

let sliceTimer;
function fitSlice() {
  if (!state.slice) return;
  // Size in layout pixels so the page zoom is applied only once.
  const box = $('slice-viewport');
  const width = Math.min(box.clientWidth, box.clientHeight * state.slice.aspect_ratio);
  $('slice-image').style.width = width + 'px';
  $('slice-image').style.height = width / state.slice.aspect_ratio + 'px';
}
new ResizeObserver(fitSlice).observe($('slice-viewport'));

function setSlice(index, immediate = false) {
  if (!state.meta) return;
  state.index = Math.max(0, Math.min(state.meta.shape[state.axis] - 1, Math.round(index)));
  $('slice-position').value = state.index;
  $('slice-caption').textContent = (state.index + 1) + ' / ' + state.meta.shape[state.axis];
  viewer.updatePlane(state.axis, state.index);
  // Invalidate an in-flight slice immediately, including during the debounce delay.
  const sequence = ++state.sliceSequence;
  disableLink('slice-download');
  clearTimeout(sliceTimer);
  if (immediate) return updateSlice(sequence);
  sliceTimer = setTimeout(updateSlice, 70, sequence);
}

async function updateSlice(sequence) {
  if (!state.meta) return;
  const epoch = state.epoch, scene = state.scene, axis = state.axis, index = state.index;
  const isCurrent = () => epoch === state.epoch && sequence === state.sliceSequence;
  try {
    const result = await api('/api/slice/' + scene + '?axis=' + axis + '&index=' + index);
    if (!isCurrent()) return;
    await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = resolve;
      image.onerror = reject;
      image.src = result.image_url;
    });
    if (!isCurrent()) return;
    state.slice = result;
    fitSlice();
    $('slice-image').src = result.image_url;
    $('slice-image').hidden = false;
    $('slice-loading').hidden = true;
    link('slice-download', result.image_url, scene + '-slice-' + 'XYZ'[axis] + '-' + (index + 1) + '.png');
  } catch (exception) {
    if (isCurrent()) error(exception.message || 'Unable to load the CT slice');
  }
}

function showProjectionProgress(message, fraction) {
  const label = $('projection-status'), bar = $('projection-progress');
  if (label.textContent !== message) label.textContent = message;
  if (Number.isFinite(fraction)) {
    const percent = Math.floor(fraction * 100);
    bar.setAttribute('aria-valuenow', percent);
    bar.style.setProperty('--progress', percent + '%');
  } else {
    bar.removeAttribute('aria-valuenow');
    bar.style.removeProperty('--progress');
  }
}

async function requestProjection(payload, onProgress) {
  const headers = {'Content-Type': 'application/json'};
  if (!state.hosted) {
    return api('/api/render', {method: 'POST', headers, body: JSON.stringify(payload)});
  }
  const endpoint = '/gradio_api/call/render_xray';
  const {event_id: eventId} = await api(endpoint, {method: 'POST', headers, body: JSON.stringify({data: [payload]})});
  return new Promise((resolve, reject) => {
    // A Gradio call without a session hash uses its event ID as the session.
    // The full queue stream includes progress as well as the final image.
    const events = new EventSource('/gradio_api/queue/data?session_hash=' + encodeURIComponent(eventId));
    function fail() {
      events.close();
      reject(new Error('Unable to render the projection. Please retry.'));
    }
    events.onerror = fail;
    events.onmessage = event => {
      try {
        const data = JSON.parse(event.data);
        if (data.success === false || data.msg === 'close_stream') return fail();
        if (data.msg === 'estimation') onProgress('Waiting for ' + state.device + '…');
        if (data.msg === 'process_starts') onProgress('Preparing SAX-NeRF X-ray…');
        if (data.msg === 'progress') {
          onProgress('Rendering SAX-NeRF X-ray on ' + state.device + '…', data.progress_data[0]?.progress);
        }
        if (data.msg === 'process_completed') {
          const result = data.output?.data?.[0];
          if (!result?.image_url) return fail();
          events.close();
          resolve(result);
        }
      } catch { fail(); }
    };
  });
}

async function renderProjection(event) {
  if (!state.ready) return;
  const epoch = state.epoch, sequence = ++state.renderSequence;
  const current = () => epoch === state.epoch && sequence === state.renderSequence;
  $('render-button').disabled = true;
  $('render-button').setAttribute('aria-busy', 'true');
  $('projection-loading').hidden = false;
  showProjectionProgress(state.hosted ? 'Preparing projection…' : 'Rendering SAX-NeRF X-ray…');
  const view = event?.type === 'change' && state.render?.scene === state.scene
    ? {azimuth: state.render.azimuth, elevation: state.render.elevation} : viewer.getView();
  const payload = {scene: state.scene, ...view, resolution: Number($('resolution').value),
    exposure: Number($('exposure').value), invert: $('invert').checked, count_use: state.showUsage && event?.type === 'click'};
  try {
    const result = await requestProjection(payload, (message, fraction) => {
      if (current()) showProjectionProgress(message, fraction);
    });
    if (!current()) return;
    showProjectionProgress('Loading projection…', result.cached ? undefined : 1);
    await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => {
        if (current()) {
          $('projection-image').src = result.image_url;
          $('projection-image').hidden = false;
        }
        resolve();
      };
      image.onerror = reject;
      image.src = result.image_url;
    });
    if (!current()) return;
    state.render = result;
    $('render-info').textContent = result.resolution + ' × ' + result.resolution + ' pixels · '
      + (result.compute_ms / 1000).toFixed(2) + ' s' + (result.cached ? ' · cached' : '');
    cameraChanged(viewer.getView());
    link('projection-download', result.download_url, state.scene + '-projection.npy');
    if (payload.count_use) refreshUsage();
  } catch (exception) {
    if (current()) error(exception.message || 'Unable to render the projection');
  } finally {
    if (current()) {
      $('projection-loading').hidden = true;
      $('render-button').disabled = false;
      $('render-button').removeAttribute('aria-busy');
    }
  }
}

async function loadScene(scene) {
  const epoch = ++state.epoch;
  state.scene = scene;
  state.ready = false;
  state.meta = null;
  state.render = null;
  state.slice = null;
  clearTimeout(sliceTimer);
  $('error').hidden = true;
  $('scene-select').value = scene;
  for (const tile of document.querySelectorAll('.scene-tile')) {
    const selected = tile.dataset.scene === scene;
    tile.classList.toggle('selected', selected);
    tile.setAttribute('aria-pressed', String(selected));
  }
  const name = $('scene-select').selectedOptions[0].text;
  $('mesh-info').textContent = 'Preparing reconstructed CT…';
  for (const id of ['mesh-loading', 'projection-loading', 'slice-loading']) $(id).hidden = false;
  $('mesh-loading').querySelector('span:last-child').textContent = 'Preparing ' + name + ' mesh…';
  showProjectionProgress('Preparing projection…');
  for (const id of ['projection-image', 'slice-image']) $(id).hidden = true;
  for (const id of ['mesh-download', 'slice-download', 'projection-download']) disableLink(id);
  $('render-button').disabled = true;
  $('render-button').removeAttribute('aria-busy');
  $('slice-position').disabled = true;
  try {
    const meta = await api('/api/scene/' + scene, {method: 'POST'});
    if (epoch !== state.epoch) return;
    state.meta = meta;
    $('mesh-info').textContent = meta.mesh_vertices.toLocaleString() + ' vertices';
    link('mesh-download', '/api/download/mesh/' + scene, scene + '-sax-nerf.glb');
    const loaded = await viewer.load(meta);
    if (epoch !== state.epoch || !loaded) return;
    viewer.setPlaneVisible($('show-plane').checked);
    $('mesh-loading').hidden = true;
    state.ready = true;
    $('slice-position').max = meta.shape[state.axis] - 1;
    $('slice-position').disabled = false;
    $('render-button').disabled = false;
    await setSlice(Math.floor(meta.shape[state.axis] / 2), true);
    if (epoch === state.epoch) await renderProjection();
  } catch (exception) {
    if (epoch === state.epoch) error(exception.message || 'Unable to prepare this scene');
  }
}

$('retry').addEventListener('click', () => loadScene(state.scene));
$('scene-select').addEventListener('change', event => loadScene(event.target.value));
$('render-button').addEventListener('click', renderProjection);
$('reset-view').addEventListener('click', () => viewer.reset());
$('mesh-opacity').addEventListener('input', event => viewer.setOpacity(event.target.value));
$('show-plane').addEventListener('change', event => viewer.setPlaneVisible(event.target.checked));
$('slice-position').addEventListener('input', event => setSlice(Number(event.target.value)));
$('slice-position').addEventListener('change', () => setSlice(state.index, true));
for (const button of document.querySelectorAll('[data-axis]')) {
  button.addEventListener('click', () => {
    state.axis = Number(button.dataset.axis);
    for (const sibling of document.querySelectorAll('[data-axis]')) {
      const selected = sibling === button;
      sibling.classList.toggle('selected', selected);
      sibling.setAttribute('aria-pressed', String(selected));
    }
    if (state.meta) {
      $('slice-position').max = state.meta.shape[state.axis] - 1;
      setSlice(Math.floor(state.meta.shape[state.axis] / 2), true);
    }
  });
}
$('slice-viewport').addEventListener('wheel', event => {
  if (!state.ready) return;
  event.preventDefault();
  setSlice(state.index + Math.sign(event.deltaY) * (event.shiftKey ? 5 : 1));
}, {passive: false});
for (const id of ['exposure', 'invert']) $(id).addEventListener('change', renderProjection);
$('resolution').addEventListener('change', renderProjection);

window.__saxDemo = {state, viewer, loadScene, setSlice, renderProjection};
window.addEventListener('error', event => state.errors.push(event.message));
window.addEventListener('unhandledrejection', event => state.errors.push(String(event.reason)));

try {
  const catalog = await api('/api/scenes');
  state.hosted = Boolean(catalog.hosted);
  if (state.hosted) state.device = catalog.device_type === 'cuda' ? 'GPU' : 'CPU';
  $('local-badge').hidden = state.hosted;
  state.showUsage = Boolean(catalog.show_usage);
  $('usage-counts').hidden = !state.showUsage;
  if (state.showUsage) {
    $('mesh-download').addEventListener('click', () => setTimeout(refreshUsage, 3000));
    refreshUsage();
    setInterval(refreshUsage, 30000);
  }
  for (const item of catalog.scenes) {
    $('scene-select').add(new Option(item.name, item.id));
    const tile = document.createElement('button');
    tile.className = 'scene-tile';
    tile.dataset.scene = item.id;
    tile.title = item.name;
    tile.setAttribute('aria-label', 'Load ' + item.name);
    tile.innerHTML = '<img alt="" loading="lazy" src="' + item.thumbnail + '"><span>' + item.name + '</span>';
    tile.addEventListener('click', () => loadScene(item.id));
    $('scene-gallery').append(tile);
  }
  await loadScene(catalog.default_scene);
} catch (exception) {
  error(exception.message);
}
