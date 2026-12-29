/**
 * Shared XSS-safe DOM helpers & authenticated fetch/audio utilities for the Demo workbench.
 */

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null) continue;
      if (k === 'className') node.className = v;
      else if (k === 'textContent') node.textContent = v;
      else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
      else if (k === 'dataset' && typeof v === 'object') Object.assign(node.dataset, v);
      else if (k in node) node[k] = v;
      else node.setAttribute(k, String(v));
    }
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.appendChild(typeof child === 'string' || typeof child === 'number'
      ? document.createTextNode(String(child))
      : child);
  }
  return node;
}

export function setBanner(target, msg, isErr = false) {
  if (!target) return;
  target.textContent = msg;
  target.classList.toggle('error', Boolean(isErr));
}

export function fmtTs(unixSec) {
  if (!unixSec) return '--';
  const d = new Date(Number(unixSec) * 1000);
  return Number.isNaN(d.getTime()) ? '--' : d.toLocaleString('zh-CN', { hour12: false });
}

export function b64ToBlob(b64, mime) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

export function createApiContext({ base, getApiKey }) {
  const blobUrls = new Set();
  const apiUrl = (path) => `${base}${path.startsWith('/') ? path : `/${path}`}`;
  const hasApiKey = () => Boolean(getApiKey());
  const authHeaders = (extra = {}) => {
    const k = getApiKey();
    return k ? { ...extra, Authorization: `Bearer ${k}` } : { ...extra };
  };
  const trackBlobUrl = (blob) => {
    const url = URL.createObjectURL(blob);
    blobUrls.add(url);
    return url;
  };
  const revokeAll = () => {
    for (const url of blobUrls) URL.revokeObjectURL(url);
    blobUrls.clear();
  };

  async function fetchJson(path, opts = {}) {
    const headers = authHeaders(opts.headers || {});
    const resp = await fetch(apiUrl(path), { ...opts, headers });
    const text = await resp.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { message: text }; }
    if (!resp.ok) {
      const msg = data.message || data.detail || data.error?.message || `HTTP ${resp.status}`;
      throw new Error(`${msg} (HTTP ${resp.status})`);
    }
    return data;
  }

  async function fetchBlob(path, opts = {}) {
    const headers = authHeaders(opts.headers || {});
    const resp = await fetch(apiUrl(path), { ...opts, headers });
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const err = await resp.json();
        msg = err.message || err.detail || msg;
      } catch {}
      throw new Error(`${msg} (HTTP ${resp.status})`);
    }
    return { blob: await resp.blob(), headers: resp.headers };
  }

  async function attachAuthAudio(audioEl, pathOrUrl) {
    const fullUrl = pathOrUrl.startsWith('http') || pathOrUrl.startsWith('blob:')
      ? pathOrUrl
      : apiUrl(pathOrUrl);
    if (!hasApiKey()) {
      audioEl.src = fullUrl;
      return fullUrl;
    }
    const resp = await fetch(fullUrl, { headers: authHeaders() });
    if (!resp.ok) return null;
    const url = trackBlobUrl(await resp.blob());
    audioEl.src = url;
    return url;
  }

  async function loadVoices(selectEl, { includeEmptyLabel = '（默认音色）' } = {}) {
    if (!selectEl) return [];
    const prev = selectEl.value;
    selectEl.textContent = '';
    if (includeEmptyLabel !== null) {
      selectEl.appendChild(el('option', { value: '', textContent: includeEmptyLabel }));
    }
    try {
      const data = await fetchJson('/v1/voices?limit=200');
      const list = data.voices || [];
      for (const v of list) {
        selectEl.appendChild(el('option', {
          value: v.voice_id,
          textContent: `${v.name} [${v.role || 'custom'}] (${v.voice_id.slice(0, 8)})`,
        }));
      }
      if (prev && [...selectEl.options].some((o) => o.value === prev)) selectEl.value = prev;
      return list;
    } catch {
      return [];
    }
  }

  return {
    apiUrl, hasApiKey, authHeaders, trackBlobUrl, revokeAll,
    fetchJson, fetchBlob, attachAuthAudio, loadVoices,
  };
}
