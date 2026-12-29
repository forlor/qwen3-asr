/**
 * Shared XSS-safe DOM helpers & authenticated fetch/audio utilities for the Demo workbench.
 */

export function cnLabel(map, key, fallback = null) {
  if (key === undefined || key === null || key === '') return fallback ?? '';
  const raw = String(key).trim();
  const k = raw.toLowerCase();
  return map[k] ?? map[raw] ?? fallback ?? raw;
}

export const JEV_PRESET_CN = {
  acoustic_scene: '主声学场景分类',
  conflict_shout: '激烈争吵 / 吼叫',
  distress_cry: '哭泣 / 尖叫 / 呼救',
  verbal_aggression: '辱骂 / 恶狠恐吓',
  abnormal_sound: '拍桌 / 撞击 / 异响',
  whisper_covert: '刻意耳语 / 密谋',
  tamper_masking: '吹麦 / 遮挡干扰',
  emotion_state: '主导情绪识别',
  audio_quality: '录音清晰度评分',
  risk_severity: '综合安全风险评分',
};

export const SCENE_ACOUSTIC_CN = {
  normal_speech: '正常对话',
  shouting_conflict: '吼叫冲突',
  crying_distress: '哭泣呼救',
  impact_alarm: '撞击警报',
  whispering: '低声耳语',
  mic_tamper: '遮麦干扰',
};

export const EMOTION_CN = {
  calm: '平静',
  anxious: '焦虑',
  sad: '悲伤',
  angry: '愤怒',
  fearful: '恐惧',
};

export const JEV_VALUE_CN = { ...SCENE_ACOUSTIC_CN, ...EMOTION_CN, yes: '命中', no: '未命中' };

export const RISK_LEVEL_CN = {
  none: '正常',
  low: '低风险',
  medium: '中风险',
  high: '高风险',
  critical: '极高危预警',
};

export const SEVERITY_CN = {
  low: '低危',
  medium: '中危',
  high: '高危',
  critical: '极高危',
};

export const CATEGORY_CN = {
  self_harm: '自伤自杀',
  violence_escape: '暴力脱逃',
  dorm_bullying: '监舍欺凌',
  contraband: '违禁品',
  collusion: '串供请托',
  officer_confrontation: '对抗管教',
  family_crisis: '亲情变故',
  remote_crime_finance: '涉黑涉诈资金',
  abuse_insult: '辱骂威胁',
  conflict: '激烈冲突',
  distress: '哭泣呼救',
  abnormal_sound: '撞击异响',
  covert: '耳语密谋',
  tamper: '遮麦干扰',
  emotion: '情绪异常',
  audio_quality: '录音异常',
  jev_risk: '声学高风险',
  keyword: '敏感词',
  custom: '自定义',
};

export const MATCH_MODE_CN = { exact: '精确', pinyin: '同音', both: '精确+同音' };
export const ALERT_STATUS_CN = { pending: '待处置', resolved: '已处置', false_positive: '误报' };
export const ROLE_CN = { inmate: '在押人员', officer: '民警', custom: '自定义', unknown: '未识别' };

export const EXTRACT_STATUS_CN = {
  needs_review: '待人工确认',
  completed: '已完成（已自动入库）',
  confirmed: '已确认入库',
  failed: '提取失败',
};

export const JOB_STATUS_CN = {
  queued: '排队中',
  processing: '处理中',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
};

export const STAGE_CN = {
  queued: '排队等待',
  preparing: '音频预处理',
  recognizing: '语音转写',
  punctuating: '标点恢复',
  aligning: '时间戳对齐',
  translating: '中英翻译',
  synthesizing: '语音合成',
  monitoring: '风险研判',
  completed: '全部完成',
  failed: '执行失败',
  cancelled: '已取消',
};

export const TIMING_CN = {
  asr: '转写',
  text_correction: '语义纠错',
  translation: '翻译',
  tts: '语音合成',
  monitor: '风险监测',
  total: '总耗时',
};

export const ANOMALY_CN = {
  sudden_loud_spike: '音量骤升',
  audio_clipping: '削波失真',
  mic_muted_or_dead: '静默/无信号',
  prolonged_silence: '异常长静默',
  abnormally_fast_speech: '语速过快',
  heavy_speaker_overlap: '抢话重叠',
  frequent_interruption: '频繁打断',
};

export const TRIGGER_CN = {
  periodic: '定时滑窗',
  utterance_end: '句末触发',
  session_end: '结束汇总',
  window: '滑窗',
};

export const LANG_CN = { zh: '中文', en: '英文', auto: '自动' };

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
          textContent: `${v.name} [${cnLabel(ROLE_CN, v.role || 'custom')}] (${v.voice_id.slice(0, 8)})`,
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
