/**
 * Tab 5 (Translation SSE/Batch) & Tab 6 (Standalone Jev, Keyword Library & Historical Alerts).
 */

import {
  ALERT_STATUS_CN,
  CATEGORY_CN,
  cnLabel,
  el,
  fmtTs,
  JEV_PRESET_CN,
  JEV_VALUE_CN,
  LANG_CN,
  MATCH_MODE_CN,
  RISK_LEVEL_CN,
  setBanner,
  SEVERITY_CN,
} from './helpers.js?v=4';

export function mountTranslateTab(root, ctx) {
  root.textContent = '';
  let abortCtrl = null;

  const srcText = el('textarea', { rows: 6, value: '请严格遵守监区管理规定，禁止私藏违禁品或相互串供。\n如有家庭实际困难，请及时向管教民警书面反映。' });
  const dirSel = el('select', {}, el('option', { value: 'auto', textContent: '自动识别（中英互译）' }), el('option', { value: 'zh2en', textContent: '中译英' }), el('option', { value: 'en2zh', textContent: '英译中' }));
  const glossaryIn = el('input', { type: 'text', placeholder: '术语表 JSON，如 {"监区":"ward","串供":"collusion"}' });
  const contextIn = el('input', { type: 'text', placeholder: '可选领域上下文（如：司法监所管教谈话）' });
  const chkStream = el('input', { type: 'checkbox', checked: true });
  const btnTrans = el('button', { type: 'button', className: 'btn primary', textContent: '执行翻译 (/v1/translate)' });
  const btnBatch = el('button', { type: 'button', className: 'btn secondary', textContent: '按行批量翻译 (/v1/translate/batch)' });
  const statusBar = el('div', { className: 'status-line', textContent: '就绪 · 支持 SSE 流式输出、自定义术语表与按行批量并发翻译' });
  const outBox = el('div', { className: 'seg-list' }, el('div', { className: 'placeholder', textContent: '翻译结果将显示在这里…' }));

  function parseParams() {
    const dir = dirSel.value;
    const [source_lang, target_lang] = dir === 'zh2en' ? ['zh', 'en'] : (dir === 'en2zh' ? ['en', 'zh'] : ['auto', 'auto']);
    let glossary = {};
    if (glossaryIn.value.trim()) glossary = JSON.parse(glossaryIn.value.trim());
    return { source_lang, target_lang, glossary, context: contextIn.value.trim() };
  }

  function cleanup() {
    if (abortCtrl) { abortCtrl.abort(); abortCtrl = null; }
  }

  btnTrans.onclick = async () => {
    const text = srcText.value.trim();
    if (!text) return;
    cleanup();
    let params;
    try { params = parseParams(); } catch (e) { setBanner(statusBar, `术语表 JSON 格式错误：${e.message}`, true); return; }

    btnTrans.disabled = btnBatch.disabled = true;
    outBox.textContent = '';
    const t0 = performance.now();
    try {
      if (!chkStream.checked) {
        setBanner(statusBar, '正在执行单次翻译…');
        const res = await ctx.fetchJson('/v1/translate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text, ...params, stream: false }),
        });
        outBox.appendChild(el('div', { className: 'text-preview', textContent: res.translated_text }));
        setBanner(statusBar, `✅ 翻译完成（${cnLabel(LANG_CN, res.source_lang)}→${cnLabel(LANG_CN, res.target_lang)}，模型 ${res.model}，${Math.round(res.latency_ms || (performance.now() - t0))}ms）`);
        return;
      }

      abortCtrl = new AbortController();
      setBanner(statusBar, '正在建立 SSE 流式翻译…');
      const resp = await fetch(ctx.apiUrl('/v1/translate'), {
        method: 'POST',
        headers: ctx.authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ text, ...params, stream: true }),
        signal: abortCtrl.signal,
      });
      if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`);
      const preview = el('div', { className: 'text-preview' });
      outBox.appendChild(preview);

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data:')) continue;
          const payload = line.slice(5).trim();
          if (payload === '[DONE]') continue;
          const obj = JSON.parse(payload);
          if (obj.error) throw new Error(obj.error);
          if (obj.delta) preview.textContent += obj.delta;
        }
      }
      setBanner(statusBar, `✅ 流式翻译完成（耗时 ${Math.round(performance.now() - t0)}ms）`);
    } catch (err) {
      if (err.name !== 'AbortError') setBanner(statusBar, `翻译失败：${err.message}`, true);
    } finally {
      abortCtrl = null;
      btnTrans.disabled = btnBatch.disabled = false;
    }
  };

  btnBatch.onclick = async () => {
    const lines = srcText.value.split('\n').map((s) => s.trim()).filter(Boolean);
    if (!lines.length) return;
    let params;
    try { params = parseParams(); } catch (e) { setBanner(statusBar, `术语表 JSON 格式错误：${e.message}`, true); return; }

    btnTrans.disabled = btnBatch.disabled = true;
    setBanner(statusBar, `正在并发批量翻译 ${lines.length} 行…`);
    try {
      const res = await ctx.fetchJson('/v1/translate/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ texts: lines, ...params }),
      });
      outBox.textContent = '';
      for (const item of res.items || []) {
        outBox.appendChild(el('div', { className: 'seg-item' },
          el('div', { className: 'muted', textContent: `#${item.index + 1} (${Math.round(item.latency_ms)}ms) · ${item.source_text}` }),
          el('div', { textContent: item.translated_text }),
        ));
      }
      setBanner(statusBar, `✅ 批量翻译完成（模型 ${res.model}）`);
    } catch (err) {
      setBanner(statusBar, `批量翻译失败：${err.message}`, true);
    } finally {
      btnTrans.disabled = btnBatch.disabled = false;
    }
  };

  root.appendChild(el('div', { className: 'sub-workspace' },
    el('section', { className: 'panel' },
      el('div', { className: 'section-head' }, el('h2', { textContent: '中英互译（单条 / SSE 流式 / 按行批量）' })),
      el('div', { className: 'form-grid' },
        el('label', { className: 'field' }, '翻译方向', dirSel),
        el('label', { className: 'chk' }, chkStream, '启用 SSE 流式吐字'),
        el('label', { className: 'field' }, '专业术语表（JSON，可选）', glossaryIn),
        el('label', { className: 'field' }, '领域上下文', contextIn),
      ),
      el('label', { className: 'field' }, '待翻译文本（批量模式下按换行分条）', srcText),
      el('div', { className: 'actions wrap' }, btnTrans, btnBatch),
      statusBar,
    ),
    el('section', { className: 'panel' },
      el('div', { className: 'section-head' }, el('h2', { textContent: '翻译输出结果' })),
      outBox,
    ),
  ));

  return { cleanup };
}

export function mountToolsTab(root, ctx) {
  root.textContent = '';

  const jevFile = el('input', { type: 'file', accept: 'audio/*,.wav,.mp3,.m4a,.flac' });
  const presetBox = el('div', { className: 'preset-grid' });
  const customTasks = el('textarea', { rows: 3, placeholder: '可选自定义 tasks JSON，例如 [{"id":"door_knock","task":"noul","question":"Is someone knocking loudly on a door?"}]' });
  const btnJev = el('button', { type: 'button', className: 'btn primary', textContent: '执行独立 Jev 研判 (/v1/audio/jev)' });
  const jevStatus = el('div', { className: 'status-line', textContent: '就绪 · 勾选内置预设或自定义任务测试 Qwen-Audio-3.1-Jev 音频理解' });
  const jevResBox = el('div', { className: 'seg-list' });

  const scanIn = el('input', { type: 'text', placeholder: '输入待检测文本（测试精确+拼音同音匹配，如：今晚打算紫纱）' });
  const btnScan = el('button', { type: 'button', className: 'btn secondary small', textContent: '扫描测试' });
  const scanOut = el('div', { className: 'hit-pills' });
  const toolsStatus = el('div', { className: 'status-line', textContent: '词库 & 历史预警操作就绪' });
  const kwWord = el('input', { type: 'text', placeholder: '新增词条' });
  const kwCat = el('select', {},
    el('option', { value: 'custom', textContent: '自定义' }),
    el('option', { value: 'self_harm', textContent: '自伤自杀' }),
    el('option', { value: 'violence_escape', textContent: '暴力脱逃' }),
    el('option', { value: 'dorm_bullying', textContent: '监舍欺凌' }),
    el('option', { value: 'contraband', textContent: '违禁品' }),
    el('option', { value: 'collusion', textContent: '串供请托' }),
    el('option', { value: 'officer_confrontation', textContent: '对抗管教' }),
    el('option', { value: 'family_crisis', textContent: '亲情变故' }),
    el('option', { value: 'remote_crime_finance', textContent: '涉黑涉诈资金' }),
    el('option', { value: 'abuse_insult', textContent: '辱骂威胁' }),
  );
  const kwSev = el('select', {}, el('option', { value: 'high', textContent: '高危' }), el('option', { value: 'critical', textContent: '极高危' }), el('option', { value: 'medium', textContent: '中危' }), el('option', { value: 'low', textContent: '低危' }));
  const btnKwAdd = el('button', { type: 'button', className: 'btn primary small', textContent: '+ 入库' });
  const kwFilter = el('input', { type: 'text', placeholder: '按词条或分类过滤…' });
  const kwCount = el('span', { className: 'badge', textContent: '0 条' });
  const kwList = el('div', { className: 'seg-list', style: { maxHeight: '220px' } });

  const alertStatusSel = el('select', {}, el('option', { value: '', textContent: '全部状态' }), el('option', { value: 'pending', textContent: '待处置' }), el('option', { value: 'resolved', textContent: '已处置' }), el('option', { value: 'false_positive', textContent: '误报' }));
  const btnRefreshAlerts = el('button', { type: 'button', className: 'btn ghost small', textContent: '查询预警' });
  const alertsList = el('div', { className: 'seg-list', style: { maxHeight: '320px' } });

  let allKeywords = [];

  async function loadPresets() {
    try {
      const data = await ctx.fetchJson('/v1/audio/jev/presets');
      presetBox.textContent = '';
      const defSet = new Set(data.default_monitor_presets || []);
      for (const p of data.presets || []) {
        const chk = el('input', { type: 'checkbox', value: p.id, checked: defSet.has(p.id) });
        presetBox.appendChild(el('label', { className: 'chk', title: p.description ? `${p.description}（${p.id}）` : p.id }, chk, cnLabel(JEV_PRESET_CN, p.id)));
      }
    } catch {}
  }

  function renderKeywordRows() {
    const q = kwFilter.value.trim().toLowerCase();
    const filtered = q
      ? allKeywords.filter((k) => k.word.toLowerCase().includes(q)
        || k.category.toLowerCase().includes(q)
        || cnLabel(CATEGORY_CN, k.category).toLowerCase().includes(q))
      : allKeywords;
    kwCount.textContent = `${filtered.length} / ${allKeywords.length} 条`;
    kwList.textContent = '';
    for (const k of filtered.slice(0, 80)) {
      const del = el('button', {
        type: 'button', className: 'btn ghost small', textContent: '删',
        onclick: async () => {
          try {
            await ctx.fetchJson(`/v1/monitor/keywords/${k.keyword_id}`, { method: 'DELETE' });
            loadKeywords();
          } catch (e) { setBanner(toolsStatus, e.message, true); }
        },
      });
      kwList.appendChild(el('div', { className: 'kw-row' },
        el('span', { textContent: `${k.word} [${cnLabel(CATEGORY_CN, k.category)} / ${cnLabel(SEVERITY_CN, k.severity)}]（${cnLabel(MATCH_MODE_CN, k.match_mode)}）` }),
        del,
      ));
    }
  }

  async function loadKeywords() {
    try {
      const data = await ctx.fetchJson('/v1/monitor/keywords?limit=500');
      allKeywords = data.items || [];
      renderKeywordRows();
    } catch {}
  }

  async function loadAlerts() {
    try {
      const q = alertStatusSel.value ? `?status=${encodeURIComponent(alertStatusSel.value)}&limit=30` : '?limit=30';
      const data = await ctx.fetchJson(`/v1/monitor/alerts${q}`);
      alertsList.textContent = '';
      const items = data.items || [];
      if (!items.length) {
        alertsList.appendChild(el('div', { className: 'placeholder', textContent: '暂无历史预警记录' }));
        return;
      }
      for (const a of items) {
        const audio = a.evidence_url ? el('audio', { controls: true, preload: 'none' }) : null;
        if (audio) ctx.attachAuthAudio(audio, a.evidence_url);
        const mkAck = (label, status) => el('button', {
          type: 'button', className: 'btn secondary small', textContent: label,
          onclick: async () => {
            try {
              await ctx.fetchJson(`/v1/monitor/alerts/${a.alert_id}/ack`, {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ status, operator: 'Demo管理员', note: `工作台操作：${label}` }),
              });
              loadAlerts();
            } catch (e) { setBanner(toolsStatus, e.message, true); }
          },
        });
        const cats = (a.categories || []).map((c) => cnLabel(CATEGORY_CN, c)).join(' / ') || '风险预警';
        alertsList.appendChild(el('div', { className: `alert-item lvl-${a.risk_level || 'medium'}` },
          el('div', { className: 'alert-head' },
            el('strong', { textContent: `[${cnLabel(RISK_LEVEL_CN, a.risk_level || 'medium')} · ${a.risk_score}分] ${cats}` }),
            el('span', { className: 'pill ok', textContent: `${cnLabel(ALERT_STATUS_CN, a.status)} · ${fmtTs(a.created_at)}` }),
          ),
          el('div', { textContent: a.summary || '' }),
          el('div', { className: 'alert-actions' }, audio, mkAck('确认处置', 'resolved'), mkAck('标为误报', 'false_positive')),
        ));
      }
    } catch {}
  }

  btnJev.onclick = async () => {
    const file = jevFile.files?.[0];
    if (!file) { setBanner(jevStatus, '请先上传测试音频', true); return; }
    const presets = [...presetBox.querySelectorAll('input:checked')].map((c) => c.value);
    btnJev.disabled = true;
    setBanner(jevStatus, '正在执行 Jev 研判…');
    try {
      const fd = new FormData();
      fd.append('file', file, file.name);
      if (presets.length) fd.append('presets', JSON.stringify(presets));
      if (customTasks.value.trim()) fd.append('tasks', customTasks.value.trim());
      const res = await ctx.fetchJson('/v1/audio/jev', { method: 'POST', body: fd });
      setBanner(jevStatus, `✅ Jev 研判完成（模型 ${res.model}，耗时 ${res.elapsed_ms ?? '--'}ms）`);
      jevResBox.textContent = '';
      for (const [k, v] of Object.entries(res.results || {})) {
        const desc = v.task === 'noul'
          ? `${cnLabel(JEV_VALUE_CN, v.label)}（命中概率 ${Math.round(Number(v.yes_prob || 0) * 100)}%）`
          : v.task === 'score'
            ? `评分 ${Number(v.score || 0).toFixed(2)} / 5`
            : `${cnLabel(JEV_VALUE_CN, v.label)}（置信度 ${Math.round(Number(v.confidence || 0) * 100)}%）`;
        jevResBox.appendChild(el('div', { className: 'kw-row' }, el('strong', { textContent: cnLabel(JEV_PRESET_CN, k) }), el('span', { textContent: desc })));
      }
    } catch (err) {
      setBanner(jevStatus, `Jev 研判失败：${err.message}`, true);
    } finally {
      btnJev.disabled = false;
    }
  };

  btnScan.onclick = async () => {
    const text = scanIn.value.trim();
    if (!text) return;
    try {
      const res = await ctx.fetchJson('/v1/monitor/keywords/scan', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text, enable_pinyin: true }),
      });
      scanOut.textContent = '';
      for (const h of res.hits || []) {
        scanOut.appendChild(el('span', { className: `hit-pill ${h.severity}`, textContent: `${h.word}（${cnLabel(MATCH_MODE_CN, h.match_type)}）· ${cnLabel(CATEGORY_CN, h.category)}` }));
      }
      if (!res.hits?.length) scanOut.appendChild(el('span', { className: 'muted', textContent: '未命中敏感词' }));
    } catch (e) { setBanner(toolsStatus, e.message, true); }
  };

  btnKwAdd.onclick = async () => {
    const word = kwWord.value.trim();
    if (!word) return;
    try {
      await ctx.fetchJson('/v1/monitor/keywords', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ word, category: kwCat.value.trim() || 'custom', severity: kwSev.value, match_mode: 'both' }),
      });
      kwWord.value = '';
      setBanner(toolsStatus, `✅ 已入库敏感词「${word}」`);
      loadKeywords();
    } catch (e) { setBanner(toolsStatus, e.message, true); }
  };

  kwFilter.oninput = renderKeywordRows;
  alertStatusSel.onchange = loadAlerts;
  btnRefreshAlerts.onclick = loadAlerts;

  root.appendChild(el('div', { className: 'sub-workspace' },
    el('section', { className: 'panel' },
      el('div', { className: 'section-head' }, el('h2', { textContent: '独立 Qwen-Audio-Jev 音频研判（/v1/audio/jev）' })),
      el('label', { className: 'field' }, '上传音频文件', jevFile),
      presetBox,
      el('label', { className: 'field' }, '自定义研判任务 JSON（可选）', customTasks),
      btnJev,
      jevStatus,
      jevResBox,
    ),
    el('section', { className: 'panel' },
      el('div', { className: 'section-head' }, el('h2', { textContent: '敏感词扫描与词库管理（/v1/monitor/keywords）' }), kwCount),
      el('div', { className: 'quick-kw-bar' }, scanIn, btnScan),
      scanOut,
      el('div', { className: 'quick-kw-bar' }, kwWord, kwCat, kwSev, btnKwAdd),
      kwFilter,
      kwList,
      toolsStatus,
      el('hr', { className: 'divider' }),
      el('div', { className: 'section-head' }, el('h2', { textContent: '历史预警回放与闭环处置（/v1/monitor/alerts）' }), el('div', { className: 'actions' }, alertStatusSel, btnRefreshAlerts)),
      alertsList,
    ),
  ));

  return {
    loadInitial: () => Promise.all([loadPresets(), loadKeywords(), loadAlerts()]),
  };
}
