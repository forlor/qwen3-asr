/**
 * Tab 3 (TTS & Zero-Shot Clone) & Tab 4 (Voice Library + Dual-Speaker Extraction).
 */

import { cnLabel, el, EXTRACT_STATUS_CN, fmtTs, ROLE_CN, setBanner } from './helpers.js?v=5';

export function mountTtsTab(root, ctx) {
  root.textContent = '';

  const voiceSel = el('select');
  const spText = el('textarea', { rows: 4, value: '请大家遵守监规纪律，有困难随时向管教民警反映。' });
  const spInstruct = el('input', { type: 'text', placeholder: '可选提示词（留空保持原声语气，如：用四川话说 / 语气严肃）' });
  const spSpeed = el('input', { type: 'number', min: '0.5', max: '2.0', step: '0.1', value: '1.0' });
  const spFmt = el('select', {}, el('option', { value: 'wav', textContent: 'WAV 音频' }), el('option', { value: 'mp3', textContent: 'MP3 音频' }));
  const spProsody = el('input', { type: 'checkbox' });
  const spStatus = el('div', { className: 'status-line', textContent: '就绪 · 选择已入库音色直接合成' });
  const spAudioBox = el('div', { className: 'audio-box hidden' });
  const btnSpeech = el('button', { type: 'button', className: 'btn primary', textContent: '合成语音 (/v1/audio/speech)' });

  const clFile = el('input', { type: 'file', accept: 'audio/*,.wav,.mp3,.m4a,.flac' });
  const clPrompt = el('input', { type: 'text', placeholder: '可选参考音频文本（留空自动调用 R2T2 识别）' });
  const clText = el('textarea', { rows: 4, value: '报告警官，刚才测试的零样本音色克隆效果非常自然。' });
  const clInstruct = el('input', { type: 'text', placeholder: '可选控制提示词（留空保持原声零样本语气）' });
  const clSpeed = el('input', { type: 'number', min: '0.5', max: '2.0', step: '0.1', value: '1.0' });
  const clFmt = el('select', {}, el('option', { value: 'wav', textContent: 'WAV 音频' }), el('option', { value: 'mp3', textContent: 'MP3 音频' }));
  const clProsody = el('input', { type: 'checkbox' });
  const clStatus = el('div', { className: 'status-line', textContent: '就绪 · 上传 3~10 秒单人参考音直接零样本克隆' });
  const clAudioBox = el('div', { className: 'audio-box hidden' });
  const btnClone = el('button', { type: 'button', className: 'btn primary', textContent: '即时克隆合成 (/v1/tts/clone)' });

  function showAudio(box, blob, fmt, label) {
    box.textContent = '';
    box.classList.remove('hidden');
    const url = ctx.trackBlobUrl(blob);
    const audio = el('audio', { controls: true, src: url });
    const dl = el('a', { className: 'btn secondary small', href: url, download: `tts_${Date.now()}.${fmt}`, textContent: '下载' });
    box.append(el('span', { className: 'muted', textContent: label }), audio, dl);
  }

  btnSpeech.onclick = async () => {
    const input = spText.value.trim();
    if (!input) return;
    btnSpeech.disabled = true;
    setBanner(spStatus, '正在调用 Fun-CosyVoice3 合成语音…');
    const t0 = performance.now();
    try {
      const body = {
        model: 'fun-cosyvoice3',
        input,
        instruct: spInstruct.value.trim(),
        speed: Number(spSpeed.value) || 1.0,
        auto_prosody: spProsody.checked,
        response_format: spFmt.value,
      };
      if (voiceSel.value) body.voice = voiceSel.value;
      const { blob, headers } = await ctx.fetchBlob('/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const ms = Math.round(performance.now() - t0);
      setBanner(spStatus, `✅ 合成完成（耗时 ${ms}ms，音色 ${headers.get('X-Voice-ID') || '默认'}）`);
      showAudio(spAudioBox, blob, spFmt.value, `${Math.round(blob.size / 1024)}KB`);
    } catch (err) {
      setBanner(spStatus, `合成失败：${err.message}`, true);
    } finally {
      btnSpeech.disabled = false;
    }
  };

  btnClone.onclick = async () => {
    const file = clFile.files?.[0];
    const text = clText.value.trim();
    if (!file || !text) { setBanner(clStatus, '请选择参考音频并填写合成文本', true); return; }
    btnClone.disabled = true;
    setBanner(clStatus, '正在执行零样本音色克隆合成…');
    const t0 = performance.now();
    try {
      const fd = new FormData();
      fd.append('text', text);
      fd.append('prompt_audio', file, file.name);
      if (clPrompt.value.trim()) fd.append('prompt_text', clPrompt.value.trim());
      fd.append('instruct', clInstruct.value.trim());
      fd.append('speed', String(Number(clSpeed.value) || 1.0));
      fd.append('auto_prosody', String(clProsody.checked));
      fd.append('response_format', clFmt.value);
      const { blob } = await ctx.fetchBlob('/v1/tts/clone', { method: 'POST', body: fd });
      const ms = Math.round(performance.now() - t0);
      setBanner(clStatus, `✅ 克隆合成完成（耗时 ${ms}ms）`);
      showAudio(clAudioBox, blob, clFmt.value, `${Math.round(blob.size / 1024)}KB`);
    } catch (err) {
      setBanner(clStatus, `克隆失败：${err.message}`, true);
    } finally {
      btnClone.disabled = false;
    }
  };

  root.appendChild(el('div', { className: 'sub-workspace' },
    el('section', { className: 'panel' },
      el('div', { className: 'section-head' }, el('h2', { textContent: '音色库合成（/v1/audio/speech）' })),
      el('div', { className: 'form-grid' },
        el('label', { className: 'field' }, '选择音色', voiceSel),
        el('label', { className: 'field' }, '格式', spFmt),
        el('label', { className: 'field' }, '语速', spSpeed),
        el('label', { className: 'chk' }, spProsody, '自动添加呼吸/叹气微动作标签'),
      ),
      el('label', { className: 'field' }, '待合成文本', spText),
      el('label', { className: 'field' }, '情感/方言提示词（可选）', spInstruct),
      btnSpeech,
      spStatus,
      spAudioBox,
    ),
    el('section', { className: 'panel' },
      el('div', { className: 'section-head' }, el('h2', { textContent: '一次性零样本克隆（/v1/tts/clone）' })),
      el('div', { className: 'form-grid' },
        el('label', { className: 'field' }, '上传 3~10s 参考音频', clFile),
        el('label', { className: 'field' }, '格式', clFmt),
        el('label', { className: 'field' }, '语速', clSpeed),
        el('label', { className: 'chk' }, clProsody, '自动添加呼吸/叹气微动作标签'),
      ),
      el('label', { className: 'field' }, '参考音频文本（可选）', clPrompt),
      el('label', { className: 'field' }, '目标合成文本', clText),
      el('label', { className: 'field' }, '情感/风格控制提示词（可选）', clInstruct),
      btnClone,
      clStatus,
      clAudioBox,
    ),
  ));

  return { refreshVoices: () => ctx.loadVoices(voiceSel) };
}

export function mountVoicesTab(root, ctx, { onVoicesChanged }) {
  root.textContent = '';

  const extFile = el('input', { type: 'file', accept: 'audio/*,.wav,.mp3,.m4a,.flac' });
  const extHint = el('input', { type: 'text', placeholder: '可选谈话场景提示（辅助大模型区分民警与在押人员）' });
  const extAutoRole = el('select', {}, el('option', { value: '', textContent: '仅提取候选（人工试听确认）' }), el('option', { value: 'inmate', textContent: '高置信度自动入库：在押人员' }), el('option', { value: 'officer', textContent: '高置信度自动入库：民警' }));
  const extName = el('input', { type: 'text', placeholder: '自动入库时的音色名称（可选）' });
  const btnExtract = el('button', { type: 'button', className: 'btn primary', textContent: '提取双人谈话音色 (/v1/voices/extract)' });
  const extStatus = el('div', { className: 'status-line', textContent: '就绪 · 支持单声道混音或双声道民警/罪犯谈话录音自动角色识别与独白切片' });
  const candBox = el('div', { className: 'seg-list' });

  const regFile = el('input', { type: 'file', accept: 'audio/*,.wav,.mp3,.m4a,.flac' });
  const regName = el('input', { type: 'text', placeholder: '音色名称（必填）' });
  const regRole = el('select', {}, el('option', { value: 'inmate', textContent: '在押人员' }), el('option', { value: 'officer', textContent: '民警' }), el('option', { value: 'custom', textContent: '自定义' }));
  const regPrompt = el('input', { type: 'text', placeholder: '可选参考文本（留空自动识别）' });
  const btnReg = el('button', { type: 'button', className: 'btn secondary', textContent: '注册单人音色 (/v1/voices)' });

  const listStatus = el('div', { className: 'status-line', textContent: '支持修正参考文本（提高零样本清晰度）或一键净化旧音频底噪' });
  const listBox = el('div', { className: 'seg-list' });
  const btnRefresh = el('button', { type: 'button', className: 'btn ghost small', textContent: '刷新列表' });

  async function loadList() {
    try {
      const data = await ctx.fetchJson('/v1/voices?limit=100');
      listBox.textContent = '';
      const voices = data.voices || [];
      if (!voices.length) {
        listBox.appendChild(el('div', { className: 'placeholder', textContent: '音色库暂无注册音色' }));
        return;
      }
      for (const v of voices) {
        const audio = el('audio', { controls: true, preload: 'none' });
        const cacheTag = Math.floor(v.updated_at || Date.now());
        ctx.attachAuthAudio(audio, `/v1/voices/${v.voice_id}/sample?t=${cacheTag}`);
        const cleaned = Boolean(v.metadata?.audio_cleaned);
        const promptInput = el('input', {
          type: 'text',
          value: v.prompt_text || '',
          placeholder: '参考音频文本（与录音逐字一致可显著减少杂音）',
        });
        const savePromptBtn = el('button', {
          type: 'button', className: 'btn secondary small', textContent: '保存文本',
          onclick: async () => {
            savePromptBtn.disabled = true;
            try {
              await ctx.fetchJson(`/v1/voices/${v.voice_id}`, {
                method: 'PATCH',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt_text: promptInput.value.trim() }),
              });
              setBanner(listStatus, `✅ 已更新「${v.name}」的参考文本`);
              await loadList();
              onVoicesChanged?.();
            } catch (e) {
              setBanner(listStatus, `保存失败：${e.message}`, true);
              savePromptBtn.disabled = false;
            }
          },
        });
        const cleanBtn = el('button', {
          type: 'button',
          className: 'btn secondary small',
          textContent: cleaned ? '已净化' : '净化参考音',
          disabled: cleaned,
          onclick: async () => {
            cleanBtn.disabled = true;
            try {
              await ctx.fetchJson(`/v1/voices/${v.voice_id}`, {
                method: 'PATCH',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ clean_audio: true }),
              });
              setBanner(listStatus, `✅ 已净化「${v.name}」参考音频（去嗡声+降噪+归一化）`);
              await loadList();
              onVoicesChanged?.();
            } catch (e) {
              setBanner(listStatus, `净化失败：${e.message}`, true);
              cleanBtn.disabled = false;
            }
          },
        });
        const delBtn = el('button', {
          type: 'button', className: 'btn ghost small', textContent: '删除',
          onclick: async () => {
            await ctx.fetchJson(`/v1/voices/${v.voice_id}`, { method: 'DELETE' });
            await loadList();
            onVoicesChanged?.();
          },
        });
        listBox.appendChild(el('div', { className: 'voice-card' },
          el('div', { className: 'kv-row' },
            el('strong', { textContent: `${v.name} ` }),
            el('span', { className: 'pill ok', textContent: cnLabel(ROLE_CN, v.role || 'custom') }),
            cleaned ? el('span', { className: 'pill ok', textContent: '已净化' }) : null,
            el('span', { className: 'muted', textContent: `${v.voice_id.slice(0, 10)} · ${fmtTs(v.created_at)}` }),
          ),
          el('div', { className: 'quick-kw-bar' }, promptInput, savePromptBtn),
          el('div', { className: 'alert-actions' }, audio, cleanBtn, delBtn),
        ));
      }
    } catch {}
  }

  btnExtract.onclick = async () => {
    const file = extFile.files?.[0];
    if (!file) { setBanner(extStatus, '请先上传谈话录音文件', true); return; }
    btnExtract.disabled = true;
    setBanner(extStatus, '正在执行 Nemotron 说话人分离 + 大模型角色识别…');
    try {
      const fd = new FormData();
      fd.append('file', file, file.name);
      if (extAutoRole.value) fd.append('auto_register_role', extAutoRole.value);
      if (extName.value.trim()) fd.append('register_name', extName.value.trim());
      if (extHint.value.trim()) fd.append('context_hint', extHint.value.trim());
      const res = await ctx.fetchJson('/v1/voices/extract', { method: 'POST', body: fd });
      setBanner(extStatus, `✅ 提取完成：状态 ${cnLabel(EXTRACT_STATUS_CN, res.status)}，共发现 ${(res.candidates || []).length} 位候选说话人`);
      candBox.textContent = '';
      for (const c of res.candidates || []) {
        const role = c.role || c.predicted_role || 'unknown';
        const roleLabel = cnLabel(ROLE_CN, role);
        const conf = c.confidence ?? c.role_confidence ?? 0;
        const dur = c.duration_sec ?? c.monologue_sec ?? 0;
        const reason = c.reason || c.role_reason || '';
        const excerpt = c.prompt_text || c.text_excerpt || '';
        const audio = el('audio', { controls: true, preload: 'none' });
        ctx.attachAuthAudio(audio, `/v1/voices/extract/${res.extract_id}/candidates/${encodeURIComponent(c.speaker_label)}/sample`);
        const nameInput = el('input', { type: 'text', value: `${roleLabel}_${c.speaker_label}`, style: { width: '140px' } });
        const rolePick = el('select', {}, el('option', { value: 'inmate', textContent: '在押人员' }), el('option', { value: 'officer', textContent: '民警' }), el('option', { value: 'custom', textContent: '自定义' }));
        if (['inmate', 'officer'].includes(role)) rolePick.value = role;
        const confirmBtn = el('button', {
          type: 'button', className: 'btn primary small', textContent: '确认入库',
          onclick: async () => {
            confirmBtn.disabled = true;
            try {
              await ctx.fetchJson(`/v1/voices/extract/${res.extract_id}/confirm`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ speaker_label: c.speaker_label, name: nameInput.value.trim() || c.speaker_label, role: rolePick.value }),
              });
              confirmBtn.textContent = '已入库';
              await loadList();
              onVoicesChanged?.();
            } catch (e) {
              setBanner(extStatus, e.message, true);
              confirmBtn.disabled = false;
            }
          },
        });
        candBox.appendChild(el('div', { className: 'voice-card' },
          el('div', { className: 'kv-row' },
            el('strong', { textContent: `${c.speaker_label} → ${roleLabel}` }),
            el('span', { className: 'pill ok', textContent: `置信度 ${Math.round(Number(conf) * 100)}%` }),
            el('span', { className: 'muted', textContent: `纯净独白 ${Number(dur).toFixed(1)}s` }),
          ),
          reason ? el('div', { className: 'muted', textContent: reason }) : null,
          excerpt ? el('div', { className: 'muted', textContent: `示例文本：${excerpt}` }) : null,
          el('div', { className: 'alert-actions' }, audio, nameInput, rolePick, confirmBtn),
        ));
      }
      if (res.auto_registered_voice_id || res.registered_voice) {
        await loadList();
        onVoicesChanged?.();
      }
    } catch (err) {
      setBanner(extStatus, `提取失败：${err.message}`, true);
    } finally {
      btnExtract.disabled = false;
    }
  };

  btnReg.onclick = async () => {
    const file = regFile.files?.[0];
    const name = regName.value.trim();
    if (!file || !name) { setBanner(extStatus, '单人入库需选择音频并填写名称', true); return; }
    btnReg.disabled = true;
    try {
      const fd = new FormData();
      fd.append('file', file, file.name);
      fd.append('name', name);
      fd.append('role', regRole.value);
      if (regPrompt.value.trim()) fd.append('prompt_text', regPrompt.value.trim());
      await ctx.fetchJson('/v1/voices', { method: 'POST', body: fd });
      regName.value = '';
      setBanner(extStatus, `✅ 音色「${name}」已入库`);
      await loadList();
      onVoicesChanged?.();
    } catch (err) {
      setBanner(extStatus, `注册失败：${err.message}`, true);
    } finally {
      btnReg.disabled = false;
    }
  };

  btnRefresh.onclick = loadList;
  root.appendChild(el('div', { className: 'sub-workspace' },
    el('section', { className: 'panel' },
      el('div', { className: 'section-head' }, el('h2', { textContent: '双人谈话角色音色自动提取（/v1/voices/extract）' })),
      el('div', { className: 'form-grid' },
        el('label', { className: 'field' }, '上传谈话录音', extFile),
        el('label', { className: 'field' }, '自动入库策略', extAutoRole),
        el('label', { className: 'field' }, '场景提示', extHint),
        el('label', { className: 'field' }, '自动入库名称（可选）', extName),
      ),
      btnExtract,
      extStatus,
      candBox,
      el('hr', { className: 'divider' }),
      el('div', { className: 'section-head' }, el('h2', { textContent: '单人参考音快速注册（POST /v1/voices）' })),
      el('div', { className: 'form-grid' },
        el('label', { className: 'field' }, '3~15s 清晰音频', regFile),
        el('label', { className: 'field' }, '音色名称', regName),
        el('label', { className: 'field' }, '角色标签', regRole),
        el('label', { className: 'field' }, '参考文本（可选）', regPrompt),
      ),
      btnReg,
    ),
    el('section', { className: 'panel' },
      el('div', { className: 'section-head' }, el('h2', { textContent: '已入库音色试听与管理（GET/PATCH/DELETE /v1/voices）' }), btnRefresh),
      listStatus,
      listBox,
    ),
  ));

  return { loadList };
}
