/**
 * Tab 2: Offline / Async Composable Pipeline & Full Risk Analysis (/v1/pipeline/*, /v1/monitor/analyze).
 */

import {
  b64ToBlob,
  cnLabel,
  el,
  fmtTs,
  JOB_STATUS_CN,
  LANG_CN,
  RISK_LEVEL_CN,
  setBanner,
  STAGE_CN,
  TIMING_CN,
} from './helpers.js?v=5';

export function mountPipelineTab(root, ctx) {
  root.textContent = '';
  let pollTimer = null;

  const fileIn = el('input', { type: 'file', accept: 'audio/*,.wav,.mp3,.m4a,.ogg,.flac,.mp4' });
  const urlIn = el('input', { type: 'text', placeholder: '或填音频 URL（audio_address，二选一）' });
  const langSel = el('select', {}, el('option', { value: 'auto', textContent: '自动识别' }), el('option', { value: 'zh', textContent: '中文' }), el('option', { value: 'en', textContent: '英文' }));
  const hotwordsIn = el('input', { type: 'text', placeholder: '可选专有词热词（逗号分隔）' });

  const chkDiar = el('input', { type: 'checkbox', checked: true });
  const chkCorr = el('input', { type: 'checkbox' });
  const chkTrans = el('input', { type: 'checkbox' });
  const dirSel = el('select', {}, el('option', { value: 'auto', textContent: '自动识别（中英互译）' }), el('option', { value: 'zh2en', textContent: '中译英' }), el('option', { value: 'en2zh', textContent: '英译中' }));
  const chkTts = el('input', { type: 'checkbox' });
  const ttsSrcSel = el('select', {}, el('option', { value: 'auto', textContent: '自动（有译文用译文）' }), el('option', { value: 'translated', textContent: '译文' }), el('option', { value: 'asr', textContent: '原文' }));
  const voiceSel = el('select');
  const ttsFmtSel = el('select', {}, el('option', { value: 'wav', textContent: 'WAV 音频' }), el('option', { value: 'mp3', textContent: 'MP3 音频' }));
  const chkProsody = el('input', { type: 'checkbox' });
  const chkMon = el('input', { type: 'checkbox', checked: true });
  const sceneSel = el('select', {}, el('option', { value: 'general', textContent: '通用监管' }), el('option', { value: 'interview', textContent: '民警谈话' }), el('option', { value: 'dorm', textContent: '监舍监控' }), el('option', { value: 'family_call', textContent: '亲情通话' }));
  const chkMonJev = el('input', { type: 'checkbox', checked: true });
  const chkMonLlm = el('input', { type: 'checkbox', checked: true });

  const statusBar = el('div', { className: 'status-line', textContent: '就绪 · 上传录音或填 URL，可任意组合 转写 / 纠错 / 翻译 / 克隆TTS / 风险监测' });
  const timingRow = el('div', { className: 'hit-pills' });
  const resultSummary = el('div', { className: 'card' }, el('div', { className: 'placeholder', textContent: '等待执行结果…' }));
  const ttsAudioBox = el('div', { className: 'audio-box hidden' });
  const segBox = el('div', { className: 'seg-list' }, el('div', { className: 'placeholder', textContent: '分段转写、双语对照与语义纠错对比将显示在这里…' }));
  const jobsBox = el('div', { className: 'seg-list' });

  const btnSync = el('button', { type: 'button', className: 'btn primary', textContent: '同步一站式执行 (/v1/pipeline/offline)' });
  const btnAsync = el('button', { type: 'button', className: 'btn secondary', textContent: '提交异步队列 (/v1/pipeline/jobs)' });
  const btnMonOnly = el('button', { type: 'button', className: 'btn secondary', textContent: '仅离线监测 (/v1/monitor/analyze)' });
  const btnRefreshJobs = el('button', { type: 'button', className: 'btn ghost small', textContent: '刷新任务列表' });

  const leftPanel = el('section', { className: 'panel' },
    el('div', { className: 'section-head' }, el('h2', { textContent: '离线 / 异步可组合流水线配置' })),
    el('div', { className: 'form-grid' },
      el('label', { className: 'field' }, '上传音视频文件', fileIn),
      el('label', { className: 'field' }, '或音频 URL', urlIn),
      el('label', { className: 'field' }, '语种', langSel),
      el('label', { className: 'field' }, '专有热词（可选）', hotwordsIn),
    ),
    el('div', { className: 'config-grid' },
      el('label', { className: 'chk' }, chkDiar, '说话人分离'),
      el('label', { className: 'chk' }, chkCorr, '上下文语义纠错'),
      el('label', { className: 'chk' }, chkTrans, '开启中英互译'),
      el('label', { className: 'field' }, '翻译方向', dirSel),
      el('label', { className: 'chk' }, chkTts, '开启 TTS 合成'),
      el('label', { className: 'field' }, 'TTS 文本来源', ttsSrcSel),
      el('label', { className: 'field' }, '音色库选择', voiceSel),
      el('label', { className: 'field' }, 'TTS 格式', ttsFmtSel),
      el('label', { className: 'chk' }, chkProsody, '自动语气标签'),
      el('label', { className: 'chk' }, chkMon, '开启风险监测'),
      el('label', { className: 'field' }, '监控场景', sceneSel),
      el('label', { className: 'chk' }, chkMonJev, '监测含 Jev 声学'),
      el('label', { className: 'chk' }, chkMonLlm, '监测含 LLM 复核'),
    ),
    el('div', { className: 'actions wrap' }, btnSync, btnAsync, btnMonOnly),
    statusBar,
  );

  const rightPanel = el('section', { className: 'panel' },
    el('div', { className: 'section-head' }, el('h2', { textContent: '执行结果与耗时' }), timingRow),
    resultSummary,
    ttsAudioBox,
    el('div', { className: 'section-head' }, el('h2', { textContent: '分段转写 / 双语 / 纠错详情' })),
    segBox,
    el('div', { className: 'section-head' }, el('h2', { textContent: '异步任务队列（/v1/asr/jobs & /v1/pipeline/jobs）' }), btnRefreshJobs),
    jobsBox,
  );

  root.appendChild(el('div', { className: 'sub-workspace' }, leftPanel, rightPanel));

  function stopPolling() {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  }

  function renderAudioPlayer(urlOrBlobUrl, labelText, filename) {
    ttsAudioBox.textContent = '';
    ttsAudioBox.classList.remove('hidden');
    const audio = el('audio', { controls: true, preload: 'metadata' });
    ctx.attachAuthAudio(audio, urlOrBlobUrl);
    const link = el('a', { className: 'btn secondary small', textContent: '下载音频', download: filename || 'output.wav' });
    if (urlOrBlobUrl.startsWith('blob:')) link.href = urlOrBlobUrl;
    else link.href = ctx.apiUrl(urlOrBlobUrl);
    ttsAudioBox.append(el('span', { className: 'muted', textContent: labelText }), audio, link);
  }

  function renderResult(data, audioUrlOverride = null) {
    timingRow.textContent = '';
    resultSummary.textContent = '';
    ttsAudioBox.classList.add('hidden');
    segBox.textContent = '';

    for (const [k, v] of Object.entries(data.timings_ms || {})) {
      timingRow.appendChild(el('span', { className: 'pill ok', textContent: `${cnLabel(TIMING_CN, k)}: ${v}ms` }));
    }

    const asr = data.asr || { text: data.transcript || '', segments: data.segments || [], duration: data.duration_sec };
    const mon = data.monitor?.enabled ? data.monitor : (data.risk_level ? data : null);
    const tc = data.text_correction;
    const mt = data.translation;

    resultSummary.appendChild(el('div', { className: 'kv-row' },
      el('strong', { textContent: `时长: ${Number(asr.duration || 0).toFixed(1)}s` }),
      tc?.enabled ? el('span', { className: 'pill ok', textContent: `语义纠错: ${tc.corrected_segments} 段${tc.degraded ? '（降级）' : ''}` }) : null,
      data.text_correction_count !== undefined ? el('span', { className: 'pill ok', textContent: `语义纠错: ${data.text_correction_count} 段` }) : null,
      mt?.enabled ? el('span', { className: 'pill ok', textContent: `翻译: ${cnLabel(LANG_CN, mt.source_lang)}→${cnLabel(LANG_CN, mt.target_lang)}` }) : null,
      mon ? el('span', { className: `pill ${mon.risk_level === 'none' || mon.risk_level === 'low' ? 'ok' : 'warn'}`, textContent: `风险: ${cnLabel(RISK_LEVEL_CN, mon.risk_level || 'none')}（${mon.risk_score ?? 0}分）` }) : null,
    ));

    if (mon?.summary) resultSummary.appendChild(el('div', { className: 'muted', textContent: `研判摘要：${mon.summary}` }));
    if (mon?.llm_review?.rationale) resultSummary.appendChild(el('div', { className: 'alert-llm', textContent: `大模型复核：${mon.llm_review.rationale}` }));
    resultSummary.appendChild(el('div', { className: 'text-preview', textContent: asr.text || mt?.translated_text || '（无文本输出）' }));

    if (data.tts?.enabled && data.tts.audio_base64) {
      const mime = data.tts.format === 'mp3' ? 'audio/mpeg' : 'audio/wav';
      const url = ctx.trackBlobUrl(b64ToBlob(data.tts.audio_base64, mime));
      renderAudioPlayer(url, `TTS 合成 (${data.tts.voice}, ${data.tts.audio_bytes}B)`, `tts.${data.tts.format || 'wav'}`);
    } else if (audioUrlOverride) {
      renderAudioPlayer(audioUrlOverride, '异步任务 TTS 输出', 'job_tts.wav');
    }

    const segs = (mt?.enabled && mt.segments?.length) ? mt.segments : (asr.segments || []);
    if (!segs.length) {
      segBox.appendChild(el('div', { className: 'placeholder', textContent: '无分段详情' }));
      return;
    }
    for (const s of segs.slice(0, 120)) {
      segBox.appendChild(el('div', { className: 'seg-item' },
        el('div', { className: 'seg-meta' },
          s.speaker ? el('span', { className: 'utt-spk', textContent: s.speaker }) : null,
          el('span', { className: 'muted', textContent: `${Number(s.start || 0).toFixed(1)}s - ${Number(s.end || 0).toFixed(1)}s` }),
          s.raw_text ? el('span', { className: 'pill warn', textContent: `已纠错 (原:${s.raw_text})` }) : null,
        ),
        el('div', { textContent: s.text || '' }),
        s.translated_text ? el('div', { className: 'utt-trans', textContent: s.translated_text }) : null,
      ));
    }
  }

  function buildCommonForm() {
    const file = fileIn.files?.[0];
    const url = urlIn.value.trim();
    if (!file && !url) throw new Error('请先选择音频文件或输入音频 URL');
    const fd = new FormData();
    if (file) fd.append('file', file, file.name);
    else fd.append('audio_address', url);
    if (langSel.value !== 'auto') fd.append('language', langSel.value);
    fd.append('enable_speaker_diarization', String(chkDiar.checked));
    if (hotwordsIn.value.trim()) fd.append('hotwords', hotwordsIn.value.trim());
    return fd;
  }

  async function runOfflinePipeline(isAsync) {
    try {
      const fd = buildCommonForm();
      fd.append('enable_text_correction', String(chkCorr.checked));
      fd.append('enable_translation', String(chkTrans.checked));
      fd.append('translation_direction', dirSel.value);
      fd.append('enable_tts', String(chkTts.checked));
      fd.append('tts_source', ttsSrcSel.value);
      if (voiceSel.value) fd.append('tts_voice', voiceSel.value);
      fd.append('tts_response_format', ttsFmtSel.value);
      fd.append('tts_auto_prosody', String(chkProsody.checked));
      fd.append('enable_monitor', String(chkMon.checked));
      fd.append('monitor_scene', sceneSel.value);
      fd.append('monitor_enable_jev', String(chkMonJev.checked));
      fd.append('monitor_enable_llm_review', String(chkMonLlm.checked));

      btnSync.disabled = btnAsync.disabled = btnMonOnly.disabled = true;
      setBanner(statusBar, isAsync ? '正在提交异步任务…' : '正在同步执行离线组合流水线，请稍候…');
      const data = await ctx.fetchJson(isAsync ? '/v1/pipeline/jobs' : '/v1/pipeline/offline', { method: 'POST', body: fd });
      if (isAsync) {
        setBanner(statusBar, `✅ 异步任务已提交：${data.job_id}，正在自动轮询进度…`);
        await refreshJobs();
        watchJob(data.job_id);
      } else {
        setBanner(statusBar, `✅ 同步流水线执行完成（总耗时 ${data.timings_ms?.total ?? '--'}ms）`);
        renderResult(data);
      }
    } catch (err) {
      setBanner(statusBar, `执行失败：${err.message}`, true);
    } finally {
      btnSync.disabled = btnAsync.disabled = btnMonOnly.disabled = false;
    }
  }

  async function runMonitorOnly() {
    try {
      const fd = buildCommonForm();
      fd.append('enable_jev', String(chkMonJev.checked));
      fd.append('enable_text_correction', String(chkCorr.checked));
      fd.append('enable_llm_review', String(chkMonLlm.checked));
      fd.append('scene', sceneSel.value);
      btnSync.disabled = btnAsync.disabled = btnMonOnly.disabled = true;
      setBanner(statusBar, '正在执行离线全闭环语音监测 (/v1/monitor/analyze)…');
      const data = await ctx.fetchJson('/v1/monitor/analyze', { method: 'POST', body: fd });
      setBanner(statusBar, `✅ 离线监测完成：${cnLabel(RISK_LEVEL_CN, data.risk_level || 'none')}（${data.risk_score}分）`);
      renderResult(data);
    } catch (err) {
      setBanner(statusBar, `离线监测失败：${err.message}`, true);
    } finally {
      btnSync.disabled = btnAsync.disabled = btnMonOnly.disabled = false;
    }
  }

  function watchJob(jobId) {
    stopPolling();
    pollTimer = setInterval(async () => {
      try {
        const j = await ctx.fetchJson(`/v1/pipeline/jobs/${jobId}`);
        setBanner(statusBar, `任务 ${jobId.slice(0, 10)}… 状态: ${cnLabel(JOB_STATUS_CN, j.status)}（${j.progress_percent ?? 0}% · ${cnLabel(STAGE_CN, j.stage || '')}）`);
        if (j.status === 'completed') {
          stopPolling();
          const audioUrl = j.result?.tts?.enabled ? `/v1/pipeline/jobs/${jobId}/audio` : null;
          if (j.result) renderResult(j.result, audioUrl);
          refreshJobs();
        } else if (j.status === 'failed' || j.status === 'cancelled') {
          stopPolling();
          setBanner(statusBar, `任务 ${jobId} ${cnLabel(JOB_STATUS_CN, j.status)}: ${j.error_message || ''}`, true);
          refreshJobs();
        }
      } catch {
        stopPolling();
      }
    }, 2000);
  }

  async function refreshJobs() {
    try {
      const data = await ctx.fetchJson('/v1/asr/jobs?limit=15');
      jobsBox.textContent = '';
      const jobs = data.jobs || [];
      if (!jobs.length) {
        jobsBox.appendChild(el('div', { className: 'placeholder', textContent: '暂无异步任务记录' }));
        return;
      }
      for (const j of jobs) {
        const viewBtn = el('button', {
          type: 'button', className: 'btn secondary small', textContent: '查看结果',
          disabled: j.status !== 'completed',
          onclick: async () => {
            try {
              const detail = await ctx.fetchJson(`/v1/pipeline/jobs/${j.job_id}`);
              if (detail.result) {
                const audioUrl = detail.result.tts?.enabled ? `/v1/pipeline/jobs/${j.job_id}/audio` : null;
                renderResult(detail.result, audioUrl);
              }
            } catch (e) { setBanner(statusBar, e.message, true); }
          },
        });
        const delBtn = el('button', {
          type: 'button', className: 'btn ghost small', textContent: '删除',
          onclick: async () => {
            await ctx.fetchJson(`/v1/pipeline/jobs/${j.job_id}`, { method: 'DELETE' });
            refreshJobs();
          },
        });
        jobsBox.appendChild(el('div', { className: 'job-row' },
          el('div', {},
            el('strong', { textContent: `${j.job_id.slice(0, 14)} ` }),
            el('span', { className: `pill ${j.status === 'completed' ? 'ok' : j.status === 'failed' ? 'warn' : ''}`, textContent: `${cnLabel(JOB_STATUS_CN, j.status)} ${j.progress_percent ?? 0}%` }),
            el('div', { className: 'muted', textContent: `${j.filename || '网络地址'} · ${fmtTs(j.created_at)}` }),
          ),
          el('div', { className: 'actions' }, viewBtn, delBtn),
        ));
      }
    } catch {}
  }

  btnSync.onclick = () => runOfflinePipeline(false);
  btnAsync.onclick = () => runOfflinePipeline(true);
  btnMonOnly.onclick = runMonitorOnly;
  btnRefreshJobs.onclick = refreshJobs;

  return {
    refreshVoices: () => ctx.loadVoices(voiceSel),
    refreshJobs,
    cleanup: stopPolling,
  };
}
