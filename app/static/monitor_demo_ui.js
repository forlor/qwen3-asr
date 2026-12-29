/**
 * DOM rendering & dashboard presentation for the Real-Time Intelligent Audio Monitor Demo.
 * Strictly XSS-safe: builds all nodes via textContent and createElement only.
 */

import {
  ANOMALY_CN,
  CATEGORY_CN,
  EMOTION_CN,
  RISK_LEVEL_CN,
  SCENE_ACOUSTIC_CN,
  TRIGGER_CN,
  cnLabel,
} from './helpers.js?v=5';

const $ = (id) => document.getElementById(id);

export function fmtSec(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return h > 0
    ? `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`
    : `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

export function setStatus(msg, isErr = false) {
  const el = $('statusLine');
  el.textContent = msg;
  el.classList.toggle('error', isErr);
}

export function setConnDot(state) {
  $('connDot').className = 'brand-dot' + (state ? ` ${state}` : '');
}

function setPlaceholder(container, text) {
  container.textContent = '';
  const div = document.createElement('div');
  div.className = 'placeholder';
  div.textContent = text;
  container.appendChild(div);
}

export class MonitorDashboardUI {
  constructor({ apiUrl, authHeaders, hasApiKey }) {
    this.apiUrl = apiUrl;
    this.authHeaders = authHeaders;
    this.hasApiKey = hasApiKey;
    this.utterances = new Map();
    this.seenHits = new Set();
    this.hitWords = new Set();
    this.blobUrls = [];
    this.hitTotal = 0;
    this.alertTotal = 0;
    this.liveSpeakerStatus = null;
  }

  revokeBlobUrls() {
    while (this.blobUrls.length) URL.revokeObjectURL(this.blobUrls.pop());
  }

  reset() {
    this.revokeBlobUrls();
    this.utterances.clear();
    this.seenHits.clear();
    this.hitWords.clear();
    this.hitTotal = 0;
    this.alertTotal = 0;
    this.liveSpeakerStatus = null;
    $('hitCountBadge').textContent = '命中敏感词: 0';
    $('alertCountBadge').textContent = '预警: 0';
    $('hitPills').textContent = '';
    setPlaceholder($('transcriptBox'), '实时识别文本将按发言逐句呈现，命中敏感词会即时标红高亮…');
    setPlaceholder($('alertsList'), '等待实时风险预警…');
    this.updateRiskBanner('none', 0, '会话已初始化，等待音频输入…', 'calm');
    for (const row of $('jevBars').querySelectorAll('.jev-row')) {
      row.querySelector('.bar-fill').style.width = '0%';
      row.querySelector('.jev-val').textContent = '0%';
    }
    if ($('mQual')) $('mQual').textContent = '-- / 5';
    if ($('jevSceneBadge')) $('jevSceneBadge').textContent = '声学场景: --';
  }

  drawWave(data, isLive) {
    const canvas = $('waveCanvas');
    const ctx = canvas.getContext('2d');
    const { width, height } = canvas;
    ctx.fillStyle = '#0a101d';
    ctx.fillRect(0, 0, width, height);
    ctx.lineWidth = 2;
    ctx.strokeStyle = isLive ? '#38bdf8' : '#334155';
    ctx.beginPath();
    const slice = width / data.length;
    for (let i = 0; i < data.length; i++) {
      const y = (data[i] / 128.0) * (height / 2);
      if (i === 0) ctx.moveTo(0, y);
      else ctx.lineTo(i * slice, y);
    }
    ctx.stroke();
  }

  _ensureUtterance(uttIdx) {
    if (!this.utterances.has(uttIdx)) {
      const box = $('transcriptBox');
      if (box.querySelector('.placeholder')) box.textContent = '';
      const el = document.createElement('div');
      el.className = 'utt-line';
      box.appendChild(el);
      this.utterances.set(uttIdx, { text: '', speaker: '', trans: '', transFinal: false, el });
    }
    return this.utterances.get(uttIdx);
  }

  _renderUtterance(uttIdx) {
    const entry = this.utterances.get(uttIdx);
    if (!entry) return;
    const line = entry.el;
    line.textContent = '';
    if (entry.speaker) {
      const spk = document.createElement('span');
      spk.className = 'utt-spk';
      spk.textContent = entry.speaker;
      line.appendChild(spk);
    }
    const text = entry.text;
    const words = [...this.hitWords].filter(Boolean).sort((a, b) => b.length - a.length);
    if (!words.length) {
      line.appendChild(document.createTextNode(text));
    } else {
      const re = new RegExp(`(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})`, 'gi');
      let last = 0;
      for (const m of text.matchAll(re)) {
        if (m.index > last) line.appendChild(document.createTextNode(text.slice(last, m.index)));
        const mark = document.createElement('mark');
        mark.className = 'kw-hit';
        mark.textContent = m[0];
        line.appendChild(mark);
        last = m.index + m[0].length;
      }
      if (last < text.length) line.appendChild(document.createTextNode(text.slice(last)));
    }
    if (entry.corrected) {
      const tag = document.createElement('span');
      tag.className = 'muted';
      tag.textContent = ' [已纠错]';
      if (entry.rawText) tag.title = `原转写：${entry.rawText}`;
      line.appendChild(tag);
    }
    if (entry.trans) {
      const tr = document.createElement('div');
      tr.className = 'utt-trans';
      tr.textContent = entry.transFinal ? entry.trans : `${entry.trans} …`;
      line.appendChild(tr);
    }
  }

  setTranslation(uttIdx, text, isFinal) {
    const u = this._ensureUtterance(uttIdx);
    u.trans = text || '';
    u.transFinal = Boolean(isFinal);
    this._renderUtterance(uttIdx);
    $('transcriptBox').scrollTop = $('transcriptBox').scrollHeight;
  }

  applyCorrectedText(uttIdx, text, rawText) {
    const u = this._ensureUtterance(uttIdx);
    u.text = text || '';
    u.corrected = true;
    u.rawText = rawText || '';
    this._renderUtterance(uttIdx);
  }

  setSpeaker(uttIdx, speaker) {
    this._ensureUtterance(uttIdx).speaker = speaker;
    this._renderUtterance(uttIdx);
  }

  appendDelta(uttIdx, delta) {
    const u = this._ensureUtterance(uttIdx);
    u.text += delta;
    this._renderUtterance(uttIdx);
    $('transcriptBox').scrollTop = $('transcriptBox').scrollHeight;
  }

  addSensitiveHits(uttIdx, hits) {
    for (const h of hits || []) {
      const key = `${uttIdx}:${h.word}:${h.start_pos}`;
      if (this.seenHits.has(key)) continue;
      this.seenHits.add(key);
      this.hitTotal += 1;
      this.hitWords.add(h.matched_text || h.word);
      const pill = document.createElement('span');
      pill.className = `hit-pill ${h.severity || ''}`;
      pill.textContent = `${h.word}${h.match_type === 'pinyin' ? '（同音）' : ''} · ${cnLabel(CATEGORY_CN, h.category)}`;
      $('hitPills').appendChild(pill);
    }
    $('hitCountBadge').textContent = `命中敏感词: ${this.hitTotal}`;
    if (this.utterances.has(uttIdx)) this._renderUtterance(uttIdx);
  }

  updateRiskBanner(level, score, metaText, emotion) {
    $('riskBanner').className = `risk-banner level-${level || 'none'}`;
    $('riskLevelText').textContent = cnLabel(RISK_LEVEL_CN, level || 'none');
    $('riskScoreNum').textContent = Number(score || 0).toFixed(1);
    if (metaText) $('riskMeta').textContent = metaText;
    if (emotion) $('emotionValue').textContent = cnLabel(EMOTION_CN, emotion);
  }

  updateJevAndAcoustics(ev) {
    const jr = ev.jev_results || {};
    const trig = cnLabel(TRIGGER_CN, ev.trigger || 'window');
    $('jevWindowMeta').textContent = `${trig} · ${ev.start_sec ?? 0}s - ${ev.end_sec ?? 0}s${ev.jev_degraded ? '（Jev降级）' : ''}`;
    if ($('jevSceneBadge') && jr.acoustic_scene?.label) {
      const lbl = cnLabel(SCENE_ACOUSTIC_CN, jr.acoustic_scene.label);
      const confPct = Math.round(Number(jr.acoustic_scene.confidence || 0) * 100);
      $('jevSceneBadge').textContent = `声学场景: ${lbl} ${confPct}%`;
    }
    for (const row of $('jevBars').querySelectorAll('.jev-row')) {
      const item = jr[row.dataset.key];
      const prob = item ? Number(item.yes_prob || 0) : 0;
      const pct = Math.round(prob * 100);
      const fill = row.querySelector('.bar-fill');
      fill.style.width = `${pct}%`;
      fill.className = 'bar-fill' + (prob >= 0.65 ? ' hot' : prob >= 0.35 ? ' mid' : '');
      row.querySelector('.jev-val').textContent = `${pct}%`;
    }
    const ac = ev.acoustic_features || {};
    const rmsDelta = (ac.relative_rms_delta_db !== undefined && ac.relative_rms_delta_db !== null)
      ? ` (${ac.relative_rms_delta_db >= 0 ? '+' : ''}${ac.relative_rms_delta_db})`
      : '';
    $('mRms').textContent = ac.rms_db !== undefined ? `${ac.rms_db} dB${rmsDelta}` : '-- dB';
    $('mPeak').textContent = ac.peak_db !== undefined ? `${ac.peak_db} dB` : '-- dB';
    $('mSpike').textContent = ac.loudness_spike_db !== undefined ? `+${ac.loudness_spike_db} dB` : '-- dB';
    $('mSil').textContent = ac.silence_ratio !== undefined ? `${Math.round(ac.silence_ratio * 100)}%` : '--%';
    if ($('mQual')) {
      $('mQual').textContent = jr.audio_quality?.score !== undefined
        ? `${Number(jr.audio_quality.score).toFixed(1)} / 5`
        : '-- / 5';
    }
    const anoms = (ac.anomalies || []).map((a) => cnLabel(ANOMALY_CN, a));
    if (ac.transient_impact_detected) anoms.push('撞击瞬态');
    if (ac.mic_blow_detected) anoms.push('低频吹麦风噪');
    if (ac.low_clarity_audio) anoms.push('低清晰度抗误报已启用');
    $('mAnom').textContent = anoms.length ? anoms.join('、') : '无';
    this.updateRiskBanner(ev.risk_level, ev.risk_score, `最近研判窗口 ${ev.start_sec}s-${ev.end_sec}s`, jr.emotion_state?.label);
  }

  addAlertCard(alert) {
    this.alertTotal += 1;
    $('alertCountBadge').textContent = `预警: ${this.alertTotal}`;
    const list = $('alertsList');
    if (list.querySelector('.placeholder')) list.textContent = '';

    const item = document.createElement('div');
    item.className = `alert-item lvl-${alert.risk_level || 'medium'}`;
    const head = document.createElement('div');
    head.className = 'alert-head';
    const title = document.createElement('span');
    title.className = 'alert-title';
    const cats = (alert.categories || []).map((c) => cnLabel(CATEGORY_CN, c)).join(' / ') || '风险预警';
    title.textContent = `[${cnLabel(RISK_LEVEL_CN, alert.risk_level || 'medium')} · ${alert.risk_score}分] ${cats}`;
    const ts = document.createElement('span');
    ts.className = 'muted';
    ts.textContent = `${alert.start_sec ?? 0}s - ${alert.end_sec ?? 0}s`;
    head.append(title, ts);

    const summary = document.createElement('div');
    summary.textContent = alert.summary || '';
    item.append(head, summary);

    if (alert.llm_review?.rationale) {
      const llm = document.createElement('div');
      llm.className = 'alert-llm';
      llm.textContent = `大模型复核：${alert.llm_review.rationale}`;
      item.appendChild(llm);
    }

    const actions = document.createElement('div');
    actions.className = 'alert-actions';
    if (alert.evidence_url) {
      const audio = document.createElement('audio');
      audio.controls = true;
      audio.preload = 'none';
      const evUrl = this.apiUrl(alert.evidence_url);
      if (this.hasApiKey()) {
        fetch(evUrl, { headers: this.authHeaders() })
          .then((r) => (r.ok ? r.blob() : null))
          .then((b) => {
            if (!b) return;
            const url = URL.createObjectURL(b);
            this.blobUrls.push(url);
            audio.src = url;
          })
          .catch(() => {});
      } else {
        audio.src = evUrl;
      }
      actions.appendChild(audio);
    }

    const ackTag = document.createElement('span');
    ackTag.className = 'ack-tag';
    const makeAckBtn = (label, statusVal) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn secondary small';
      btn.textContent = label;
      btn.onclick = async () => {
        try {
          const resp = await fetch(this.apiUrl(`/v1/monitor/alerts/${alert.alert_id}/ack`), {
            method: 'POST',
            headers: this.authHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({ status: statusVal, operator: 'Demo值守员', note: `页面标记为 ${label}` }),
          });
          ackTag.textContent = resp.ok ? `已处置: ${label}` : `处置失败 (${resp.status})`;
        } catch (err) {
          setStatus(`处置请求失败：${err.message}`, true);
        }
      };
      return btn;
    };
    actions.append(makeAckBtn('确认处置', 'resolved'), makeAckBtn('标为误报', 'false_positive'), ackTag);
    item.appendChild(actions);
    list.prepend(item);
    this.updateRiskBanner(alert.risk_level, alert.risk_score, alert.summary);
  }

  setSpeakerDiarizationStatus(ready, { available = false, live = false } = {}) {
    if (live) this.liveSpeakerStatus = Boolean(ready);
    const badge = $('spkStatusBadge');
    if (!badge) return;
    if (ready) {
      badge.textContent = '说话人分离: 就绪';
      badge.className = 'badge ok';
      badge.title = 'Nemotron 实时说话人分离已就绪，句末自动回填说话人标签';
    } else if (available) {
      badge.textContent = '说话人分离: 待加载';
      badge.className = 'badge';
      badge.title = '首次开启实时监测时自动加载 Nemotron 说话人模型';
    } else {
      badge.textContent = '说话人分离: 未加载';
      badge.className = 'badge warn';
      badge.title = '服务端未加载 Nemotron 说话人分离模型，实时转写将不标注说话人';
    }
  }

  updateStatusPills(st) {
    $('pillAsr').textContent = `ASR: ${st.loaded_models?.length ? '就绪' : '未就绪'}`;
    $('pillAsr').className = `pill ${st.loaded_models?.length ? 'ok' : 'warn'}`;
    $('pillJev').textContent = `Jev: ${st.jev_ready ? '就绪' : '未启用'}`;
    $('pillJev').className = `pill ${st.jev_ready ? 'ok' : 'warn'}`;
    if ($('pillTts')) {
      $('pillTts').textContent = `TTS: ${st.tts_ready ? '就绪' : '未启用'}`;
      $('pillTts').className = `pill ${st.tts_ready ? 'ok' : 'warn'}`;
    }
    $('pillLlm').textContent = `LLM: ${st.translation_configured ? st.translation_model : '未配置'}`;
    $('pillLlm').className = `pill ${st.translation_configured ? 'ok' : 'warn'}`;
    if ($('pillVoices')) {
      $('pillVoices').textContent = `音色: ${st.voices_count ?? 0} 个`;
      $('pillVoices').className = 'pill ok';
    }
    $('pillKw').textContent = `词库: ${st.monitor_keywords_count ?? 0} 条`;
    $('pillKw').className = 'pill ok';
    if (this.liveSpeakerStatus === null && st.speaker_diarization_ready !== undefined) {
      this.setSpeakerDiarizationStatus(Boolean(st.speaker_diarization_ready), {
        available: Boolean(st.speaker_diarization_available),
      });
    }
  }
}
