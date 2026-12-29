import { FileRealtimeStreamer, MicStreamer } from './audio-streamer.js?v=5';
import { createApiContext } from './helpers.js?v=5';
import { mountPipelineTab } from './pipeline.js?v=5';
import { mountToolsTab, mountTranslateTab } from './tools.js?v=5';
import { mountTtsTab, mountVoicesTab } from './tts-voices.js?v=5';
import { MonitorDashboardUI, fmtSec, setConnDot, setStatus } from './ui.js?v=5';

const $ = (id) => document.getElementById(id);
const BASE = location.pathname.replace(/\/monitor-demo\/?$/, '');
const ctx = createApiContext({ base: BASE, getApiKey: () => $('cfgApiKey').value.trim() });
const { apiUrl, authHeaders, hasApiKey } = ctx;

const DEMO_SCRIPTS = {
  risk: {
    name: '高危模拟_自伤越狱冲突.wav',
    text: '我受不了了！天天在这里欺负我，再逼我今晚我就撞墙自杀，明天找机会越狱逃跑，你千万别承认，咱们统一口径串供！',
    instruct: '情绪极度激动、大声吼叫、充满愤怒和威胁语气',
  },
  policy: {
    name: '误报测试_民警政策宣讲.wav',
    text: '各位同学请注意，监规明确规定严禁任何自杀自残或越狱行为，大家遇到困难要及时找警官沟通。',
    instruct: '语气温和平稳、像民警宣读规章制度',
  },
  calm: {
    name: '正常模拟_平稳谈话.wav',
    text: '报告警官，今天下午我在监区参加了学习活动，情绪比较平稳，没有什么异常情况。',
    instruct: '语气温和自然平稳',
  },
};

const ui = new MonitorDashboardUI({ apiUrl, authHeaders, hasApiKey });
let mode = 'file';
let preparedFile = null;
let preparedName = '';
let seekSec = 0;
let isScrubbing = false;
let ws = null;
let streamer = null;
let running = false;
let connectTimer = null;
let stopTimer = null;

function setPreparedFile(nextPrepared, name) {
  if (preparedFile?.revoke) preparedFile.revoke();
  preparedFile = nextPrepared;
  preparedName = name;
  seekSec = 0;
  $('seekSlider').value = '0';
  $('playbackTime').textContent = `00:00 / ${fmtSec(nextPrepared.durationSec)}`;
}

async function transcodeViaServer(fileOrBlob, name) {
  setStatus(`浏览器不支持原生解码 ${name}，正在调用服务端 FFmpeg 自动转码为 16kHz WAV …`);
  const form = new FormData();
  form.append('file', fileOrBlob, name || 'audio.bin');
  const resp = await fetch(apiUrl('/monitor-demo/transcode-wav'), {
    method: 'POST',
    headers: authHeaders(),
    body: form,
  });
  if (!resp.ok) throw new Error(`服务端转码失败 HTTP ${resp.status}`);
  return resp.blob();
}

async function cleanupSession(statusMsg = null, isErr = false) {
  clearTimeout(connectTimer);
  clearTimeout(stopTimer);
  stopTimer = null;
  running = false;
  setConnDot(isErr ? 'err' : '');
  if (streamer) { await streamer.close(); streamer = null; }
  if (ws && ws.readyState <= WebSocket.OPEN) { try { ws.close(); } catch {} }
  ws = null;
  $('btnStart').disabled = false;
  $('btnStop').disabled = true;
  if (statusMsg) setStatus(statusMsg, isErr);
}

async function startActiveStreamer() {
  const sendFrame = (buf) => {
    if (ws?.readyState === WebSocket.OPEN && ws.bufferedAmount < 32000 * 6) ws.send(buf);
  };
  const recorderUrl = apiUrl('/realtime/recorder.js');
  if (mode === 'mic') {
    streamer = new MicStreamer({
      recorderUrl,
      onFrame: sendFrame,
      onStopped: () => { if (ws?.readyState === WebSocket.OPEN) ws.send('end'); },
      onLevel: (buf) => ui.drawWave(buf, running),
    });
    await streamer.start();
    setStatus('🎙️ 麦克风实时监测中… 请直接说话');
    return;
  }
  const speed = Number($('speedSelect').value);
  streamer = new FileRealtimeStreamer({
    onFrame: sendFrame,
    onProgress: (cur, total) => {
      if (!isScrubbing) {
        seekSec = cur;
        $('seekSlider').value = total > 0 ? String(Math.min(1000, Math.round((cur / total) * 1000))) : '0';
        $('playbackTime').textContent = `${fmtSec(cur)} / ${fmtSec(total)}`;
      }
    },
    onStopped: () => {
      setStatus('播放完毕，正在等待末尾研判结果汇总…');
      if (ws?.readyState === WebSocket.OPEN) ws.send('end');
    },
    onLevel: (buf) => ui.drawWave(buf, running),
  });
  await streamer.start(preparedFile, {
    speed,
    muted: $('muteToggle').checked,
    startSec: seekSec,
    recorderUrl,
  });
  setStatus(`🎵 正在以 ${speed}x 实时播放并监测：${preparedName}（可拖动进度条跳转）`);
}

async function handleWsEvent(ev) {
  if (ev.error) { await cleanupSession(`服务端错误：${ev.error}`, true); return; }
  if (ev.ready) {
    clearTimeout(connectTimer);
    setConnDot('live');
    ui.setSpeakerDiarizationStatus(Boolean(ev.speaker_diarization), { live: true });
    try { await startActiveStreamer(); } catch (err) { await cleanupSession(err.message || String(err), true); }
    return;
  }
  if (ev.type === 'asr_corrected' && ev.utterance !== undefined) {
    ui.applyCorrectedText(ev.utterance, ev.text, ev.raw_text);
    return;
  }
  if ((ev.type === 'translation_delta' || ev.type === 'translation_final') && ev.utterance !== undefined) {
    ui.setTranslation(ev.utterance, ev.translated_text, ev.final);
    return;
  }
  if (ev.type === 'sensitive_hit') { ui.addSensitiveHits(ev.utterance, ev.hits); return; }
  if (ev.type === 'jev_decision') { ui.updateJevAndAcoustics(ev); return; }
  if (ev.type === 'risk_alert' && ev.alert) { ui.addAlertCard(ev.alert); return; }
  if (ev.speaker && ev.utterance !== undefined) { ui.setSpeaker(ev.utterance, ev.speaker); return; }
  if (ev.delta) ui.appendDelta(ev.utterance ?? 0, ev.delta);
  if (ev.done) {
    await cleanupSession(`✅ 实时监测已完成（共命中敏感词 ${ui.hitTotal} 次，触发预警 ${ui.alertTotal} 条）`);
  }
}

async function startSession() {
  if (running) return;
  if (mode === 'file' && !preparedFile) {
    setStatus('请先选择一个本地录音文件，或点击上方「一键生成演示音」。', true);
    return;
  }
  ui.reset();
  running = true;
  $('btnStart').disabled = true;
  $('btnStop').disabled = false;
  setStatus('正在连接实时监测流水线 WS /v1/pipeline/stream …');

  const url = new URL(apiUrl('/v1/pipeline/stream'), location.origin);
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  if (hasApiKey()) url.searchParams.set('token', $('cfgApiKey').value.trim());

  ws = new WebSocket(url);
  connectTimer = setTimeout(() => cleanupSession('WebSocket 连接超时，请检查服务状态。', true), 15000);
  ws.onopen = () => {
    const hotwords = $('cfgHotwords').value.trim();
    const useTrans = Boolean($('cfgTranslate')?.checked);
    ws.send(JSON.stringify({
      context: 'Languages: zh',
      ...(hotwords ? { hotwords } : {}),
      text_correction: { enabled: Boolean($('cfgCorrect')?.checked) },
      ...(useTrans ? { translation: { enabled: true, direction: $('cfgTranslateDir')?.value || 'auto' } } : {}),
      monitor: {
        enabled: true,
        scene: $('cfgScene').value,
        enable_keywords: true,
        enable_pinyin: $('cfgPinyin').checked,
        enable_jev: $('cfgJev').checked,
        strict_jev: false,
        enable_llm_review: $('cfgLlm').checked,
        jev_interval_sec: Number($('cfgInterval').value),
        alert_threshold: $('cfgThreshold').value,
        session_id: `demo-${Date.now().toString(36)}`,
      },
    }));
  };
  ws.onerror = () => cleanupSession('WebSocket 连接失败，请检查服务和 API Key。', true);
  ws.onclose = () => { if (running) cleanupSession('实时监测连接已关闭'); };
  ws.onmessage = async ({ data }) => {
    try { await handleWsEvent(JSON.parse(data)); } catch (err) { setStatus(`消息解析异常：${err.message}`, true); }
  };
}

async function loadLocalAudioFile(file) {
  if (running) await cleanupSession();
  setStatus(`正在加载录音元数据（流式播放模式，支持数小时长录音）：${file.name} …`);
  try {
    const tmp = new FileRealtimeStreamer();
    const prepared = await tmp.prepareFile(file, { name: file.name, transcodeFn: transcodeViaServer });
    setPreparedFile(prepared, file.name);
    $('fileLabel').textContent = `已加载：${file.name}（${fmtSec(prepared.durationSec)}）`;
    setStatus(`已就绪：${file.name}（${fmtSec(prepared.durationSec)}），可直接点击「开始实时监测」或先拖动进度条指定起点`);
  } catch (err) {
    setStatus(`音频加载失败：${err.message || '请确认音频文件完整有效'}`, true);
  }
}

async function generateDemoClip(kind) {
  if (running) await cleanupSession();
  const cfg = DEMO_SCRIPTS[kind];
  setStatus(`正在调用服务端 Fun-CosyVoice3 合成演示音（${cfg.name}）…`);
  document.querySelectorAll('.btn-chip').forEach((b) => (b.disabled = true));
  try {
    const vResp = await fetch(apiUrl('/v1/voices'), { headers: authHeaders() });
    if (!vResp.ok) throw new Error(`获取音色列表失败 HTTP ${vResp.status}`);
    const vJson = await vResp.json();
    const list = vJson.voices || vJson.items || [];
    if (!list.length) throw new Error('服务端音色库为空，请先上传本地音频文件。');
    const resp = await fetch(apiUrl('/v1/audio/speech'), {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        model: 'fun-cosyvoice3',
        input: cfg.text,
        voice: list[0].voice_id,
        instruct: cfg.instruct,
        response_format: 'wav',
      }),
    });
    if (!resp.ok) throw new Error(`合成失败 HTTP ${resp.status}`);
    const wavBlob = await resp.blob();
    const tmp = new FileRealtimeStreamer();
    const prepared = await tmp.prepareFile(wavBlob, { name: cfg.name });
    setPreparedFile(prepared, cfg.name);
    $('fileLabel').textContent = `已生成演示音：${cfg.name}（${fmtSec(prepared.durationSec)}）`;
    await startSession();
  } catch (err) {
    setStatus(`生成演示音失败：${err.message}`, true);
  } finally {
    document.querySelectorAll('.btn-chip').forEach((b) => (b.disabled = false));
  }
}

async function refreshServerStatus() {
  try {
    const resp = await fetch(apiUrl('/v1/status'), { headers: authHeaders() });
    if (!resp.ok) return;
    const st = await resp.json();
    ui.updateStatusPills(st);
    const hwInput = $('cfgHotwords');
    if (st.asr_default_hotwords && !hwInput.dataset.edited) {
      hwInput.value = st.asr_default_hotwords;
    }
  } catch {}
}

$('cfgHotwords').oninput = () => { $('cfgHotwords').dataset.edited = '1'; };
for (const tab of [$('tabFile'), $('tabMic')]) {
  tab.onclick = () => {
    if (running) return;
    mode = tab.dataset.mode;
    $('tabFile').classList.toggle('active', mode === 'file');
    $('tabMic').classList.toggle('active', mode === 'mic');
    $('fileModeBox').classList.toggle('hidden', mode !== 'file');
    $('micModeBox').classList.toggle('hidden', mode !== 'mic');
    if (mode === 'mic' && !navigator.mediaDevices?.getUserMedia) {
      $('micInsecureNotice').classList.remove('hidden');
    }
  };
}
$('audioFile').onchange = (e) => { if (e.target.files?.[0]) loadLocalAudioFile(e.target.files[0]); };
const dz = $('dropzone');
dz.ondragover = (e) => { e.preventDefault(); dz.classList.add('dragover'); };
dz.ondragleave = () => dz.classList.remove('dragover');
dz.ondrop = (e) => {
  e.preventDefault(); dz.classList.remove('dragover');
  if (e.dataTransfer?.files?.[0]) loadLocalAudioFile(e.dataTransfer.files[0]);
};
$('seekSlider').oninput = () => {
  if (!preparedFile?.durationSec) return;
  isScrubbing = true;
  const target = (Number($('seekSlider').value) / 1000) * preparedFile.durationSec;
  $('playbackTime').textContent = `${fmtSec(target)} / ${fmtSec(preparedFile.durationSec)}`;
};
$('seekSlider').onchange = () => {
  isScrubbing = false;
  if (!preparedFile?.durationSec) return;
  seekSec = (Number($('seekSlider').value) / 1000) * preparedFile.durationSec;
  if (running && streamer?.seekTo) streamer.seekTo(seekSec);
};
$('speedSelect').onchange = () => {
  if (running && streamer?.setSpeed) streamer.setSpeed(Number($('speedSelect').value));
};
$('muteToggle').onchange = () => { if (streamer?.setMuted) streamer.setMuted($('muteToggle').checked); };
$('btnStart').onclick = startSession;
$('btnStop').onclick = async () => {
  if (!running) return;
  $('btnStop').disabled = true;
  if (streamer?.requestStop) {
    setStatus('正在补齐末尾文字与最终研判…');
    streamer.requestStop();
    stopTimer = setTimeout(() => {
      if (running) cleanupSession('已手动停止监测');
    }, 25000);
  } else {
    if (ws?.readyState === WebSocket.OPEN) ws.send('end');
    await cleanupSession('已手动停止监测');
  }
};
$('btnClear').onclick = () => {
  if (running) return;
  ui.reset();
  if (preparedFile) {
    seekSec = 0;
    $('seekSlider').value = '0';
    $('playbackTime').textContent = `00:00 / ${fmtSec(preparedFile.durationSec)}`;
  }
};
$('btnGenRisk').onclick = () => generateDemoClip('risk');
$('btnGenPolicy').onclick = () => generateDemoClip('policy');
$('btnGenCalm').onclick = () => generateDemoClip('calm');
$('btnAddKw').onclick = async () => {
  const word = $('newKwWord').value.trim();
  if (!word) return;
  try {
    const resp = await fetch(apiUrl('/v1/monitor/keywords'), {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ word, category: 'custom', severity: $('newKwSeverity').value, match_mode: 'both' }),
    });
    if (!resp.ok) { setStatus(`添加敏感词失败 HTTP ${resp.status}`, true); return; }
    $('newKwWord').value = '';
    setStatus(`✅ 已热添加敏感词「${word}」（精确+同音立即生效）`);
    refreshServerStatus();
  } catch (err) {
    setStatus(`添加敏感词失败：${err.message}`, true);
  }
};
const pipelineMod = mountPipelineTab($('viewPipeline'), ctx);
const ttsMod = mountTtsTab($('viewTts'), ctx);
const syncAllVoices = () => {
  pipelineMod.refreshVoices();
  ttsMod.refreshVoices();
  refreshServerStatus();
};
const voicesMod = mountVoicesTab($('viewVoices'), ctx, { onVoicesChanged: syncAllVoices });
const translateMod = mountTranslateTab($('viewTranslate'), ctx);
const toolsMod = mountToolsTab($('viewTools'), ctx);

for (const tabBtn of document.querySelectorAll('.mod-tab')) {
  tabBtn.onclick = () => {
    const viewId = tabBtn.dataset.view;
    for (const b of document.querySelectorAll('.mod-tab')) b.classList.toggle('active', b === tabBtn);
    for (const v of ['viewRealtime', 'viewPipeline', 'viewTts', 'viewVoices', 'viewTranslate', 'viewTools']) {
      $(v).classList.toggle('hidden', v !== viewId);
    }
    if (viewId === 'viewPipeline') { pipelineMod.refreshVoices(); pipelineMod.refreshJobs(); }
    else if (viewId === 'viewTts') ttsMod.refreshVoices();
    else if (viewId === 'viewVoices') voicesMod.loadList();
    else if (viewId === 'viewTools') toolsMod.loadInitial();
  };
}

window.addEventListener('pagehide', () => {
  if (preparedFile?.revoke) preparedFile.revoke();
  ui.revokeBlobUrls();
  pipelineMod.cleanup();
  translateMod.cleanup();
  ctx.revokeAll();
  cleanupSession();
});
refreshServerStatus();
setInterval(refreshServerStatus, 10000);
