/**
 * Browser WebAudio streamers for AsrServe realtime monitoring:
 * 1) MicStreamer: live microphone capture via /realtime/recorder.js AudioWorklet (16kHz PCM16).
 * 2) FileRealtimeStreamer: decodes any local audio file, resamples to 16kHz mono PCM16,
 *    plays it aloud through speakers, and streams 160ms PCM frames in sync with playback.
 */

const TARGET_SR = 16000;
const CHUNK_SAMPLES = 2560; // 160ms @ 16kHz

function floatToInt16(floatArr) {
  const out = new Int16Array(floatArr.length);
  for (let i = 0; i < floatArr.length; i++) {
    const x = Math.max(-1, Math.min(1, floatArr[i]));
    out[i] = Math.round(x * (x < 0 ? 32768 : 32767));
  }
  return out;
}

async function resampleTo16kMono(audioBuffer) {
  const length = Math.max(1, Math.ceil(audioBuffer.duration * TARGET_SR));
  const offline = new OfflineAudioContext(1, length, TARGET_SR);
  const src = offline.createBufferSource();
  src.buffer = audioBuffer;
  src.connect(offline.destination);
  src.start(0);
  const rendered = await offline.startRendering();
  return rendered.getChannelData(0);
}

export class MicStreamer {
  constructor({ onFrame, onStopped, onLevel, recorderUrl = './realtime/recorder.js' }) {
    this.onFrame = onFrame;
    this.onStopped = onStopped;
    this.onLevel = onLevel;
    this.recorderUrl = recorderUrl;
    this.stream = null;
    this.ctx = null;
    this.node = null;
    this.analyser = null;
    this.rafId = null;
    this.stopping = false;
  }

  async start() {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('浏览器当前上下文禁止麦克风访问（请使用 HTTPS、localhost，或切换「录音模拟实时播放」）。');
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    this.ctx = new AudioContext({ sampleRate: TARGET_SR });
    await this.ctx.resume();
    await this.ctx.audioWorklet.addModule(this.recorderUrl);

    const source = this.ctx.createMediaStreamSource(this.stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 256;
    source.connect(this.analyser);

    this.node = new AudioWorkletNode(this.ctx, 'recorder');
    this.node.port.onmessage = ({ data }) => {
      if (data === 'stopped') {
        this.onStopped?.();
        return;
      }
      this.onFrame?.(data);
    };
    source.connect(this.node);
    this.node.connect(this.ctx.destination);
    this._pumpLevel();
  }

  _pumpLevel() {
    if (!this.analyser) return;
    const buf = new Uint8Array(this.analyser.fftSize);
    const tick = () => {
      if (!this.analyser) return;
      this.analyser.getByteTimeDomainData(buf);
      this.onLevel?.(buf);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  requestStop() {
    if (this.stopping) return;
    this.stopping = true;
    this.node?.port.postMessage('stop');
  }

  async close() {
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = null;
    this.analyser = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.node?.disconnect();
    if (this.ctx && this.ctx.state !== 'closed') await this.ctx.close();
    this.stream = null;
    this.node = null;
    this.ctx = null;
  }
}

export class FileRealtimeStreamer {
  constructor({ onFrame, onProgress, onStopped, onLevel }) {
    this.onFrame = onFrame;
    this.onProgress = onProgress;
    this.onStopped = onStopped;
    this.onLevel = onLevel;
    this.ctx = null;
    this.source = null;
    this.gain = null;
    this.analyser = null;
    this.timerId = null;
    this.rafId = null;
    this.aborted = false;
    this.durationSec = 0;
  }

  async decodeArrayBuffer(arrayBuffer) {
    const tmpCtx = new AudioContext();
    try {
      const decoded = await tmpCtx.decodeAudioData(arrayBuffer.slice(0));
      const mono16k = await resampleTo16kMono(decoded);
      return { decoded, pcm16: floatToInt16(mono16k), durationSec: decoded.duration };
    } finally {
      if (tmpCtx.state !== 'closed') await tmpCtx.close();
    }
  }

  async start(prepared, { speed = 1.0, muted = false } = {}) {
    this.aborted = false;
    this.durationSec = prepared.durationSec;
    this.ctx = new AudioContext();
    await this.ctx.resume();

    this.gain = this.ctx.createGain();
    this.gain.gain.value = muted ? 0 : 1;
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 256;

    this.source = this.ctx.createBufferSource();
    this.source.buffer = prepared.decoded;
    this.source.playbackRate.value = speed;
    this.source.connect(this.gain);
    this.gain.connect(this.analyser);
    this.analyser.connect(this.ctx.destination);
    this.source.start(0);
    this._pumpLevel();

    const pcm = prepared.pcm16;
    const totalChunks = Math.ceil(pcm.length / CHUNK_SAMPLES);
    const trailingSilenceChunks = 5; // 0.8s silence for VAD utterance close
    const stepMs = (160 / speed);
    const startedAt = performance.now();
    let idx = 0;

    const sendNext = () => {
      if (this.aborted) return;
      if (idx < totalChunks) {
        const start = idx * CHUNK_SAMPLES;
        const slice = pcm.slice(start, Math.min(pcm.length, start + CHUNK_SAMPLES));
        if (slice.length > 0) this.onFrame?.(slice.buffer);
        const curSec = Math.min(this.durationSec, ((idx + 1) * CHUNK_SAMPLES) / TARGET_SR);
        this.onProgress?.(curSec, this.durationSec);
        idx += 1;
        const nextDue = startedAt + idx * stepMs;
        this.timerId = setTimeout(sendNext, Math.max(4, nextDue - performance.now()));
      } else if (idx < totalChunks + trailingSilenceChunks) {
        this.onFrame?.(new Int16Array(CHUNK_SAMPLES).buffer);
        idx += 1;
        this.timerId = setTimeout(sendNext, Math.max(20, stepMs));
      } else {
        this.onProgress?.(this.durationSec, this.durationSec);
        this.onStopped?.();
      }
    };
    sendNext();
  }

  setMuted(muted) {
    if (this.gain) this.gain.gain.value = muted ? 0 : 1;
  }

  _pumpLevel() {
    if (!this.analyser) return;
    const buf = new Uint8Array(this.analyser.fftSize);
    const tick = () => {
      if (!this.analyser) return;
      this.analyser.getByteTimeDomainData(buf);
      this.onLevel?.(buf);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  async close() {
    this.aborted = true;
    if (this.timerId) clearTimeout(this.timerId);
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.timerId = null;
    this.rafId = null;
    this.analyser = null;
    try { this.source?.stop(); } catch {}
    this.source?.disconnect();
    this.gain?.disconnect();
    if (this.ctx && this.ctx.state !== 'closed') await this.ctx.close();
    this.source = null;
    this.gain = null;
    this.ctx = null;
  }
}
