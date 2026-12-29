/**
 * Browser WebAudio streamers for AsrServe realtime monitoring:
 * 1) MicStreamer: live microphone capture -> 16kHz mono PCM16 frames (160ms).
 * 2) FileRealtimeStreamer: streams arbitrarily large recordings (2-hour+ M4A/MP3) via
 *    HTMLAudioElement + AudioContext(16kHz) + stereo-to-mono downmix, using <10MB RAM
 *    with instant start, live seeking, speed control, and FFmpeg fallback.
 *
 * Works seamlessly on BOTH HTTPS/localhost (AudioWorklet) AND plain HTTP LAN origins
 * where browser hides ctx.audioWorklet (automatic ScriptProcessorNode fallback).
 */

const TARGET_SR = 16000;
const CHUNK_SAMPLES = 2560; // 160ms @ 16kHz

function probeAudioMetadata(blobUrl, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    const el = new Audio();
    el.preload = 'metadata';
    let settled = false;
    const finish = (err, dur) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      el.onloadedmetadata = null;
      el.ondurationchange = null;
      el.onerror = null;
      el.removeAttribute('src');
      el.load();
      if (err) reject(err);
      else resolve(dur);
    };
    const timer = setTimeout(() => finish(new Error('音频元数据读取超时')), timeoutMs);
    const check = () => {
      if (Number.isFinite(el.duration) && el.duration > 0) finish(null, el.duration);
    };
    el.onloadedmetadata = () => {
      if (Number.isFinite(el.duration) && el.duration > 0) finish(null, el.duration);
      else if (el.duration === Infinity) el.currentTime = 1e7;
    };
    el.ondurationchange = check;
    el.onerror = () => finish(new Error('浏览器无法原生解码该音频格式'));
    el.src = blobUrl;
  });
}

function waitAudioMetadata(el, timeoutMs = 10000) {
  if (el.readyState >= 1) return Promise.resolve();
  return new Promise((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      el.removeEventListener('loadedmetadata', done);
      el.removeEventListener('error', done);
      resolve();
    };
    const timer = setTimeout(done, timeoutMs);
    el.addEventListener('loadedmetadata', done, { once: true });
    el.addEventListener('error', done, { once: true });
  });
}

function downsampleTo16k(floatArr, srcRate) {
  if (!srcRate || srcRate === TARGET_SR) return floatArr;
  const ratio = srcRate / TARGET_SR;
  const outLen = Math.max(1, Math.floor(floatArr.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = floatArr[idx] || 0;
    const b = floatArr[Math.min(floatArr.length - 1, idx + 1)] || a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/**
 * Attach 16kHz mono PCM16 capture to any WebAudio source node.
 * Prefers AudioWorklet on secure contexts; falls back to ScriptProcessorNode on plain HTTP LAN.
 */
async function attachPcmCapture(ctx, sourceNode, { recorderUrl, onFrame, onStopped }) {
  // Explicit stereo (L+R)/2 -> mono downmix so channel 1 is never dropped
  const monoMix = ctx.createGain();
  monoMix.channelCount = 1;
  monoMix.channelCountMode = 'explicit';
  monoMix.channelInterpretation = 'speakers';
  sourceNode.connect(monoMix);

  const canWorklet = Boolean(
    ctx.audioWorklet &&
    typeof ctx.audioWorklet.addModule === 'function' &&
    ctx.sampleRate === TARGET_SR,
  );
  if (canWorklet) {
    try {
      await ctx.audioWorklet.addModule(recorderUrl);
      const worklet = new AudioWorkletNode(ctx, 'recorder');
      worklet.port.onmessage = ({ data }) => {
        if (data === 'stopped') {
          onStopped?.();
          return;
        }
        if (data?.byteLength > 0) onFrame?.(data);
      };
      monoMix.connect(worklet);
      worklet.connect(ctx.destination);
      return {
        requestStop: () => worklet.port.postMessage('stop'),
        disconnect: () => {
          worklet.port.onmessage = null;
          worklet.disconnect();
          monoMix.disconnect();
        },
      };
    } catch {
      // Fall through cleanly to ScriptProcessorNode if worklet fails to load
    }
  }

  // Plain-HTTP-safe fallback (works on http://192.168.x.x without HTTPS / chrome://flags)
  const proc = ctx.createScriptProcessor(2048, 1, 1);
  const zeroGain = ctx.createGain();
  zeroGain.gain.value = 0;

  let frame = new Int16Array(CHUNK_SAMPLES);
  let used = 0;
  let stopped = false;

  proc.onaudioprocess = (ev) => {
    if (stopped) return;
    const raw = ev.inputBuffer.getChannelData(0);
    const mono = downsampleTo16k(raw, ctx.sampleRate);
    for (let i = 0; i < mono.length; i++) {
      const x = Math.max(-1, Math.min(1, mono[i]));
      frame[used++] = Math.round(x * (x < 0 ? 32768 : 32767));
      if (used === CHUNK_SAMPLES) {
        onFrame?.(frame.buffer);
        frame = new Int16Array(CHUNK_SAMPLES);
        used = 0;
      }
    }
  };

  monoMix.connect(proc);
  proc.connect(zeroGain);
  zeroGain.connect(ctx.destination);

  return {
    requestStop: () => {
      if (stopped) return;
      stopped = true;
      if (used > 0) {
        onFrame?.(frame.slice(0, used).buffer);
        used = 0;
      }
      onStopped?.();
    },
    disconnect: () => {
      stopped = true;
      proc.onaudioprocess = null;
      proc.disconnect();
      zeroGain.disconnect();
      monoMix.disconnect();
    },
  };
}

function startLevelPump(owner) {
  if (!owner.analyser) return;
  const buf = new Uint8Array(owner.analyser.fftSize);
  const tick = () => {
    if (!owner.analyser) return;
    owner.analyser.getByteTimeDomainData(buf);
    owner.onLevel?.(buf);
    owner.rafId = requestAnimationFrame(tick);
  };
  owner.rafId = requestAnimationFrame(tick);
}

function pumpSilenceTail({ silenceFrames, onFrame, onDone, setTimer, isAborted }) {
  let sent = 0;
  const tick = () => {
    if (isAborted()) return;
    if (sent < silenceFrames) {
      onFrame?.(new Int16Array(CHUNK_SAMPLES).buffer);
      sent += 1;
      setTimer(setTimeout(tick, 25));
    } else {
      onDone?.();
    }
  };
  tick();
}

export class MicStreamer {
  constructor({ onFrame, onStopped, onLevel, recorderUrl = './realtime/recorder.js' }) {
    this.onFrame = onFrame;
    this.onStopped = onStopped;
    this.onLevel = onLevel;
    this.recorderUrl = recorderUrl;
    this.stream = null;
    this.ctx = null;
    this.capture = null;
    this.analyser = null;
    this.rafId = null;
    this.stopping = false;
    this.stoppedEmitted = false;
    this.endTimer = null;
    this.stopFallbackTimer = null;
    this.aborted = false;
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

    const source = this.ctx.createMediaStreamSource(this.stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 256;
    source.connect(this.analyser);

    this.capture = await attachPcmCapture(this.ctx, source, {
      recorderUrl: this.recorderUrl,
      onFrame: (buf) => { if (!this.stoppedEmitted && !this.aborted) this.onFrame?.(buf); },
      onStopped: () => this._flushAndEmitStopped(2),
    });
    startLevelPump(this);
  }

  _flushAndEmitStopped(silenceFrames = 2) {
    if (this.aborted || this.stoppedEmitted) return;
    this.stoppedEmitted = true;
    clearTimeout(this.stopFallbackTimer);
    this.stopFallbackTimer = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    pumpSilenceTail({
      silenceFrames,
      onFrame: this.onFrame,
      onDone: this.onStopped,
      setTimer: (t) => { this.endTimer = t; },
      isAborted: () => this.aborted,
    });
  }

  requestStop() {
    if (this.stopping || this.stoppedEmitted) return;
    this.stopping = true;
    this.capture?.requestStop();
    this.stopFallbackTimer = setTimeout(() => this._flushAndEmitStopped(2), 250);
  }

  async close() {
    this.aborted = true;
    this.stoppedEmitted = true;
    clearTimeout(this.endTimer);
    clearTimeout(this.stopFallbackTimer);
    this.endTimer = null;
    this.stopFallbackTimer = null;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = null;
    this.analyser = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.capture?.disconnect();
    if (this.ctx && this.ctx.state !== 'closed') await this.ctx.close();
    this.stream = null;
    this.capture = null;
    this.ctx = null;
  }
}

export class FileRealtimeStreamer {
  constructor({ onFrame, onProgress, onStopped, onLevel } = {}) {
    this.onFrame = onFrame;
    this.onProgress = onProgress;
    this.onStopped = onStopped;
    this.onLevel = onLevel;
    this.audioEl = null;
    this.ctx = null;
    this.mediaSrc = null;
    this.gain = null;
    this.capture = null;
    this.analyser = null;
    this.progressTimer = null;
    this.endTimer = null;
    this.rafId = null;
    this.aborted = false;
    this.stoppedEmitted = false;
    this.durationSec = 0;
  }

  async prepareFile(fileOrBlob, { name = 'audio', transcodeFn = null } = {}) {
    let blobUrl = URL.createObjectURL(fileOrBlob);
    let durationSec = 0;
    try {
      durationSec = await probeAudioMetadata(blobUrl);
    } catch (err) {
      URL.revokeObjectURL(blobUrl);
      if (!transcodeFn) throw err;
      const wavBlob = await transcodeFn(fileOrBlob, name);
      blobUrl = URL.createObjectURL(wavBlob);
      try {
        durationSec = await probeAudioMetadata(blobUrl);
      } catch (err2) {
        URL.revokeObjectURL(blobUrl);
        throw err2;
      }
    }
    return {
      blobUrl,
      durationSec,
      name,
      revoke() {
        URL.revokeObjectURL(blobUrl);
      },
    };
  }

  async start(
    prepared,
    { speed = 1.0, muted = false, startSec = 0.0, recorderUrl = './realtime/recorder.js' } = {},
  ) {
    this.aborted = false;
    this.stoppedEmitted = false;
    this.durationSec = prepared.durationSec || 0;

    this.audioEl = new Audio(prepared.blobUrl);
    this.audioEl.preload = 'auto';
    this.audioEl.preservesPitch = true;
    this.audioEl.playbackRate = speed;
    if (startSec > 0) {
      await waitAudioMetadata(this.audioEl);
      if (this.aborted || !this.audioEl) return;
      const cap = this.durationSec || (Number.isFinite(this.audioEl.duration) ? this.audioEl.duration : Infinity);
      if (startSec < cap) this.audioEl.currentTime = startSec;
    }

    this.ctx = new AudioContext({ sampleRate: TARGET_SR });
    await this.ctx.resume();

    this.mediaSrc = this.ctx.createMediaElementSource(this.audioEl);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 256;
    this.mediaSrc.connect(this.analyser);

    this.gain = this.ctx.createGain();
    this.gain.gain.value = muted ? 0 : 1;
    this.mediaSrc.connect(this.gain);
    this.gain.connect(this.ctx.destination);

    this.capture = await attachPcmCapture(this.ctx, this.mediaSrc, {
      recorderUrl,
      onFrame: (buf) => { if (!this.aborted) this.onFrame?.(buf); },
      onStopped: null,
    });

    const emitProgress = () => {
      if (!this.audioEl || this.aborted) return;
      const total = this.durationSec || (Number.isFinite(this.audioEl.duration) ? this.audioEl.duration : 0);
      this.onProgress?.(this.audioEl.currentTime || 0, total);
    };
    this.audioEl.ontimeupdate = emitProgress;
    this.progressTimer = setInterval(emitProgress, 200);

    this.audioEl.onended = () => {
      if (this.aborted || this.stoppedEmitted) return;
      const total = this.durationSec || (Number.isFinite(this.audioEl?.duration) ? this.audioEl.duration : 0);
      this.onProgress?.(total, total);
      this._flushAndEmitStopped(5);
    };

    await this.audioEl.play();
    startLevelPump(this);
  }

  _flushAndEmitStopped(silenceFrames = 2) {
    if (this.aborted || this.stoppedEmitted) return;
    this.stoppedEmitted = true;
    clearInterval(this.progressTimer);
    this.progressTimer = null;
    this.capture?.requestStop();
    pumpSilenceTail({
      silenceFrames,
      onFrame: this.onFrame,
      onDone: this.onStopped,
      setTimer: (t) => { this.endTimer = t; },
      isAborted: () => this.aborted,
    });
  }

  requestStop() {
    if (this.aborted || this.stoppedEmitted) return;
    try { this.audioEl?.pause(); } catch {}
    this._flushAndEmitStopped(2);
  }

  setMuted(muted) {
    if (this.gain) this.gain.gain.value = muted ? 0 : 1;
  }

  setSpeed(speed) {
    if (this.audioEl && Number.isFinite(speed) && speed > 0) {
      this.audioEl.playbackRate = speed;
    }
  }

  seekTo(sec) {
    if (this.audioEl && Number.isFinite(sec)) {
      const cap = this.durationSec || (Number.isFinite(this.audioEl.duration) ? this.audioEl.duration : Infinity);
      this.audioEl.currentTime = Math.max(0, Math.min(cap, sec));
    }
  }

  async close() {
    this.aborted = true;
    clearInterval(this.progressTimer);
    clearTimeout(this.endTimer);
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.progressTimer = null;
    this.endTimer = null;
    this.rafId = null;
    this.analyser = null;
    if (this.audioEl) {
      this.audioEl.ontimeupdate = null;
      this.audioEl.onended = null;
      try { this.audioEl.pause(); } catch {}
      this.audioEl.removeAttribute('src');
      this.audioEl.load();
    }
    this.capture?.disconnect();
    this.mediaSrc?.disconnect();
    this.gain?.disconnect();
    if (this.ctx && this.ctx.state !== 'closed') await this.ctx.close();
    this.audioEl = null;
    this.capture = null;
    this.mediaSrc = null;
    this.gain = null;
    this.ctx = null;
  }
}
