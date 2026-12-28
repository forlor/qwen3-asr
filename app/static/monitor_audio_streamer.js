/**
 * Browser WebAudio streamers for AsrServe realtime monitoring:
 * 1) MicStreamer: live microphone capture via /realtime/recorder.js AudioWorklet (16kHz PCM16).
 * 2) FileRealtimeStreamer: streams arbitrarily large recordings (even 2-hour+ M4A/MP3) via
 *    HTMLAudioElement + AudioContext(16kHz) + stereo-to-mono downmix + AudioWorklet('recorder'),
 *    using <10MB RAM with instant start, live seeking, speed control, and FFmpeg fallback.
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
      if (data?.byteLength > 0) this.onFrame?.(data);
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
  constructor({ onFrame, onProgress, onStopped, onLevel } = {}) {
    this.onFrame = onFrame;
    this.onProgress = onProgress;
    this.onStopped = onStopped;
    this.onLevel = onLevel;
    this.audioEl = null;
    this.ctx = null;
    this.mediaSrc = null;
    this.gain = null;
    this.monoMix = null;
    this.worklet = null;
    this.analyser = null;
    this.progressTimer = null;
    this.endTimer = null;
    this.rafId = null;
    this.aborted = false;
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
    this.durationSec = prepared.durationSec || 0;

    this.audioEl = new Audio(prepared.blobUrl);
    this.audioEl.preload = 'auto';
    this.audioEl.preservesPitch = true;
    this.audioEl.playbackRate = speed;
    if (startSec > 0 && (this.durationSec <= 0 || startSec < this.durationSec)) {
      this.audioEl.currentTime = startSec;
    }

    this.ctx = new AudioContext({ sampleRate: TARGET_SR });
    await this.ctx.resume();
    await this.ctx.audioWorklet.addModule(recorderUrl);

    this.mediaSrc = this.ctx.createMediaElementSource(this.audioEl);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 256;
    this.mediaSrc.connect(this.analyser);

    this.gain = this.ctx.createGain();
    this.gain.gain.value = muted ? 0 : 1;
    this.mediaSrc.connect(this.gain);
    this.gain.connect(this.ctx.destination);

    // Explicit stereo (L+R)/2 -> mono downmix before recorder worklet reads inputs[0][0]
    this.monoMix = this.ctx.createGain();
    this.monoMix.channelCount = 1;
    this.monoMix.channelCountMode = 'explicit';
    this.monoMix.channelInterpretation = 'speakers';

    this.worklet = new AudioWorkletNode(this.ctx, 'recorder');
    this.worklet.port.onmessage = ({ data }) => {
      if (this.aborted || data === 'stopped') return;
      if (data?.byteLength > 0) this.onFrame?.(data);
    };
    this.mediaSrc.connect(this.monoMix);
    this.monoMix.connect(this.worklet);
    this.worklet.connect(this.ctx.destination);

    const emitProgress = () => {
      if (!this.audioEl || this.aborted) return;
      const total = this.durationSec || (Number.isFinite(this.audioEl.duration) ? this.audioEl.duration : 0);
      this.onProgress?.(this.audioEl.currentTime || 0, total);
    };
    this.audioEl.ontimeupdate = emitProgress;
    this.progressTimer = setInterval(emitProgress, 200);

    this.audioEl.onended = () => {
      if (this.aborted) return;
      clearInterval(this.progressTimer);
      this.progressTimer = null;
      this.worklet?.port.postMessage('stop');
      const total = this.durationSec || (Number.isFinite(this.audioEl?.duration) ? this.audioEl.duration : 0);
      this.onProgress?.(total, total);
      // Send 0.8s trailing silence so server-side VAD flushes the final utterance cleanly
      let sent = 0;
      const flushSilence = () => {
        if (this.aborted) return;
        if (sent < 5) {
          this.onFrame?.(new Int16Array(CHUNK_SAMPLES).buffer);
          sent += 1;
          this.endTimer = setTimeout(flushSilence, 25);
        } else {
          this.onStopped?.();
        }
      };
      flushSilence();
    };

    await this.audioEl.play();
    this._pumpLevel();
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
    this.mediaSrc?.disconnect();
    this.gain?.disconnect();
    this.monoMix?.disconnect();
    this.worklet?.disconnect();
    if (this.ctx && this.ctx.state !== 'closed') await this.ctx.close();
    this.audioEl = null;
    this.mediaSrc = null;
    this.gain = null;
    this.monoMix = null;
    this.worklet = null;
    this.ctx = null;
  }
}
