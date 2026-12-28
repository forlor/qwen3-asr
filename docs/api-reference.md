# 语音与翻译底座 · 业务方接口对接文档（API Reference）

本文档面向业务系统后端 / 前端开发团队，提供 **语音识别（ASR）+ 中英互译 + 语音合成与音色克隆（TTS）+ 双人谈话音色提取** 的完整接口规范。

* **在线交互式文档（Swagger UI）**：`http://<HOST>:17003/docs`
* **ReDoc 文档**：`http://<HOST>:17003/redoc`

---

## 0. 全局接入约定

### 0.1 鉴权方式
当服务端配置了 `API_KEY` 或多租户 `API_KEYS` 时，所有接口必须携带鉴权凭证（未配置时免鉴权）：
* **HTTP 接口**：请求头携带 `Authorization: Bearer <TOKEN>`
* **WebSocket 接口**：请求头 `Authorization: Bearer <TOKEN>`，或连接 URL 携带 `?token=<TOKEN>`（推荐浏览器端使用）

### 0.2 全链路追踪与错误格式
* 每个 HTTP 响应自动回传 `X-Request-ID`（请求方也可自定义透传）。
* 异常统一返回标准 JSON：
```json
{
  "error_code": "INVALID_PARAMETER",
  "message": "具体错误说明",
  "task_id": "",
  "timestamp": "2026-12-23T03:00:00Z",
  "details": {}
}
```
* 常见 HTTP 状态码：`200` 成功、`201` 创建成功、`202` 异步任务已受理、`400` 参数错误、`401` 鉴权失败、`404` 资源不存在、`500` 服务端内部错误、`503` 依赖模块未开启或未配置（如未配置翻译大模型地址或未开启 TTS）。

### 0.3 接口选型速查表

| 业务需求 | 推荐接口 | 说明 |
| :--- | :--- | :--- |
| **实时一站式**（说话→字幕 / 同传翻译 / 实时语音播报） | `WS /v1/pipeline/stream`（兼容 `WS /v1/stream`） | 握手自由开关 `translation` 与 `tts`，一个连接输出全部结果 |
| **离线短音频一站式**（文件→文本 / 双语 / 合成音频） | `POST /v1/pipeline/offline` | 一次 HTTP 请求组合 ASR + 翻译 + TTS，支持返回 JSON 或直接返回音频 |
| **离线长音视频一站式**（10分钟~数小时，支持回调） | `POST /v1/pipeline/jobs` | 立即返回 `job_id`，后台队列依次完成 ASR→翻译→TTS，支持 Webhook 回调 |
| **仅离线转写（兼容 OpenAI SDK）** | `POST /v1/audio/transcriptions` | 同步返回 `verbose_json` / `json` / `text` / `srt` / `vtt` |
| **仅离线异步长语音转写** | `POST /v1/asr/jobs` | 纯 ASR 异步队列 + Webhook 回调 |
| **仅中英互译** | `POST /v1/translate`、`POST /v1/translate/batch` | 支持单条、SSE 流式、批量并发、术语表 `glossary` |
| **仅 TTS 语音合成 / 音色克隆** | `POST /v1/audio/speech`、`POST /v1/tts/clone`、`WS /v1/tts/stream` | 支持自然语调/情感/方言 `instruct` 提示词与流式合成 |
| **双人谈话自动提取目标音色**（民警 vs 罪犯） | `POST /v1/voices/extract` + `confirm` | 单声道混音自动截取纯净独白并语义区分角色，低置信度支持试听人工确认 |

---

## 1. 一站式可组合接口（推荐入口）

只需调用一个接口，通过开关参数自由组合 **4 种模式**：
1. **纯 ASR**（`translation=关`, `tts=关`）
2. **ASR + 翻译**（`translation=开`, `tts=关`）
3. **ASR + TTS**（`translation=关`, `tts=开`）
4. **ASR + 翻译 + TTS**（`translation=开`, `tts=开`）

---

### 1.1 实时一站式流式接口：`WS /v1/pipeline/stream`（兼容 `WS /v1/stream`）

* **音频输入格式**：`16 kHz`、单声道、`int16 little-endian PCM` 二进制帧（建议每帧 `160ms = 5120 bytes`）。
* **交互时序**：
  1. 建立 WebSocket 连接后，客户端首先发送 **1 条握手 JSON**（10 秒内）。
  2. 服务端校验通过后返回 `ready` JSON。
  3. 客户端持续发送二进制 PCM 音频帧；服务端异步实时推回识别字幕、说话人标签、翻译文本与合成音频分片。
  4. 音频发送完毕后，客户端发送纯文本 `"end"`；服务端会严格按 **说话人标签 → 终稿译文 → 终稿语音 → `done`** 顺序补齐全部尾包后再下发 `done: true`。

#### 握手 JSON 参数说明

```json
{
  "context": "谈话背景或热词：光谷水投, 监区",
  "translation": {
    "enabled": true,
    "direction": "auto",
    "glossary": {
      "监区": "ward"
    }
  },
  "tts": {
    "enabled": true,
    "source": "auto",
    "voice": "voice_a1b2c3d4e5f6",
    "instruct": "语气自然沉稳、语速适中",
    "speed": 1.0,
    "format": "pcm"
  }
}
```

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `context` | string | 否 | `""` | 热词或对话背景（最多 2048 字符） |
| `translation.enabled` | boolean | 否 | `false` | 是否开启实时中英互译 |
| `translation.direction` | string | 否 | `"auto"` | `"auto"`（自动中↔英）/ `"zh2en"` / `"en2zh"` |
| `translation.glossary` | object | 否 | `{}` | 术语表映射 `{原文术语: 译文术语}` |
| `tts.enabled` | boolean | 否 | `false` | 是否开启实时语音合成（每句定稿自动合成并推送音频） |
| `tts.source` | string | 否 | `"auto"` | 合成文本来源：`"auto"`（开翻译时合成译文，否则合成 ASR 原文）/ `"translated"` / `"asr"` |
| `tts.voice` | string | 否 | 服务端默认音色 | 音色库已注册的 `voice_id`（不填需服务端已配置 `TTS_DEFAULT_VOICE`） |
| `tts.instruct` | string | 否 | `""` | 控制提示词：**留空 `""` 时原汁原味复刻参考音色语气与方言**；需切换方言或强情绪时才传（如 `"用四川话说"`） |
| `tts.speed` | float | 否 | `1.0` | 语速倍率（`0.5 ~ 2.0`） |
| `tts.auto_prosody` | boolean | 否 | `false` | 结合文本语义自动加 `[breath]`/`[sigh]`/`<strong>` 微动作标签（保持 `zero-shot` 原声自然度） |
| `tts.format` | string | 否 | `"pcm"` | 推送音频格式：`"pcm"`（24kHz 单声道 16bit 流式分片）/ `"wav"`（每句完整 WAV） |

#### 服务端推送事件一览

| 事件类型 | 示例 JSON | 说明 |
| :--- | :--- | :--- |
| 握手就绪 | `{"ready": true, "speaker_diarization": true, "translation": true, "tts": true, "tts_voice": "voice_xxx", "tts_format": "pcm"}` | 收到后即可开始发音频帧 |
| ASR 增量字幕 | `{"delta": "你好", "audio_ms": 1280, "inference_ms": 48.2, "utterance": 0, "utterance_end": false, "language": "zh", "done": false}` | 稳定前缀不回改；`utterance_end=true` 表示停顿断句 |
| 实时说话人 | `{"utterance": 0, "speaker": "说话人1"}` | 对应 `utterance` 的说话人标签 |
| 翻译草稿 | `{"type": "translation_delta", "utterance": 0, "source_text": "你好", "translated_text": "Hello", "source_lang": "zh", "target_lang": "en", "final": false}` | 说话过程中的实时草稿译文 |
| 翻译定稿 | `{"type": "translation_final", "utterance": 0, "source_text": "你好，请问有什么事？", "translated_text": "Hello, how can I help you?", "source_lang": "zh", "target_lang": "en", "final": true}` | 句末定稿译文 |
| TTS 开始 | `{"type": "tts_start", "utterance": 0, "text": "Hello, how can I help you?", "voice": "voice_xxx", "sample_rate": 24000, "format": "pcm"}` | 该句开始合成语音 |
| TTS 音频分片 | `{"type": "tts_audio", "utterance": 0, "seq": 0, "sample_rate": 24000, "format": "pcm", "audio_base64": "UklGR..."}` | Base64 编码的音频分片（按 `seq` 顺序播放） |
| TTS 单句完成 | `{"type": "tts_end", "utterance": 0, "sample_rate": 24000, "format": "pcm", "audio_bytes": 96000, "duration_ms": 2000.0}` | 该句语音推送完毕 |
| TTS 单句异常 | `{"type": "tts_error", "utterance": 0, "error": "..."}` | 单句合成失败不中断 ASR 主流 |
| 会话结束 | `{"done": true, "text": "完整转写原文", "utterance": 1, "audio_ms": 5120}` | 全部翻译与语音已发完，客户端可安全关闭连接 |

---

### 1.2 同步离线一站式接口：`POST /v1/pipeline/offline`

* **Content-Type**：`multipart/form-data`
* **适用场景**：短语音 / 几分钟以内的文件，一次请求直接拿到最终结果（JSON 或合成后的音频流）。

#### 请求表单参数

| 参数名 | 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `file` | File | 二选一 | - | 上传音视频文件（支持 wav/mp3/m4a/flac/ogg/mp4/mov/mkv 等，最大 2GB） |
| `audio_address` | string | 二选一 | - | 内网/公网音视频 URL（同时提供 `file` 时优先用 `file`） |
| `language` | string | 否 | 自动检测 | 音频语种提示，如 `zh` / `en` |
| `enable_speaker_diarization` | bool | 否 | `true` | 是否开启说话人分离 |
| `hotwords` / `prompt` | string | 否 | - | 热词与上下文提示 |
| `enable_translation` | bool | 否 | `false` | **翻译开关** |
| `translation_direction` | string | 否 | `"auto"` | `"auto"` / `"zh2en"` / `"en2zh"` |
| `translation_glossary` | string | 否 | - | JSON 字符串术语表，如 `{"监区":"ward"}` |
| `translation_context` | string | 否 | `""` | 翻译领域上下文提示 |
| `translate_segments` | bool | 否 | `true` | 是否按分段输出双语 `segments` |
| `enable_tts` | bool | 否 | `false` | **TTS 开关** |
| `tts_source` | string | 否 | `"auto"` | `"auto"`（开翻译合译文，否则合原文）/ `"translated"` / `"asr"` |
| `tts_voice` | string | 否 | - | 已注册 `voice_id`（与 `tts_prompt_audio` 二选一，均不传走默认音色） |
| `tts_prompt_audio` | File | 否 | - | 一次性参考音频（3~10s），免入库即时克隆音色 |
| `tts_prompt_text` | string | 否 | - | 参考音频对应文本（填了 `tts_instruct` 时可留空） |
| `tts_instruct` | string | 否 | `""` | 可选控制提示词（留空走 `zero-shot` 原声语气；需换方言/强情绪时才填） |
| `tts_speed` | float | 否 | `1.0` | 语速倍率（`0.5 ~ 2.0`） |
| `tts_auto_prosody` | bool | 否 | `false` | 是否结合文本语义自动插入 `[breath]`/`[sigh]`/`<strong>` 微动作标签（保持 `zero-shot`） |
| `tts_response_format` | string | 否 | `"wav"` | `"wav"` / `"mp3"` / `"pcm"` |
| `return_mode` | string | 否 | `"json"` | `"json"` 返回完整 JSON（含 `tts.audio_base64`）；`"audio"` 直接返回合成音频二进制流（需 `enable_tts=true`） |

#### 调用示例（ASR + 中译英 + 克隆音色自然语调合成）

```bash
# 返回完整 JSON（包含原文、双语分段、译文与 Base64 音频）
curl -X POST http://<HOST>:17003/v1/pipeline/offline \
  -F "file=@talk_30s.m4a" \
  -F "enable_translation=true" \
  -F "translation_direction=zh2en" \
  -F "enable_tts=true" \
  -F "tts_voice=voice_a1b2c3d4e5f6" \
  -F "tts_instruct=语气自然平和" \
  -F "tts_response_format=wav" \
  -F "return_mode=json"

# 或直接拿到合成后的最终音频文件（return_mode=audio）：
curl -X POST http://<HOST>:17003/v1/pipeline/offline \
  -F "file=@talk_30s.m4a" \
  -F "enable_translation=true" \
  -F "translation_direction=zh2en" \
  -F "enable_tts=true" \
  -F "tts_voice=voice_a1b2c3d4e5f6" \
  -F "return_mode=audio" \
  --output translated_speech.wav
```

#### `return_mode=json` 响应结构

```json
{
  "asr": {
    "task": "transcribe",
    "language": "zh",
    "duration": 12.4,
    "text": "报告警官，我最近在监区表现很好。",
    "segments": [
      {"id": 0, "start": 0.0, "end": 4.2, "text": "报告警官，我最近在监区表现很好。", "speaker": "说话人1"}
    ]
  },
  "translation": {
    "enabled": true,
    "direction": "zh2en",
    "source_lang": "zh",
    "target_lang": "en",
    "model": "qwen4-25b-a3b",
    "translated_text": "Report officer, I have been behaving well in the ward recently.",
    "segments": [
      {
        "id": 0,
        "start": 0.0,
        "end": 4.2,
        "speaker": "说话人1",
        "text": "报告警官，我最近在监区表现很好。",
        "translated_text": "Report officer, I have been behaving well in the ward recently."
      }
    ]
  },
  "tts": {
    "enabled": true,
    "source": "translated",
    "text": "Report officer, I have been behaving well in the ward recently.",
    "voice": "voice_a1b2c3d4e5f6",
    "instruct": "语气自然平和",
    "speed": 1.0,
    "format": "wav",
    "sample_rate": 24000,
    "audio_bytes": 192044,
    "audio_base64": "UklGR..."
  },
  "timings_ms": {
    "asr": 310.5,
    "translation": 420.1,
    "tts": 880.4,
    "total": 1611.0
  }
}
```

---

### 1.3 异步长语音一站式接口：`POST /v1/pipeline/jobs`

适合 10 分钟 ~ 数小时的长音视频（避免 HTTP 超时和大音频 Base64 撑爆内存），合成后的音频单独存盘并提供流式下载接口。

* **提交任务**：`POST /v1/pipeline/jobs`（`multipart/form-data`，参数与 `/v1/pipeline/offline` 一致，去掉 `return_mode`，新增 `webhook_url`）→ 立即返回 `202 Accepted` 及 `job_id`。
* **查询进度与结果**：`GET /v1/pipeline/jobs/{job_id}?include_result=true`
  * 任务阶段 `stage` 依次流转：`queued` → `preparing` → `recognizing` → `punctuating` → `translating`（若开启）→ `synthesizing`（若开启）→ `completed`。
  * 完成后 `result.tts.audio_url` 为 `"/v1/pipeline/jobs/{job_id}/audio"`（不内嵌 Base64）。
* **下载 / 播放最终合成音频**：`GET /v1/pipeline/jobs/{job_id}/audio`（返回 `audio/wav` / `audio/mpeg` / `audio/pcm`）。
* **取消 / 删除任务**：`DELETE /v1/pipeline/jobs/{job_id}`（同时清理 JSON 结果与合成音频文件）。
* **Webhook 回调**：任务终态自动异步 POST `{"event": "asr.job.completed", "job": {...}, "result": {...}}` 到 `webhook_url`（3 次重试，不阻塞队列；若服务端配置 `JOB_WEBHOOK_SECRET`，请求头带 `X-AsrServe-Signature: sha256=<HMAC>`）。

---

## 2. 独立原子接口

当业务方需要把 **ASR、翻译、TTS、音色提取** 拆开灵活编排（例如：ASR 转写 → 业务方大模型思考生成回复 → TTS 用指定音色播报回复）时，直接调用以下独立接口。

### 2.1 离线语音识别（ASR）

| 接口 | 方法 | 说明 |
| :--- | :--- | :--- |
| `/v1/audio/transcriptions` | `POST` | OpenAI 兼容同步转写（`multipart/form-data`：`file` 或 `audio_address`、`language`、`hotwords`、`prompt`、`enable_speaker_diarization`、`response_format=verbose_json\|json\|text\|srt\|vtt`） |
| `/v1/asr/jobs` | `POST` | 提交纯 ASR 异步长语音任务（支持 `webhook_url`），返回 `202` + `job_id` |
| `/v1/asr/jobs` | `GET` | 分页查询任务列表（`?status=processing&limit=50&offset=0`） |
| `/v1/asr/jobs/{job_id}` | `GET` | 查询任务进度与结果（`?include_result=true\|false`） |
| `/v1/asr/jobs/{job_id}` | `DELETE` | 取消排队/运行中任务，或删除已结束任务及文件 |
| `/v1/realtime` | `WS` | OpenAI Realtime API 兼容实时转写（支持 `server_vad`，详见 [openai-realtime.md](openai-realtime.md)） |

### 2.2 中英互译

#### `POST /v1/translate`（JSON）
```json
{
  "text": "请说明近期改造情况。",
  "source_lang": "auto",
  "target_lang": "en",
  "glossary": {"改造": "rehabilitation"},
  "context": "监区个别谈话",
  "stream": false
}
```
* `source_lang` / `target_lang` 可选 `"auto"` / `"zh"` / `"en"`。
* `stream: false` 返回 `{"source_text", "translated_text", "source_lang", "target_lang", "model", "latency_ms"}`。
* `stream: true` 返回 `text/event-stream` SSE：`data: {"delta": "..."}\n\n` ... `data: [DONE]\n\n`。

#### `POST /v1/translate/batch`（JSON）
```json
{
  "texts": ["你好", "Good morning"],
  "source_lang": "auto",
  "target_lang": "auto",
  "glossary": {},
  "context": ""
}
```
返回 `{"items": [{"index": 0, "source_text": "...", "translated_text": "...", "source_lang": "zh", "target_lang": "en", "latency_ms": 120.5}], "model": "..."}`。

### 2.3 TTS 语音合成与音色克隆

#### 1) 指定音色库合成：`POST /v1/audio/speech`（OpenAI 兼容 JSON）
```json
{
  "model": "fun-cosyvoice3",
  "input": "报告警官，这段时间我心里确实很愧疚，也认识到了自己的严重错误。",
  "voice": "voice_a1b2c3d4e5f6",
  "instruct": "",
  "auto_prosody": true,
  "speed": 1.0,
  "response_format": "wav",
  "stream": false
}
```
* `instruct` **留空 `""`**（推荐）：走 `zero-shot` 原汁原味复刻参考音频的说话语气、节奏和口音；仅在需强行切换方言或极端情绪时传标准指令（如 `"请用四川话表达。"`）。
* `auto_prosody: true`：自动调用外接大模型在不改任何正文的前提下插入 `[breath]`、`[sigh]`、`[laughter]`、`<strong>...</strong>` 等微动作标签，增强真实语气起伏；业务方也可直接在 `input` 中手写上述标签（此时自动跳过 LLM 改写）。
* `response_format`：`"wav"` / `"mp3"` / `"pcm"`（`stream: true` 时仅支持 `"pcm"` 或 `"wav"`）。
* 响应返回二进制音频流，响应头含 `X-Audio-Sample-Rate`（`24000`）与 `X-Voice-ID`。

#### 2) 即时零样本克隆合成（免入库）：`POST /v1/tts/clone`（`multipart/form-data`）
表单字段：`text`（必填）、`prompt_audio`（必填，3~10s 参考音频）、`prompt_text`（选填，不填且未填 `instruct` 时自动用 R2T2 转写）、`instruct`（选填）、`speed`（默认 `1.0`）、`auto_prosody`（默认 `false`）、`response_format`（`wav`/`mp3`/`pcm`）、`stream`（默认 `false`）。

#### 3) 实时推流合成：`WS /v1/tts/stream`
1. 握手 JSON：`{"voice": "voice_xxx", "instruct": "自然对话语气", "speed": 1.0}` → 收到 `{"type": "ready", "voice": "...", "sample_rate": 24000}`。
2. 逐句发送 JSON：`{"text": "第一句话。", "instruct": "可选覆盖语气"}` → 服务端推回多帧**二进制 PCM16**，每句结束推 JSON `{"type": "segment_done", "sample_rate": 24000}`。
3. 发送 `{"type": "end"}` 或 `"end"` → 收到 `{"type": "done"}` 结束。

### 2.4 音色库管理与双人谈话音色自动提取

#### 1) 从双人谈话录音自动提取目标音色：`POST /v1/voices/extract`（`multipart/form-data`）

针对**民警与罪犯单声道混音谈话录音**，自动截取每人最纯净的 5~10 秒无重叠独白，并利用语义角色识别自动区分 `officer`（民警）与 `inmate`（罪犯）：

| 参数名 | 类型 | 必填 | 说明 |
| :--- | :--- | :--- | :--- |
| `file` / `audio_address` | File / string | 二选一 | 谈话录音文件或 URL |
| `auto_register_role` | string | 否 | `"inmate"` 或 `"officer"`；唯一匹配且置信度 `>= 0.85` 时自动入库，否则返回 `needs_review` |
| `register_name` | string | 否 | 自动入库时的音色名称，如 `"在押人员-张三"` |
| `channel_mapping` | string | 否 | 双声道分轨录音专用，如 `"left:officer,right:inmate"`（单声道留空） |
| `context_hint` | string | 否 | 可选谈话背景补充提示，辅助角色识别 |
| `metadata` | string | 否 | 可选审计元数据 JSON，如 `{"case_id":"C2026-001","subject_id":"S0012"}` |

**返回示例：**
```json
{
  "extract_id": "ext_9f8e7d6c5b4a",
  "status": "completed",
  "audio_duration_sec": 182.5,
  "target_role": "inmate",
  "auto_registered_voice_id": "voice_a1b2c3d4e5f6",
  "candidates": [
    {
      "speaker_label": "说话人1",
      "role": "officer",
      "confidence": 0.97,
      "reason": "主导提问、询问监区改造情况",
      "start_sec": 12.4,
      "end_sec": 19.4,
      "duration_sec": 7.0,
      "prompt_text": "你最近在监区适应得怎么样？",
      "sample_url": "/v1/voices/extract/ext_9f8e7d6c5b4a/candidates/说话人1/sample",
      "registered_voice_id": null
    },
    {
      "speaker_label": "说话人2",
      "role": "inmate",
      "confidence": 0.96,
      "reason": "称呼对方为警官并汇报个人改造情况",
      "start_sec": 35.2,
      "end_sec": 42.2,
      "duration_sec": 7.0,
      "prompt_text": "报告警官，我最近按时完成任务，也在深刻反省。",
      "sample_url": "/v1/voices/extract/ext_9f8e7d6c5b4a/candidates/说话人2/sample",
      "registered_voice_id": "voice_a1b2c3d4e5f6"
    }
  ],
  "dialogue_preview": [...]
}
```

#### 2) 低置信度（`status == "needs_review"`）试听与人工确认入库
* **查询提取详情**：`GET /v1/voices/extract/{extract_id}`
* **试听某位候选说话人片段**：`GET /v1/voices/extract/{extract_id}/candidates/{speaker_label}/sample`（返回 `audio/wav`）
* **确认并正式注册为音色**：`POST /v1/voices/extract/{extract_id}/confirm`（JSON）：
```json
{
  "speaker_label": "说话人2",
  "name": "在押人员-张三",
  "role": "inmate",
  "language": "zh",
  "metadata": {"reviewed_by": "officer_wang", "subject_id": "S0012"}
}
```

#### 3) 音色库常规管理

| 接口 | 方法 | 说明 |
| :--- | :--- | :--- |
| `/v1/voices` | `POST` | 上传 3~15s 单人清晰音频直接注册音色（`file`, `name`, `role=preset\|officer\|inmate\|custom`, `language`, `prompt_text`, `metadata`） |
| `/v1/voices` | `GET` | 查询音色列表（支持 `?role=inmate&limit=100&offset=0`） |
| `/v1/voices/{voice_id}` | `GET` | 查询单个音色详情 |
| `/v1/voices/{voice_id}/sample` | `GET` | 试听已注册音色的参考 WAV 音频 |
| `/v1/voices/{voice_id}` | `DELETE` | 删除音色及其磁盘参考音频 |

---

## 3. 健康检查与运行状态

| 接口 | 方法 | 说明 |
| :--- | :--- | :--- |
| `/health` | `GET` | 存活与就绪探针（不阻塞推理槽位） |
| `/v1/status` | `GET` | 返回已加载模型、VAD 模式、GPU 显存、`translation_configured`、`tts_enabled`、`tts_ready`、`voices_count` 及实时统计 |
| `/metrics` | `GET` | Prometheus 文本格式指标（ASR/翻译/TTS/音色提取/Jev/监测预警耗时、并发与队列状态） |

---

## 十、智能语音监测与风险研判（`Qwen-Audio-3.1-Jev-Tiny` + 敏感词 + 声学特征 + 预警联动闭环）

满足 **“采集—识别—研判—预警联动”** 全闭环，可独立调用，也可直接在实时 WebSocket（`WS /v1/pipeline/stream`）和离线/异步组合流水线（`POST /v1/pipeline/offline`、`POST /v1/pipeline/jobs`）中通过开关一键叠加。

### 10.1 通用 Qwen-Audio-Jev 音频研判

* `GET /v1/audio/jev/presets`：查询内置 8 个声学与副语言研判预设：
  * `conflict_shout`（`noul`）：激烈争吵、吼叫、言语冲突或威胁
  * `distress_cry`（`noul`）：哭泣、尖叫、痛苦呻吟或呼救
  * `abnormal_sound`（`noul`）：拍桌、击打碰撞、砸物、碎裂或警报声
  * `whisper_covert`（`noul`）：刻意压低声音、耳语密谋或规避监听
  * `tamper_masking`（`noul`）：吹麦、敲击/遮挡麦克风或制造干扰噪声
  * `emotion_state`（`choice`）：情绪状态分类（`calm` / `anxious` / `sad` / `angry` / `fearful`）
  * `audio_quality`（`score`，1–5）：录音清晰度与设备采集完整性评分
  * `risk_severity`（`score`，1–5）：综合安全与行为风险严重度评分
* `POST /v1/audio/jev`（`multipart/form-data`）：传 `file` 或 `audio_address`，可选 `presets`（逗号分隔或 JSON 数组）及自定义 `tasks`（`noul`/`choice`/`score`）。

```bash
curl -X POST http://192.168.2.240:17003/v1/audio/jev \
  -F "file=@clip.wav" \
  -F "presets=conflict_shout,distress_cry,emotion_state,risk_severity"
```

### 10.2 全闭环离线监测与研判：`POST /v1/monitor/analyze`

单次请求完成 **转写 + 说话人分离 + 敏感词（精确+同音模糊）+ 客观声学特征（0显存）+ Jev 窗口研判 + 多信号风险融合 + 可选大模型语境复核去误报 + 预警留痕与证据 WAV 裁剪 + 异步 Webhook 联动**。

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `file` / `audio_address` | File / str | 二选一 | 音频文件或 URL |
| `enable_keywords` / `enable_pinyin` | bool | `true` / `true` | 开启 AC 自动机精确匹配与拼音同音模糊匹配 |
| `enable_jev` / `strict_jev` | bool | `true` / `false` | 开启 Jev 声学研判；`strict_jev=false` 时若 Jev 未启用自动降级不报错 |
| `jev_presets` | str | 全部 8 项 | 逗号分隔或 JSON 数组 |
| `enable_llm_review` | bool | `false` | 调用内网 `Qwen3.8-Flash` 二次复核，过滤政策宣讲/口头禅误报并识别暗语隐晦风险 |
| `alert_threshold` | str | `medium` | 触发入库预警与 Webhook 的最低等级：`low` / `medium` / `high` / `critical` |
| `webhook_url` | str | 空（用全局配置） | 单次请求覆盖预警推送回调地址 |

### 10.3 实时流式监测（`WS /v1/pipeline/stream` 或 `WS /v1/stream`）

在建连首包 JSON 中加入 `monitor` 对象即可与实时 ASR / 翻译 / TTS 并行运行，**不阻塞实时文字推送**：

```json
{
  "context": "谈话监听",
  "monitor": {
    "enabled": true,
    "enable_keywords": true,
    "enable_pinyin": true,
    "enable_jev": true,
    "enable_llm_review": false,
    "jev_interval_sec": 4.0,
    "alert_threshold": "medium",
    "webhook_url": "http://biz-server/api/alerts/hook"
  }
}
```

服务端增量推回三类监测事件：
* `{"type": "sensitive_hit", "utterance": 0, "hits": [...]}`：毫秒级触发，支持精确词与同音词
* `{"type": "jev_decision", "trigger": "periodic|utterance_end|session_end", "jev_results": {...}, "acoustic_features": {...}, "risk_level": "...", "risk_score": 0}`
* `{"type": "risk_alert", "alert": {...}}`：达到 `alert_threshold` 且通过冷却期去重时推送，同时已落库并留存证据 WAV、触发异步 Webhook

### 10.4 敏感词库热管理与预警闭环处置

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/v1/monitor/keywords` | `GET` | 查询词库（首次启动自动预置 6 类监所/谈话领域高危词组） |
| `/v1/monitor/keywords` | `POST` | 新增或批量更新敏感词（支持单对象或 `{"items": [...]}`），立即热加载 |
| `/v1/monitor/keywords/{keyword_id}` | `DELETE` | 删除敏感词并立即热加载 |
| `/v1/monitor/keywords/scan` | `POST` | 在线干跑扫描文本 `{"text": "...", "enable_pinyin": true}` |
| `/v1/monitor/alerts` | `GET` | 分页查询历史预警（支持 `status`/`risk_level`/`source`/`session_id` 筛选） |
| `/v1/monitor/alerts/{alert_id}` | `GET` | 查询单条预警详情（含命中词、Jev 判定、声学特征、LLM 复核理由） |
| `/v1/monitor/alerts/{alert_id}/evidence` | `GET` | 下载/回放该条预警自动裁剪留存的 WAV 音频证据 |
| `/v1/monitor/alerts/{alert_id}/ack` | `POST` | 闭环处置：`{"status": "acknowledged|resolved|false_positive", "operator": "王警官", "note": "..."}` |

### 10.5 预警 Webhook 签名验签

触发预警后异步队列（3 次指数退避重试，不阻塞推理）推送 `POST` JSON：
* 请求头：`X-AsrServe-Event: monitor.alert.triggered`；若配置了 `MONITOR_WEBHOOK_SECRET`，附加 `X-AsrServe-Signature: sha256=<HMAC-SHA256 hex>`。
* 请求体：`{"event": "monitor.alert.triggered", "timestamp": 1735..., "alert": { ... }}`。

### 10.6 离线/异步组合流水线叠加监测

在 `POST /v1/pipeline/offline` 与 `POST /v1/pipeline/jobs` 表单中直接传入 `enable_monitor=true`（可选 `monitor_enable_jev`、`monitor_enable_llm_review`、`monitor_alert_threshold`、`monitor_webhook_url`），返回 JSON 自动增加 `"monitor": {...}` 字段与 `timings_ms.monitor`。
