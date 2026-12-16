# AsrServe 底座使用与运维文档

本文档面向基于本仓库 `dev` 分支构建的 **企业级语音识别（ASR）底座**，完整涵盖架构与模型栈、CUDA 12.9 / 纯内网离线部署、全套同步/异步/实时 API 接入示例、Webhook 回调验签、监控指标以及 24GB 显存（RTX A5000 / L20 模拟 24G）性能调优建议。

---

## 1. 架构与模型栈总览

```mermaid
flowchart TB
    Client["业务方客户端 / HTTP & WebSocket"]
    subgraph Container["AsrServe 单容器双进程架构 (端口 17003 -> 8000)"]
        API["API 网关进程 (FastAPI)<br/>• 流式大文件落盘 / 异步 SQLite 队列<br/>• Nemotron 说话人分离 (GPU)<br/>• CT-Transformer 离线标点 (CPU)<br/>• Prometheus /metrics & X-Request-ID"]
        R2T2["私有推理进程 (127.0.0.1:8001)<br/>• Confucius4-R2T2 1.7B (vLLM)<br/>• 实时优先调度 priority=0 > 离线 priority=10<br/>• Silero / RMS 实时 VAD 断句"]
        API <-->|"内部 HTTP / WS"| R2T2
    end
    Client <--> API
    API --> Models[("宿主机模型目录<br/>/opt/models/qwen3-asr")]
    API --> Data[("SQLite 任务库与结果<br/>./data")]
```

### 当前启用的模型清单（`ALIGNMENT_MODE=uniform`）

| 能力 | 模型 | 运行设备 | 显存/内存占用 | 说明 |
| --- | --- | --- | --- | --- |
| **主 ASR 识别（离线+实时共用）** | `netease-youdao/Confucius4-R2T2`（基于 **Qwen3-ASR-1.7B**） | GPU（vLLM BF16） | 权重 ~3.8 GiB，预算 `13.2 GiB`（含 7.5 GiB KV Cache） | 稳定前缀（append-only，不回改已出字）流式模型，支持中/英/混说 |
| **说话人分离（离线+实时）** | `nvidia/Nemotron-3-Diarization` | GPU（PyTorch FP32） | 常驻 ~0.38 GiB，峰值 ~0.5–3.5 GiB | 最多支持 8 个说话人；离线同时用于语音切点检测 |
| **离线标点恢复** | `iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch` | CPU（FunASR） | 0 GiB 显存（约 292 MB 磁盘） | 整篇上下文恢复标点，不改写原文和数字 |
| **实时 VAD 断句** | `Silero VAD`（可选） / `RMS` 兜底 | CPU | 0 GiB 显存（约 2.3 MB 磁盘） | 放 `silero_vad.jit` 自动启用神经抗噪断句 |
| **词级强制对齐** | `Qwen/Qwen3-ForcedAligner-0.6B` | **已关闭** | **0 GiB** | `ALIGNMENT_MODE=uniform` 仅保留段级时间戳，省 3.6 GB 显存 |

### 底座核心优化点（相对上游原版）

1. **离线大文件零内存爆炸**：同步与异步接口的文件上传、URL 下载均改为分块异步流式落盘；时长读取改为 `soundfile.info` O(1) 读头；长音频切分改用 `SoundFile` 按帧流式切块，任务结束（成功/失败/取消）自动立即删除全部临时音频。
2. **细粒度并发控制**：拆分原全局离线大锁，引入 `OFFLINE_MAX_CONCURRENT_REQUESTS` 信号量与 R2T2 共享段级信号量，避免多离线请求冲突报 503；支持 `OFFLINE_NO_DIARIZATION_SEGMENTER=vad` 在关闭说话人分离时跳过 Nemotron 提速；离线 `language` 参数透传给模型。
3. **内置 SQLite 异步任务队列 + 独立异步 Webhook 推送**：提供 `POST/GET/DELETE /v1/asr/jobs`，支持阶段百分比进度、**独立后台 Webhook 异步推送队列**（不阻塞下一个 ASR 转写任务，HMAC-SHA256 签名 + 3 次指数退避重试）、重启中断任务回收，以及按留存 7 天（168 小时）+ 100 万条硬上限双策略定时清理并压缩 WAL。
4. **实时语音增强**：支持 Silero 神经 VAD 断句、OpenAI Realtime `server_vad` 自动提交、说话人推理异步队列解耦、R2T2 语种头 `language` 透传、滚动窗口说话人缓存与不限 1 小时单连接时长。
5. **24GB 显存精确模拟 & CUDA 12.9 支持**：新增 `GPU_VRAM_BUDGET_GB=24`（在 48GB L20 开发机上自动缩放 vLLM 并硬限 PyTorch 显存，1:1 模拟 24GB A5000）；新增 `Dockerfile.gpu.cu129` 适配 CUDA 12.9 宿主机驱动。
6. **可观测性与治理**：提供 Prometheus `GET /metrics`、`GET /v1/status`、全链路 `X-Request-ID` 追踪与多租户 `API_KEYS` 鉴权。

---

## 2. 环境变量配置（`.env`）

仓库根目录的 `.env` 和 `.env.example` 已按 **L20 开发模拟 24G / A5000 生产 24G** 预配好，主要参数如下：

| 变量名 | 默认推荐值 | 说明 |
| --- | --- | --- |
| `ASR_GPU` | `0` | 宿主机使用的 GPU 编号（多卡机器通过 `nvidia-smi` 查看并修改） |
| `ASR_MODELS_DIR` | `/opt/models/qwen3-asr` | 宿主机模型根目录，映射到容器 `/app/models` |
| `HF_HUB_OFFLINE` | `0`（开发）/ `1`（内网生产） | 设为 `1` 时严格离线，禁止一切模型联网下载 |
| `HF_ENDPOINT` | `https://hf-mirror.com` | Hugging Face 镜像地址（有代理直连官方时可留空） |
| `API_KEY` | 空（可选） | 单一 Bearer Token 鉴权 |
| `API_KEYS` | 空（可选） | 多租户鉴权，格式：`tenant_a:token_a,tenant_b:token_b`（与 `API_KEY` 兼容） |
| `GPU_VRAM_BUDGET_GB` | `24` | 显存模拟上限（GB），`0` 表示不限制。在 48GB L20 上设 `24` 可精确模拟 24GB A5000；在 24GB A5000 上自动保持 1:1 不缩放 |
| `R2T2_GPU_MEMORY_UTILIZATION` | `0.55` | R2T2 占预算显存的比例（24G × 0.55 = `13.2 GiB`） |
| `ALIGNMENT_MODE` | `uniform` | `uniform`：仅段级时间戳（不加载 ForcedAligner，省 3.6GB）；`forced`：精准词级时间戳 |
| `R2T2_MAX_SESSIONS` | `10` | 实时流式最大同时连接数（超限返回 `capacity_exceeded` 保护服务） |
| `R2T2_CHUNK_SECONDS` | `0.64` | 实时解码步长（秒，范围 `0.08–2`）。追求更低首字延迟可降为 `0.32`（A5000 建议对应把 `R2T2_MAX_SESSIONS` 调到 `5~6`） |
| `REALTIME_VAD_MODE` | `auto` | `auto`（检测到 `silero_vad.jit` 自动启用 Silero，否则降级 RMS）/ `silero` / `rms` |
| `REALTIME_VAD_MODEL_PATH` | `./models/vad/silero_vad.jit` | Silero VAD 权重路径（对应宿主机 `/opt/models/qwen3-asr/vad/silero_vad.jit`） |
| `REALTIME_VAD_THRESHOLD` | `0.5` | 神经 VAD 人声置信度阈值（`0.05–0.95`） |
| `REALTIME_VAD_MIN_SILENCE_MS` | `320` | 判定停顿断句的静音时长（毫秒） |
| `REALTIME_MAX_SESSION_SECONDS` | `0` | 单实时连接最长时长（秒），`0` 表示不限制（支持超长会议） |
| `OFFLINE_MAX_CONCURRENT_REQUESTS` | `1` | 同时执行的离线长语音请求数（优先保实时设为 `1`；偏重离线并发可设 `2`） |
| `OFFLINE_NO_DIARIZATION_SEGMENTER` | `vad` | 关闭说话人分离时的切分器：`vad`（跳过 Nemotron 提速）或 `nemotron` |
| `JOB_DB_PATH` | `./data/asr_jobs.db` | SQLite 异步任务数据库路径（持久化在宿主机 `./data`） |
| `JOB_STORAGE_DIR` | `./data/job_files` | 异步任务排队输入与结果文件存储目录 |
| `JOB_MAX_WORKERS` | `1` | 异步任务后台消费 Worker 数量 |
| `JOB_RETENTION_HOURS` | `168` | 已完成/失败/取消任务及结果文件保留小时数（默认 1 周 = 168 小时），到期自动清理 |
| `JOB_MAX_COMPLETED_RECORDS` | `1000000` | SQLite 终态记录最大保留条数（默认 100 万条），超量自动清理并压缩 WAL |
| `JOB_CLEANUP_INTERVAL_SECONDS` | `300` | 定时清理巡检间隔（秒） |
| `JOB_WEBHOOK_TIMEOUT_SECONDS` | `10` | Webhook 回调超时（秒） |
| `JOB_WEBHOOK_SECRET` | 空 | 可选 HMAC-SHA256 回调签名密钥 |

---

## 3. 部署与纯内网离线迁移指南

### 3.1 开发/构建机（L20，CUDA 12.9）首次部署

```bash
# 1. 拉取代码
git clone -b dev https://github.com/forlor/qwen3-asr.git
cd qwen3-asr
chmod +x build.sh scripts/prepare-models.sh
mkdir -p data

# 2. 构建 CUDA 12.9 镜像（基础镜像默认走 NVIDIA 官方 nvcr.io，避开第三方镜像站 429）
#    若宿主机驱动已升级至 CUDA 13.0+，直接运行 ./build.sh
TARGET=cu129 ./build.sh

# 3. 创建宿主机模型目录并下载模型到 /opt/models/qwen3-asr
sudo mkdir -p /opt/models/qwen3-asr/vad
sudo chown -R "$USER:$USER" /opt/models/qwen3-asr

# 方式 A：通过国内镜像下载（必须加 HF_HUB_DISABLE_XET=1 防止绕开镜像站）
docker run --rm -it \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e HF_HUB_DISABLE_PROGRESS_BARS=0 \
  -e ALIGNMENT_MODE=uniform \
  -v /opt/models/qwen3-asr:/app/models \
  quantatrisk/asrserve:gpu --download-models

# 方式 B：通过代理直连官方下载（推荐，更快更稳）
# PROXY="http://127.0.0.1:代理端口"
# docker run --rm -it --network host \
#   -e HTTP_PROXY="$PROXY" -e HTTPS_PROXY="$PROXY" \
#   -e http_proxy="$PROXY" -e https_proxy="$PROXY" \
#   -e HF_HUB_DISABLE_XET=1 -e HF_HUB_DISABLE_PROGRESS_BARS=0 \
#   -e ALIGNMENT_MODE=uniform \
#   -v /opt/models/qwen3-asr:/app/models \
#   quantatrisk/asrserve:gpu --download-models

# （可选，推荐）下载 2.3MB Silero 神经 VAD 权重
curl -L -o /opt/models/qwen3-asr/vad/silero_vad.jit \
  https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.jit

# 4. 启动服务（模型已齐后可先切到离线模式，启动不联网）
sed -i 's/^HF_HUB_OFFLINE=0/HF_HUB_OFFLINE=1/' .env
docker compose up -d
docker compose logs -f asr
```

### 3.2 打包迁移到纯内网无公网 A5000 生产机

**在构建机上打包：**
```bash
docker save quantatrisk/asrserve:gpu | gzip > asrserve-gpu-cu129.tar.gz
tar -czf qwen3-asr-models.tar.gz -C /opt/models qwen3-asr
tar --exclude='qwen3-asr/data' --exclude='qwen3-asr/temp' --exclude='qwen3-asr/logs' \
  -czf qwen3-asr-code.tar.gz -C .. qwen3-asr
```

**在 A5000 内网生产机上导入并启动：**
```bash
docker load -i asrserve-gpu-cu129.tar.gz
sudo mkdir -p /opt/models
sudo tar -xzf qwen3-asr-models.tar.gz -C /opt/models
tar -xzf qwen3-asr-code.tar.gz
cd qwen3-asr
mkdir -p data

# 确认 .env 中 HF_HUB_OFFLINE=1 且 ASR_GPU 为生产机可用卡号
sed -i 's/^HF_HUB_OFFLINE=0/HF_HUB_OFFLINE=1/' .env
docker compose up -d
docker compose logs -f asr
```

### 3.3 日常代码更新与常见排障

* **更新业务代码（无需重编镜像）**：`compose.yml` 已直接挂载 `./app:/app/app` 与 `./deploy:/app/deploy`，后续仅修改业务代码时只需 `git pull origin dev && docker compose restart asr` 即可生效；仅在修改 `pyproject.toml` 或 `Dockerfile.gpu.cu129` 依赖时才需要重新执行 `TARGET=cu129 ./build.sh`。
* **`all predefined address pools have been fully subnetted`**：宿主机残留过多 Docker 空网络，执行 `docker network prune -f` 后再 `docker compose up -d`。
* **切换指定显卡**：`nvidia-smi` 查空闲卡号后修改 `.env` 中的 `ASR_GPU=<卡号>`，再执行 `docker compose up -d`。
* **日志里 `[ERROR] image_like_kwargs is part of BaseImageProcessor...`**：为 pinned `transformers` 版本的无害文档检查提示，非运行错误，可忽略。

---

## 4. API 接入指南

默认服务地址：`http://<HOST>:17003`（交互式 Swagger 文档：`http://<HOST>:17003/docs`，浏览器实时录音测试页：`http://<HOST>:17003/realtime`）。

若配置了 `API_KEY` 或 `API_KEYS`，所有 HTTP 请求需加请求头 `Authorization: Bearer <TOKEN>`；WebSocket 支持 `Authorization: Bearer <TOKEN>` 或 URL 参数 `?token=<TOKEN>`。

### 4.1 离线长语音：异步任务队列 + Webhook 回调（生产长音频推荐）

适合 10 分钟 ~ 数小时的长音视频文件，提交后毫秒级返回 `job_id`，支持自动回调与随时查进度。

#### 1) 提交异步任务：`POST /v1/asr/jobs`
```bash
# 方式 A：上传本地音视频文件（支持 wav/mp3/m4a/flac/ogg/mp4/mov/mkv 等，最大 2GB）
curl -X POST http://192.168.2.240:17003/v1/asr/jobs \
  -F "file=@meeting.mp4" \
  -F "language=zh" \
  -F "prompt=季度项目技术评审会" \
  -F "hotwords=AsrServe,光谷水投,武汉新城" \
  -F "enable_speaker_diarization=true" \
  -F "response_format=verbose_json" \
  -F "webhook_url=http://192.168.2.100:8080/api/asr/callback"

# 方式 B：传内网文件 URL（底座流式拉取，无需中转上传）
curl -X POST http://192.168.2.240:17003/v1/asr/jobs \
  -F "audio_address=http://192.168.2.100/files/meeting.wav" \
  -F "response_format=verbose_json" \
  -F "webhook_url=http://192.168.2.100:8080/api/asr/callback"
```
返回 `202 Accepted`：
```json
{
  "job_id": "job-13de2d9ea4644a4e",
  "status": "queued",
  "stage": "queued",
  "progress": 0,
  "webhook_status": "pending"
}
```

#### 2) 接收 Webhook 回调（推荐，无需轮询）
任务完成或失败时，底座自动 `POST` JSON 至 `webhook_url`（失败自动重试 3 次，间隔 1s/2s）：
```json
{
  "event": "asr.job.completed",
  "job": {
    "job_id": "job-13de2d9ea4644a4e",
    "status": "completed",
    "stage": "completed",
    "progress": 100,
    "duration_sec": 180.0,
    "error_message": null
  },
  "result": {
    "task": "transcribe",
    "language": "zh",
    "duration": 180.0,
    "text": "完整转写文本...",
    "segments": [
      {
        "id": 0,
        "start": 0.0,
        "end": 14.65,
        "text": "大家好，今天我们评审一下进度。",
        "speaker": "说话人1"
      }
    ],
    "speaker_segments": [
      {"start": 0.0, "end": 14.65, "speaker": "说话人1", "confidence": 0.94}
    ]
  }
}
```

**业务端 HMAC-SHA256 验签示例（若配置了 `JOB_WEBHOOK_SECRET`）：**
```python
import hashlib, hmac

def verify_signature(raw_body: bytes, header_sig: str, secret: str) -> bool:
    expected = "sha256=" + hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header_sig or "")
```

#### 3) 主动查询 / 取消 / 手动清理
```bash
# 查询任务进度与结果（include_result=false 仅查进度不拉大结果体）
curl "http://192.168.2.240:17003/v1/asr/jobs/<job_id>"

# 查询任务列表与队列统计
curl "http://192.168.2.240:17003/v1/asr/jobs?status=processing&limit=20"

# 取消排队/运行中任务，或删除已结束任务及其结果文件
curl -X DELETE "http://192.168.2.240:17003/v1/asr/jobs/<job_id>"

# 手动触发过期任务与孤儿文件清理
curl -X POST "http://192.168.2.240:17003/v1/asr/jobs/cleanup"
```

---

### 4.2 离线语音：OpenAI 兼容同步接口

适合短音频或兼容 OpenAI SDK 的现有客户端（长耗时期间每 15 秒自动发空白心跳防网关超时）：

```bash
curl -X POST http://192.168.2.240:17003/v1/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "model=confucius4-r2t2" \
  -F "language=zh" \
  -F "hotwords=光谷水投,武汉新城" \
  -F "enable_speaker_diarization=true" \
  -F "response_format=verbose_json"
```
支持的 `response_format`：`verbose_json`（默认）、`json`、`text`、`srt`、`vtt`。

---

### 4.3 实时语音：原生 WebSocket（带实时说话人标签与语种头）

* **地址**：`ws://<HOST>:17003/v1/stream`
* **音频格式**：16 kHz、单声道、int16 little-endian PCM（建议每帧 160ms = 5120 字节二进制帧）
* **关键事件**：
  * 文本增量：`{"delta": "你好", "audio_ms": 1280, "inference_ms": 52.0, "utterance": 0, "utterance_end": false, "language": "zh", "done": false}`
  * 实时说话人标签：`{"utterance": 0, "speaker": "说话人1"}`
  * 结束信号：客户端发文本 `"end"` 后，服务端补齐全部尾字与说话人标签，最终返回 `{"done": true, "text": "..."}`

**Python 接入示例：**
```python
import asyncio, json, websockets

async def stream_pcm(pcm_bytes: bytes):
    async with websockets.connect("ws://192.168.2.240:17003/v1/stream") as ws:
        await ws.send(json.dumps({"context": "会议热词：AsrServe, 武汉新城"}))
        ready = json.loads(await ws.recv())
        assert ready["ready"]

        async def send():
            for i in range(0, len(pcm_bytes), 5120):  # 160ms/帧
                await ws.send(pcm_bytes[i : i + 5120])
                await asyncio.sleep(0.16)
            await ws.send("end")

        async def recv():
            while True:
                ev = json.loads(await ws.recv())
                if "speaker" in ev and "delta" not in ev:
                    print(f"\n[说话人] 句#{ev['utterance']} -> {ev['speaker']}")
                    continue
                if ev.get("delta"):
                    print(ev["delta"], end="", flush=True)
                if ev.get("done"):
                    print("\n[完成]", ev["text"])
                    return

        await asyncio.gather(send(), recv())
```

---

### 4.4 实时语音：OpenAI Realtime 兼容接口（支持 `server_vad` 自动断句）

* **地址**：`ws://<HOST>:17003/v1/realtime?intent=transcription`
* **音频格式**：24 kHz 或 16 kHz、单声道、PCM16 的 Base64 编码，通过 `input_audio_buffer.append` 发送。
* **两种切轮模式**：
  * **服务端自动断句（推荐）**：`turn_detection: {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 500}`，检测到停顿自动下发 `speech_started` / `speech_stopped` / `committed` / `completed`；
  * **手动切轮**：`turn_detection: null`，由客户端发送 `input_audio_buffer.commit` 结束当前轮。

详细协议与 OpenAI Python SDK 示例见 [docs/openai-realtime.md](openai-realtime.md)。

---

## 5. 运维监控与链路追踪

* **健康检查**：`GET /health`（供 Docker / K8s / Nginx 探活，不阻塞离线任务槽位）
* **状态总览**：`GET /v1/status`（返回当前加载模型、VAD 模式、GPU 显存、离线并发、实时活跃连接与 SQLite 队列统计）
* **Prometheus 指标**：`GET /metrics`，暴露以下核心指标：
  * `asr_http_requests_total`：HTTP 请求总数
  * `asr_offline_requests_total{status="success|error"}`：离线转写成功/失败数
  * `asr_offline_rtf_avg`：平均离线 RTF（推理耗时 / 音频时长）
  * `asr_offline_active_requests` / `asr_offline_max_concurrent`：离线运行中与并发上限
  * `asr_realtime_sessions_active` / `asr_realtime_sessions_started_total`：实时活跃连接与累计会话数
  * `asr_realtime_ttft_ms_avg`：实时平均首字延迟（ms）
  * `asr_jobs_count{status="queued|processing|completed|failed|cancelled"}`：异步任务队列状态分布
* **全链路追踪**：所有 HTTP 请求自动接受或生成 `X-Request-ID` 并在响应头回传，同时写入服务端日志（含多租户 `tenant` 标识）。

---

## 6. 实测性能基准（24GB 显存预算）

以下数据来自 **L20 开启 `GPU_VRAM_BUDGET_GB=24`（1:1 模拟 24GB A5000）+ `ALIGNMENT_MODE=uniform` + 说话人分离全开** 的真实多人语音压测：

| 压测场景 | 实测表现 |
| --- | --- |
| **单条 3 分钟多人离线长语音（异步队列）** | 总耗时 **`3.35s`**（**RTF = `0.0186`**，约 1 分钟处理 1 小时录音），精准分离 4 位说话人 |
| **4 条 3 分钟同步离线同时并发** | 4/4 成功，总耗时 **`12.28s`**（综合吞吐 **`58.6x`** 实时），0 报错 |
| **5 条 3 分钟异步离线同时提交** | 5 条在 **`0.48s`** 内全部 202 接单，全部完成 **`14.67s`**（吞吐 **`61.3x`** 实时） |
| **单路实时流式（1x 实时速率，带实时说话人）** | TTFT **`1280 ms`**（`chunk=0.64s`），单步推理 P95 **`64.6 ms`**，准确输出实时说话人标签 |
| **极限混合并发（10 路实时满载 + 3 条 3 分钟离线）** | 10/10 实时成功（单步 P95 **`163 ms`**、峰值 `340 ms` < `640 ms`）；第 11 路精准触发 `capacity_exceeded`；3/3 离线成功；Nemotron 峰值显存仅 **`0.51 GB`** |

> **迁移至 A5000 生产机建议**：A5000 算力约为 L20 的 70%~80%，`R2T2_CHUNK_SECONDS=0.64` 档位下可稳定承载 **8 ~ 10 路实时 + 1 条离线**；若追求 ~0.7s 首字延迟可将 `R2T2_CHUNK_SECONDS` 调至 `0.32` 并将 `R2T2_MAX_SESSIONS` 设为 `5 ~ 6`。

---

## 7. 后续扩展预留（实时中译英 / 英译中）

当前实时底座已为后续接入**实时中译英 / 英译中**完成前置铺垫：
1. R2T2 实时 `delta` 严格单调追加（不回改已出字），可直接送入下游增量翻译模型避免译文闪烁；
2. 实时事件已透传识别语种字段 `language`（如 `"zh"` / `"en"`），可直接自动判定中→英 / 英→中方向；
3. Silero 神经 VAD 精准输出 `utterance_end`，可直接触发整句定稿译文刷新。

后续启用实时翻译时，仅需新增 `app/services/translation/` 并在网关消费 `delta` 与 `utterance_end` 同步推送 `translation_delta` / `translation_final` 即可，无需改动底层 ASR 引擎。
