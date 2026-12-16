"""Phase 4 tests: Prometheus /metrics, /v1/status, X-Request-ID tracing, and multi-tenant API_KEYS."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1 import api_router
from app.core.config import settings
from app.core.metrics import MetricsRegistry
from app.core.security import resolve_tenant, validate_token_value
from app.main import create_app


class Phase4ObservabilityTests(unittest.TestCase):
    def test_multi_tenant_api_keys_and_single_key_compat(self) -> None:
        parsed = settings._parse_api_keys(
            "biz_a:token_alpha_123456, biz_b:token_beta_789012"
        )
        self.assertEqual(
            parsed,
            {"token_alpha_123456": "biz_a", "token_beta_789012": "biz_b"},
        )
        with (
            patch.object(settings, "API_KEY", "legacy_master_key_999"),
            patch.object(settings, "API_KEYS", parsed),
        ):
            self.assertEqual(resolve_tenant("token_alpha_123456"), "biz_a")
            self.assertEqual(resolve_tenant("token_beta_789012"), "biz_b")
            self.assertEqual(resolve_tenant("legacy_master_key_999"), "default")
            self.assertIsNone(resolve_tenant("wrong_token_000000"))
            self.assertTrue(validate_token_value("token_alpha_123456"))
            self.assertFalse(validate_token_value("wrong_token_000000"))

    def test_prometheus_metrics_and_status_endpoints(self) -> None:
        app = FastAPI()
        app.include_router(api_router)
        client = TestClient(app)

        registry = MetricsRegistry()
        registry.inc_http_request()
        registry.record_offline(status="success", audio_duration_sec=100.0, elapsed_sec=10.0)
        registry.realtime_session_start()
        registry.record_realtime_ttft_ms(240.0)

        runtime = SimpleNamespace(
            resolve_model_id=Mock(return_value="confucius4-r2t2"),
            get_loaded_model_ids=Mock(return_value=["confucius4-r2t2"]),
            get_memory_usage=Mock(
                return_value={
                    "active_offline_requests": 1,
                    "max_concurrent_offline": 2,
                    "gpu_memory": {"allocated": "8.00GB"},
                }
            ),
        )
        job_manager = SimpleNamespace(
            stats=Mock(
                return_value={
                    "queued": 2,
                    "processing": 1,
                    "completed": 10,
                    "failed": 0,
                    "cancelled": 0,
                }
            )
        )

        with (
            patch.object(settings, "API_KEY", None),
            patch.object(settings, "API_KEYS", {}),
            patch("app.api.v1.get_metrics", return_value=registry),
            patch("app.api.v1.get_runtime_router", return_value=runtime),
            patch("app.api.v1.get_job_manager", return_value=job_manager),
        ):
            metrics_resp = client.get("/metrics")
            self.assertEqual(metrics_resp.status_code, 200)
            body = metrics_resp.text
            self.assertIn('asr_offline_requests_total{status="success"} 1', body)
            self.assertIn("asr_offline_rtf_avg 0.1", body)
            self.assertIn("asr_realtime_sessions_active 1", body)
            self.assertIn("asr_realtime_ttft_ms_avg 240.0", body)
            self.assertIn('asr_jobs_count{status="queued"} 2', body)

            status_resp = client.get("/v1/status")
            self.assertEqual(status_resp.status_code, 200)
            data = status_resp.json()
            self.assertEqual(data["metrics"]["offline_active_requests"], 1)
            self.assertEqual(data["metrics"]["offline_max_concurrent"], 2)
            self.assertEqual(data["metrics"]["jobs"]["completed"], 10)

    def test_request_id_middleware_echoes_and_generates_trace_id(self) -> None:
        app = create_app()
        client = TestClient(app)
        runtime = SimpleNamespace(
            resolve_model_id=Mock(return_value="confucius4-r2t2"),
            get_loaded_model_ids=Mock(return_value=["confucius4-r2t2"]),
            get_memory_usage=Mock(return_value={}),
        )
        with (
            patch.object(settings, "API_KEY", None),
            patch.object(settings, "API_KEYS", {}),
            patch("app.api.v1.get_runtime_router", return_value=runtime),
            patch("app.api.v1.detect_device", return_value="cuda:0"),
        ):
            r1 = client.get("/health", headers={"X-Request-ID": "trace-abc-123"})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.headers.get("X-Request-ID"), "trace-abc-123")

            r2 = client.get("/health")
            self.assertEqual(r2.status_code, 200)
            self.assertTrue((r2.headers.get("X-Request-ID") or "").startswith("req-"))

    def test_gpu_vram_budget_simulates_24g_a5000_on_48g_l20(self) -> None:
        import os
        from app.core.device import apply_pytorch_vram_budget, scale_vram_utilization

        gib = 1024**3
        # 48GB L20 simulating 24GB A5000: 0.55 of 24GB -> 0.275 of 48GB (= 13.2GB)
        self.assertAlmostEqual(
            scale_vram_utilization(0.55, budget_gb=24.0, total_vram_bytes=48 * gib),
            0.275,
            places=4,
        )
        # 24GB A5000 with budget=24GB: no scaling (remains 0.55)
        self.assertAlmostEqual(
            scale_vram_utilization(0.55, budget_gb=24.0, total_vram_bytes=24 * gib),
            0.55,
            places=4,
        )
        # No budget set (0): untouched
        self.assertAlmostEqual(
            scale_vram_utilization(0.55, budget_gb=0.0, total_vram_bytes=48 * gib),
            0.55,
            places=4,
        )

        # PyTorch process cap on 48GB L20 with ALIGNMENT_MODE=uniform, R2T2=0.55 -> remaining 10.8GB / 48GB = 0.225
        with (
            patch.dict(os.environ, {"R2T2_GPU_MEMORY_UTILIZATION": "0.55"}),
            patch.object(settings, "ALIGNMENT_MODE", "uniform"),
            patch.object(settings, "GPU_VRAM_BUDGET_GB", 24.0),
            patch("app.core.device.torch.cuda.is_available", return_value=True),
            patch("app.core.device.get_cuda_total_vram_bytes", return_value=48 * gib),
            patch(
                "app.core.device.torch.cuda.set_per_process_memory_fraction"
            ) as set_frac,
        ):
            applied = apply_pytorch_vram_budget("cuda:0")
        self.assertAlmostEqual(applied, 0.225, places=4)
        set_frac.assert_called_once_with(0.225, 0)


if __name__ == "__main__":
    unittest.main()
