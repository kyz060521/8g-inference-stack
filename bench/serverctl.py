"""Lifecycle management for isolated Ollama server instances.

Every optimisation knob in this project (parallel slots, KV cache dtype, flash
attention) is a process-level environment variable, so each experiment needs a
clean server. We therefore never touch the user's default server on :11434;
instead each profile gets its own port, its own model store and its own log.
"""
from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

import httpx
import psutil

from .config import LOGS_DIR, OLLAMA_BIN, OLLAMA_MODELS_DIR
from .http import get as http_get, post as http_post


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) != 0


class OllamaServer:
    def __init__(
        self,
        port: int = 11500,
        env: dict[str, str] | None = None,
        models_dir: Path = OLLAMA_MODELS_DIR,
        name: str = "bench",
    ):
        self.port = port
        self.extra_env = env or {}
        self.models_dir = Path(models_dir)
        self.name = name
        self.proc: subprocess.Popen | None = None
        self.log_path = LOGS_DIR / f"ollama_{name}_{port}.log"
        self._log_fh = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout_s: float = 120.0) -> "OllamaServer":
        if not _port_free(self.port):
            raise RuntimeError(f"port {self.port} already in use")
        if not OLLAMA_BIN.exists():
            raise FileNotFoundError(f"ollama binary not found: {OLLAMA_BIN}")

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(
            {
                "OLLAMA_HOST": f"127.0.0.1:{self.port}",
                "OLLAMA_MODELS": str(self.models_dir),
                "OLLAMA_KEEP_ALIVE": "30m",
                # cloud proxy calls add tail latency and are irrelevant here
                "OLLAMA_NO_CLOUD": "1",
            }
        )
        env.update({k: str(v) for k, v in self.extra_env.items()})

        self._log_fh = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self._log_fh.write(f"# env: {self.extra_env}\n")
        self._log_fh.flush()
        self.proc = subprocess.Popen(
            [str(OLLAMA_BIN), "serve"],
            env=env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        self.wait_ready(timeout_s)
        return self

    def wait_ready(self, timeout_s: float = 120.0) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    f"ollama exited early (code {self.proc.returncode}); see {self.log_path}"
                )
            try:
                r = http_get(f"{self.base_url}/api/version", timeout=2.0)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.3)
        raise TimeoutError(f"ollama on :{self.port} not ready in {timeout_s}s")

    def preload(self, model: str, num_ctx: int = 4096, keep_alive: str = "30m") -> dict:
        """Force weights into VRAM before the timed phase (protocol section 8).

        Ollama answers 502 while its GPU-discovery watchdog is still probing, so
        the load is retried with backoff instead of failing the whole run.
        """
        last_err: Exception | None = None
        for attempt in range(1, 8):
            try:
                r = http_post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": "",
                        "stream": False,
                        "keep_alive": keep_alive,
                        "options": {"num_ctx": num_ctx},
                    },
                    timeout=600.0,
                )
                if r.status_code == 200:
                    return r.json()
                last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
            time.sleep(min(2 * attempt, 15))
        raise RuntimeError(f"preload failed for {model}: {last_err}")

    def template_tokens(self, model: str, num_ctx: int = 4096) -> int:
        """Fixed token cost added by the chat template.

        An empty prompt is not evaluated, so we send a one-token message and
        subtract that token: the remainder is the template (system prompt +
        role markers), which every measured prompt pays on top of its content.
        """
        r = http_post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": "30m",
                "options": {"num_ctx": num_ctx, "num_predict": 1},
            },
            timeout=600.0,
        )
        r.raise_for_status()
        return max(0, int(r.json().get("prompt_eval_count", 0) or 0) - 1)

    def loaded(self) -> list[dict]:
        try:
            return http_get(f"{self.base_url}/api/ps", timeout=10.0).json().get("models", [])
        except Exception:
            return []

    def unload(self, model: str) -> None:
        try:
            http_post(
                f"{self.base_url}/api/generate",
                json={"model": model, "prompt": "", "keep_alive": 0},
                timeout=60.0,
            )
        except Exception:
            pass

    def log_excerpt(self, patterns: tuple[str, ...] = ("gpu", "layer", "flash", "ctx")) -> list[str]:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return [ln for ln in lines if any(p in ln.lower() for p in patterns)][:80]

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            for m in self.loaded():
                self.unload(m.get("name", ""))
            parent = psutil.Process(self.proc.pid)
            for child in parent.children(recursive=True):
                child.kill()
            parent.kill()
            parent.wait(timeout=10)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        finally:
            if self._log_fh:
                self._log_fh.close()
                self._log_fh = None
            self.proc = None

    def __enter__(self) -> "OllamaServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
