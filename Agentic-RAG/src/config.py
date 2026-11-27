"""Configuration and Unsloth Studio model lifecycle helpers."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv
import httpx


@dataclass(frozen=True)
class Settings:
    api_url: str
    api_key: str
    llm_model: str
    embed_model: str
    embedding_backend: str
    fastembed_model: str
    docs_dir: Path
    index_dir: Path


def load_settings(project_root: Path | None = None) -> Settings:
    root = project_root or Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env")

    api_url = os.getenv("UNSLOTH_API_URL", "http://127.0.0.1:8888/v1").rstrip("/")
    api_key = os.getenv("UNSLOTH_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "UNSLOTH_API_KEY is not set. Add it to Agentic-RAG/.env before running."
        )

    return Settings(
        api_url=api_url,
        api_key=api_key,
        llm_model=os.getenv("UNSLOTH_MODEL", "unsloth/Qwen3.5-4B-MTP-GGUF").strip(),
        embed_model=os.getenv("UNSLOTH_EMBED_MODEL", "unsloth/embeddinggemma-2-GGUF").strip(),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "fastembed").strip().lower(),
        fastembed_model=os.getenv("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        docs_dir=root / "docs",
        index_dir=root / "index",
    )


def ensure_unsloth_model_loaded(api_url: str, api_key: str, target_model: str) -> None:
    """Checks Unsloth /v1/models and loads target_model via /api/inference/load if unloaded."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    with httpx.Client(timeout=120.0) as client:
        resp = client.get(f"{api_url}/models", headers=headers)
        if resp.status_code != 200:
            return

        data = resp.json().get("data", [])
        match = next((m for m in data if m.get("id") == target_model), None)
        if match is None or match.get("loaded") is True:
            return
        if match.get("loaded") is not False:
            return

        root_url = api_url[:-3] if api_url.endswith("/v1") else api_url
        model_path, _, variant = target_model.partition(":")
        payload: dict[str, str] = {"model_path": model_path}
        if variant:
            payload["gguf_variant"] = variant
        elif match.get("quant"):
            payload["gguf_variant"] = str(match["quant"])

        load_resp = client.post(
            f"{root_url}/api/inference/load",
            headers=headers,
            json=payload,
        )
        load_resp.raise_for_status()
