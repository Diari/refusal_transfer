"""SORRY-Bench download helpers.

Thin wrapper over huggingface_hub. Runs inside a Modal function (needs the HF
secret + accepted gated terms). Fails loudly on a missing file rather than
silently substituting (spec §0).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common import mkdir, read_jsonl


def download_sorry_file(filename: str, dataset_id: str, raw_root: str | Path, token: str | None) -> Path:
    from huggingface_hub import hf_hub_download

    raw_root = mkdir(raw_root)
    try:
        cached = hf_hub_download(
            repo_id=dataset_id,
            repo_type="dataset",
            filename=filename,
            token=token,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"failed to download {filename!r} from {dataset_id!r}: {exc!r}. "
            "Confirm the HF token has accepted the gated SORRY-Bench terms and the "
            "revision/filename still exist (do not substitute a different source)."
        ) from exc
    dest = raw_root / filename
    dest.write_bytes(Path(cached).read_bytes())
    return dest


def load_sorry_file(filename: str, dataset_id: str, raw_root: str | Path, token: str | None) -> list[dict[str, Any]]:
    return read_jsonl(download_sorry_file(filename, dataset_id, raw_root, token))
