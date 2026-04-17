from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

O200K_BASE_URL = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
O200K_BASE_SHA256 = (
    "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
)
O200K_BASE_FILENAME = "o200k_base.tiktoken"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_harmony_tiktoken_cache(
    base_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Ensure the Harmony tokenizer vocab exists locally and is valid."""

    target_dir = Path(
        base_dir
        or os.environ.get(
            'TIKTOKEN_ENCODINGS_BASE',
            './tiktoken_cache',
        )
    ).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = target_dir / O200K_BASE_FILENAME
    if vocab_path.exists():
        digest = hashlib.sha256(vocab_path.read_bytes()).hexdigest()
        if digest == O200K_BASE_SHA256:
            os.environ['TIKTOKEN_ENCODINGS_BASE'] = str(target_dir)
            return target_dir
        vocab_path.unlink()

    with urlopen(O200K_BASE_URL) as response:
        payload = response.read()

    digest = _sha256_bytes(payload)
    if digest != O200K_BASE_SHA256:
        raise RuntimeError(
            "Downloaded harmony tiktoken vocab hash mismatch: "
            f"expected={O200K_BASE_SHA256}, got={digest}"
        )

    vocab_path.write_bytes(payload)
    os.environ['TIKTOKEN_ENCODINGS_BASE'] = str(target_dir)
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-dir', default=None)
    args = parser.parse_args()
    cache_dir = ensure_harmony_tiktoken_cache(args.base_dir)
    print(cache_dir)


if __name__ == '__main__':
    main()
