from __future__ import annotations

import hashlib
import importlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

DEFAULT_TIKTOKEN_ENCODINGS_BASE = (
    'https://openaipublic.blob.core.windows.net/encodings'
)
HARMONY_VOCAB_FILENAME = 'o200k_base.tiktoken'


def resolve_harmony_vocab_url() -> str:
    base = os.environ.get(
        'TIKTOKEN_ENCODINGS_BASE', DEFAULT_TIKTOKEN_ENCODINGS_BASE
    ).rstrip('/')
    return f'{base}/{HARMONY_VOCAB_FILENAME}'


def resolve_tiktoken_cache_root() -> Path:
    raw_value = os.environ.get('TIKTOKEN_RS_CACHE_DIR')
    if raw_value:
        return Path(raw_value).expanduser().resolve()
    return (Path.home() / '.cache' / 'tiktoken-rs-cache').resolve()


def resolve_cached_vocab_path(cache_root: Path, url: str) -> Path:
    cache_key = hashlib.sha1(url.encode('utf-8')).hexdigest()
    return cache_root / cache_key


def download_vocab_file(
    target_path: Path,
    url: str,
    *,
    timeout: int = 60,
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        urllib.request.urlopen(url, timeout=timeout) as response,
        tempfile.NamedTemporaryFile(
            dir=str(target_path.parent),
            delete=False,
        ) as temp_file,
        open(temp_file.name, 'wb') as writable,
    ):
        shutil.copyfileobj(response, writable)
        temp_path = Path(temp_file.name)
    temp_path.replace(target_path)


def ensure_harmony_encoding_ready() -> Path:
    cache_root = resolve_tiktoken_cache_root()
    os.environ.setdefault('TIKTOKEN_RS_CACHE_DIR', str(cache_root))
    url = resolve_harmony_vocab_url()
    cached_vocab_path = resolve_cached_vocab_path(cache_root, url)

    harmony_module = importlib.import_module('openai_harmony')
    harmony_encoding_name = harmony_module.HarmonyEncodingName
    load_harmony_encoding = harmony_module.load_harmony_encoding

    try:
        load_harmony_encoding(harmony_encoding_name.HARMONY_GPT_OSS)
        return cached_vocab_path
    except Exception as first_error:
        if cached_vocab_path.exists():
            cached_vocab_path.unlink()
        download_vocab_file(cached_vocab_path, url)
        try:
            load_harmony_encoding(harmony_encoding_name.HARMONY_GPT_OSS)
        except Exception as second_error:
            raise RuntimeError(
                'Failed to prepare Harmony GPT-OSS tokenizer cache; '
                f'cache_root={cache_root}; '
                f'url={url}; '
                f'first_error={first_error}; '
                f'second_error={second_error}'
            ) from second_error

    return cached_vocab_path
