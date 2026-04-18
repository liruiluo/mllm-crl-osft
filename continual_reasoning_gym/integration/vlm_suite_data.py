from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping
import urllib.request
import zipfile


DEFAULT_VLM_BENCHMARK_DATA_URLS = {
    'data.jsonl': (
        'https://huggingface.co/datasets/VisuLogic/VisuLogic/resolve/main/'
        'data.jsonl?download=1'
    ),
    'images.zip': (
        'https://huggingface.co/datasets/VisuLogic/VisuLogic/resolve/main/'
        'images.zip?download=1'
    ),
}


@dataclass(frozen=True)
class VlmSuiteBenchmarkDataContract:
    dataset_id: str
    data_root: Path
    data_jsonl_path: Path
    images_zip_path: Path
    images_dir: Path
    urls: Mapping[str, str]


def build_vlm_suite_benchmark_data_contract(
    *,
    data_root: Path,
    url_map: Mapping[str, str] | None = None,
) -> VlmSuiteBenchmarkDataContract:
    resolved_root = data_root.resolve()
    urls = dict(DEFAULT_VLM_BENCHMARK_DATA_URLS)
    if url_map is not None:
        urls.update({str(name): str(url) for name, url in url_map.items()})
    return VlmSuiteBenchmarkDataContract(
        dataset_id='VisuLogic/VisuLogic',
        data_root=resolved_root,
        data_jsonl_path=resolved_root / 'data.jsonl',
        images_zip_path=resolved_root / 'images.zip',
        images_dir=resolved_root / 'images',
        urls=urls,
    )


def audit_vlm_suite_benchmark_data_root(
    *,
    data_root: Path,
    url_map: Mapping[str, str] | None = None,
) -> dict[str, object]:
    contract = build_vlm_suite_benchmark_data_contract(
        data_root=data_root,
        url_map=url_map,
    )
    data_jsonl_exists = contract.data_jsonl_path.is_file()
    images_zip_exists = contract.images_zip_path.is_file()
    images_dir_exists = contract.images_dir.is_dir()
    data_row_count = (
        _count_jsonl_rows(contract.data_jsonl_path)
        if data_jsonl_exists
        else None
    )
    image_file_count = (
        _count_image_files(contract.images_dir)
        if images_dir_exists
        else None
    )
    return {
        'suite_id': 'vlm',
        'dataset_id': contract.dataset_id,
        'data_root': str(contract.data_root),
        'data_jsonl_path': str(contract.data_jsonl_path),
        'images_zip_path': str(contract.images_zip_path),
        'images_dir': str(contract.images_dir),
        'data_jsonl_exists': data_jsonl_exists,
        'images_zip_exists': images_zip_exists,
        'images_dir_exists': images_dir_exists,
        'data_row_count': data_row_count,
        'image_file_count': image_file_count,
        'ready': bool(data_jsonl_exists and images_dir_exists),
        'download_urls': dict(contract.urls),
    }


def bootstrap_vlm_suite_benchmark_data_root(
    *,
    data_root: Path,
    url_map: Mapping[str, str] | None = None,
    keep_archive: bool = True,
) -> dict[str, object]:
    contract = build_vlm_suite_benchmark_data_contract(
        data_root=data_root,
        url_map=url_map,
    )
    contract.data_root.mkdir(parents=True, exist_ok=True)
    downloaded_files: list[str] = []
    if not contract.data_jsonl_path.is_file():
        _download_file(
            url=contract.urls['data.jsonl'],
            destination=contract.data_jsonl_path,
        )
        downloaded_files.append(str(contract.data_jsonl_path))
    if not contract.images_zip_path.is_file():
        _download_file(
            url=contract.urls['images.zip'],
            destination=contract.images_zip_path,
        )
        downloaded_files.append(str(contract.images_zip_path))
    if not contract.images_dir.is_dir():
        contract.images_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(contract.images_zip_path) as archive:
            archive.extractall(contract.data_root)
    if not keep_archive and contract.images_zip_path.exists():
        contract.images_zip_path.unlink()
    audit_payload = audit_vlm_suite_benchmark_data_root(
        data_root=contract.data_root,
        url_map=contract.urls,
    )
    audit_payload['downloaded_files'] = downloaded_files
    audit_payload['kept_archive'] = bool(keep_archive and contract.images_zip_path.exists())
    return audit_payload


def _download_file(*, url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=60) as response:
        destination.write_bytes(response.read())


def _count_jsonl_rows(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding='utf-8').splitlines() if line.strip())


def _count_image_files(images_dir: Path) -> int:
    return sum(1 for path in images_dir.iterdir() if path.is_file())
