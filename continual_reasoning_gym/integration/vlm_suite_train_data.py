from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping
import urllib.request
import zipfile


DEFAULT_VLM_TRAIN_DATA_URLS = {
    'visulogic_train_qwen.jsonl': (
        'https://huggingface.co/datasets/VisuLogic/VisuLogic-Train/resolve/main/'
        'visulogic_train_qwen.jsonl?download=1'
    ),
    'visulogic_train_internvl.jsonl': (
        'https://huggingface.co/datasets/VisuLogic/VisuLogic-Train/resolve/main/'
        'visulogic_train_internvl.jsonl?download=1'
    ),
    'visulogic_train_solution.jsonl': (
        'https://huggingface.co/datasets/VisuLogic/VisuLogic-Train/resolve/main/'
        'visulogic_train_solution.jsonl?download=1'
    ),
    'images.zip': (
        'https://huggingface.co/datasets/VisuLogic/VisuLogic-Train/resolve/main/'
        'images.zip?download=1'
    ),
}


@dataclass(frozen=True)
class VlmSuiteTrainDataContract:
    dataset_id: str
    data_root: Path
    qwen_jsonl_path: Path
    internvl_jsonl_path: Path
    solution_jsonl_path: Path
    images_zip_path: Path
    images_dir: Path
    urls: Mapping[str, str]


def build_vlm_suite_train_data_contract(
    *,
    data_root: Path,
    url_map: Mapping[str, str] | None = None,
) -> VlmSuiteTrainDataContract:
    resolved_root = data_root.resolve()
    urls = dict(DEFAULT_VLM_TRAIN_DATA_URLS)
    if url_map is not None:
        urls.update({str(name): str(url) for name, url in url_map.items()})
    return VlmSuiteTrainDataContract(
        dataset_id='VisuLogic/VisuLogic-Train',
        data_root=resolved_root,
        qwen_jsonl_path=resolved_root / 'visulogic_train_qwen.jsonl',
        internvl_jsonl_path=resolved_root / 'visulogic_train_internvl.jsonl',
        solution_jsonl_path=resolved_root / 'visulogic_train_solution.jsonl',
        images_zip_path=resolved_root / 'images.zip',
        images_dir=resolved_root / 'images',
        urls=urls,
    )


def audit_vlm_suite_train_data_root(
    *,
    data_root: Path,
    url_map: Mapping[str, str] | None = None,
) -> dict[str, object]:
    contract = build_vlm_suite_train_data_contract(
        data_root=data_root,
        url_map=url_map,
    )
    qwen_jsonl_exists = contract.qwen_jsonl_path.is_file()
    internvl_jsonl_exists = contract.internvl_jsonl_path.is_file()
    solution_jsonl_exists = contract.solution_jsonl_path.is_file()
    images_zip_exists = contract.images_zip_path.is_file()
    images_dir_exists = contract.images_dir.is_dir()
    qwen_row_count = (
        _count_jsonl_rows(contract.qwen_jsonl_path)
        if qwen_jsonl_exists
        else None
    )
    internvl_row_count = (
        _count_jsonl_rows(contract.internvl_jsonl_path)
        if internvl_jsonl_exists
        else None
    )
    solution_row_count = (
        _count_jsonl_rows(contract.solution_jsonl_path)
        if solution_jsonl_exists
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
        'qwen_jsonl_path': str(contract.qwen_jsonl_path),
        'internvl_jsonl_path': str(contract.internvl_jsonl_path),
        'solution_jsonl_path': str(contract.solution_jsonl_path),
        'images_zip_path': str(contract.images_zip_path),
        'images_dir': str(contract.images_dir),
        'qwen_jsonl_exists': qwen_jsonl_exists,
        'internvl_jsonl_exists': internvl_jsonl_exists,
        'solution_jsonl_exists': solution_jsonl_exists,
        'images_zip_exists': images_zip_exists,
        'images_dir_exists': images_dir_exists,
        'qwen_row_count': qwen_row_count,
        'internvl_row_count': internvl_row_count,
        'solution_row_count': solution_row_count,
        'image_file_count': image_file_count,
        'ready': bool(
            qwen_jsonl_exists
            and internvl_jsonl_exists
            and images_dir_exists
        ),
        'download_urls': dict(contract.urls),
    }


def bootstrap_vlm_suite_train_data_root(
    *,
    data_root: Path,
    url_map: Mapping[str, str] | None = None,
    keep_archive: bool = True,
) -> dict[str, object]:
    contract = build_vlm_suite_train_data_contract(
        data_root=data_root,
        url_map=url_map,
    )
    contract.data_root.mkdir(parents=True, exist_ok=True)
    downloaded_files: list[str] = []
    for filename, destination in (
        ('visulogic_train_qwen.jsonl', contract.qwen_jsonl_path),
        ('visulogic_train_internvl.jsonl', contract.internvl_jsonl_path),
        ('visulogic_train_solution.jsonl', contract.solution_jsonl_path),
        ('images.zip', contract.images_zip_path),
    ):
        if destination.is_file():
            continue
        _download_file(url=contract.urls[filename], destination=destination)
        downloaded_files.append(str(destination))
    if not contract.images_dir.is_dir():
        contract.images_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(contract.images_zip_path) as archive:
            archive.extractall(contract.data_root)
    if not keep_archive and contract.images_zip_path.exists():
        contract.images_zip_path.unlink()
    audit_payload = audit_vlm_suite_train_data_root(
        data_root=contract.data_root,
        url_map=contract.urls,
    )
    audit_payload['downloaded_files'] = downloaded_files
    audit_payload['kept_archive'] = bool(
        keep_archive and contract.images_zip_path.exists()
    )
    return audit_payload


def sync_vlm_suite_train_data_links(
    *,
    vlm_root: Path,
    data_root: Path,
    force: bool = False,
) -> dict[str, object]:
    contract = build_vlm_suite_train_data_contract(data_root=data_root)
    examples_root = vlm_root.resolve() / 'examples' / 'visulogic'
    examples_root.mkdir(parents=True, exist_ok=True)
    link_specs = (
        (contract.qwen_jsonl_path, examples_root / contract.qwen_jsonl_path.name),
        (
            contract.internvl_jsonl_path,
            examples_root / contract.internvl_jsonl_path.name,
        ),
        (contract.images_dir, examples_root / 'images'),
    )
    links: list[dict[str, object]] = []
    for source_path, target_path in link_specs:
        link_payload = _ensure_link(
            source_path=source_path,
            target_path=target_path,
            force=force,
        )
        links.append(link_payload)
    return {
        'suite_id': 'vlm',
        'data_root': str(contract.data_root),
        'vlm_root': str(vlm_root.resolve()),
        'links': links,
        'ready': all(bool(link['ready']) for link in links),
    }


def _ensure_link(
    *,
    source_path: Path,
    target_path: Path,
    force: bool,
) -> dict[str, object]:
    if not source_path.exists():
        return {
            'source_path': str(source_path),
            'target_path': str(target_path),
            'source_exists': False,
            'target_exists': target_path.exists(),
            'ready': False,
            'status': 'missing_source',
        }
    target_parent = target_path.parent
    target_parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_symlink():
        current_target = target_path.resolve()
        if current_target == source_path.resolve():
            return {
                'source_path': str(source_path),
                'target_path': str(target_path),
                'source_exists': True,
                'target_exists': True,
                'ready': True,
                'status': 'already_linked',
            }
        if not force:
            return {
                'source_path': str(source_path),
                'target_path': str(target_path),
                'source_exists': True,
                'target_exists': True,
                'ready': False,
                'status': 'conflicting_symlink',
                'current_target': str(current_target),
            }
        target_path.unlink()
    elif target_path.exists():
        if not force:
            return {
                'source_path': str(source_path),
                'target_path': str(target_path),
                'source_exists': True,
                'target_exists': True,
                'ready': False,
                'status': 'conflicting_path',
            }
        if target_path.is_dir():
            raise IsADirectoryError(
                f'refusing to replace existing directory without manual cleanup: '
                f'{target_path}'
            )
        target_path.unlink()
    target_path.symlink_to(source_path)
    return {
        'source_path': str(source_path),
        'target_path': str(target_path),
        'source_exists': True,
        'target_exists': True,
        'ready': True,
        'status': 'linked',
    }


def _download_file(*, url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=60) as response:
        destination.write_bytes(response.read())


def _count_jsonl_rows(path: Path) -> int:
    return sum(
        1
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    )


def _count_image_files(images_dir: Path) -> int:
    return sum(1 for path in images_dir.iterdir() if path.is_file())
