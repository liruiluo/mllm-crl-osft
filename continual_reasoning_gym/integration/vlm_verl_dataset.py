from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import random
from typing import Any


ParquetWriter = Callable[[Sequence[dict[str, Any]], Path], None]


@dataclass(frozen=True)
class VisuLogicVerlPrepareResult:
    out_dir: Path
    train_path: Path
    val_path: Path
    manifest_path: Path
    train_count: int
    val_count: int
    total_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            'out_dir': str(self.out_dir),
            'train_path': str(self.train_path),
            'val_path': str(self.val_path),
            'manifest_path': str(self.manifest_path),
            'train_count': self.train_count,
            'val_count': self.val_count,
            'total_count': self.total_count,
        }


def convert_visulogic_record_to_verl_row(
    record: dict[str, Any],
    *,
    image_root: Path,
    image_uri_root: str | None = None,
    row_index: int = 0,
    split: str = 'train',
    strict_images: bool = True,
    source_path: Path | None = None,
) -> dict[str, Any]:
    image_refs, text_parts = extract_visulogic_message_parts(record)
    if not image_refs:
        raise ValueError(f'VisuLogic row {row_index} has no image reference')
    question = str(record.get('question') or '').strip()
    prompt_text = '\n'.join(part for part in text_parts if part.strip())
    if not prompt_text:
        prompt_text = question
    if not prompt_text:
        raise ValueError(f'VisuLogic row {row_index} has no prompt text')

    image_payloads = [
        {'image': build_image_uri(ref, image_root, image_uri_root)}
        for ref in image_refs
    ]
    if strict_images:
        missing = [
            ref for ref in image_refs
            if not resolve_image_file(ref, image_root).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f'VisuLogic row {row_index} has missing image files: {missing}'
            )

    answer = str(record.get('answer') or '').strip().upper()
    if answer not in {'A', 'B', 'C', 'D'}:
        raise ValueError(
            f'VisuLogic row {row_index} has invalid answer: {answer!r}'
        )
    record_id = str(record.get('id') or row_index)
    return {
        'data_source': 'visulogic',
        'prompt': [
            {
                'role': 'user',
                'content': '<image>\n' * len(image_refs) + prompt_text,
            }
        ],
        'images': image_payloads,
        'ability': 'vlm_logic',
        'reward_model': {'style': 'rule', 'ground_truth': answer},
        'extra_info': {
            'id': record_id,
            'index': row_index,
            'split': split,
            'answer': answer,
            'question': question,
            'task_family': 'visulogic',
            'image_refs': image_refs,
            'image_uris': [item['image'] for item in image_payloads],
            'source_path': str(source_path) if source_path is not None else '',
        },
    }


def extract_visulogic_message_parts(
    record: dict[str, Any],
) -> tuple[list[str], list[str]]:
    raw_message = record.get('message')
    if raw_message is None:
        raise ValueError('VisuLogic record is missing message')
    messages = json.loads(raw_message) if isinstance(raw_message, str) else raw_message
    if not isinstance(messages, list):
        raise ValueError('VisuLogic message must be a JSON list')

    image_refs: list[str] = []
    text_parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError('VisuLogic message item must be an object')
        content = message.get('content', [])
        if isinstance(content, str):
            text_parts.append(content)
            continue
        if not isinstance(content, list):
            raise ValueError('VisuLogic message content must be string or list')
        for part in content:
            if not isinstance(part, dict):
                raise ValueError('VisuLogic content item must be an object')
            part_type = part.get('type')
            if part_type == 'image':
                image = part.get('image')
                if not image:
                    raise ValueError('VisuLogic image content is missing image')
                image_refs.append(str(image))
            elif part_type == 'text':
                text = part.get('text')
                if text:
                    text_parts.append(str(text))
    return image_refs, text_parts


def resolve_image_file(image_ref: str, image_root: Path) -> Path:
    if image_ref.startswith(('file://', 'http://', 'https://')):
        raise ValueError(
            'strict local image checks require relative or absolute paths, '
            f'got {image_ref!r}'
        )
    image_path = Path(image_ref)
    if image_path.is_absolute():
        return image_path
    relative = strip_image_root_prefix(image_ref, image_root)
    return image_root / Path(relative)


def build_image_uri(
    image_ref: str,
    image_root: Path,
    image_uri_root: str | None = None,
) -> str:
    if image_ref.startswith(('file://', 'http://', 'https://')):
        return image_ref
    if image_uri_root:
        relative = strip_image_root_prefix(image_ref, image_root)
        return join_uri(image_uri_root, relative)
    image_file = resolve_image_file(image_ref, image_root)
    if image_file.is_absolute():
        return image_file.as_uri()
    return image_file.resolve().as_uri()


def strip_image_root_prefix(image_ref: str, image_root: Path) -> str:
    path = PurePosixPath(image_ref)
    parts = path.parts
    if parts and parts[0] == image_root.name:
        return str(PurePosixPath(*parts[1:]))
    return str(path)


def join_uri(root: str, relative_path: str) -> str:
    return f'{root.rstrip("/")}/{relative_path.lstrip("/")}'


def iter_visulogic_verl_rows(
    input_jsonl: Path,
    *,
    image_root: Path,
    image_uri_root: str | None = None,
    strict_images: bool = True,
    max_rows: int | None = None,
) -> Iterable[dict[str, Any]]:
    with input_jsonl.open(encoding='utf-8') as handle:
        for row_index, line in enumerate(handle):
            if max_rows is not None and row_index >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            yield convert_visulogic_record_to_verl_row(
                record,
                image_root=image_root,
                image_uri_root=image_uri_root,
                row_index=row_index,
                strict_images=strict_images,
                source_path=input_jsonl,
            )


def split_verl_rows(
    rows: Sequence[dict[str, Any]],
    *,
    val_ratio: float = 0.02,
    val_size: int | None = None,
    seed: int = 20260430,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not rows:
        raise ValueError('cannot split an empty VisuLogic VERL dataset')
    if val_size is None:
        val_count = int(round(len(rows) * val_ratio))
        if val_ratio > 0 and val_count == 0 and len(rows) > 1:
            val_count = 1
    else:
        val_count = val_size
    val_count = max(0, min(val_count, max(len(rows) - 1, 0)))
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    val_indices = set(indices[:val_count])
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        target = val_rows if index in val_indices else train_rows
        split = 'val' if index in val_indices else 'train'
        target.append(with_split(row, split))
    return train_rows, val_rows


def with_split(row: dict[str, Any], split: str) -> dict[str, Any]:
    copied = dict(row)
    extra_info = dict(copied.get('extra_info') or {})
    extra_info['split'] = split
    copied['extra_info'] = extra_info
    return copied


def prepare_visulogic_verl_dataset(
    *,
    input_jsonl: Path,
    image_root: Path,
    out_dir: Path,
    image_uri_root: str | None = None,
    val_ratio: float = 0.02,
    val_size: int | None = None,
    seed: int = 20260430,
    strict_images: bool = True,
    max_rows: int | None = None,
    parquet_writer: ParquetWriter | None = None,
) -> VisuLogicVerlPrepareResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(
        iter_visulogic_verl_rows(
            input_jsonl,
            image_root=image_root,
            image_uri_root=image_uri_root,
            strict_images=strict_images,
            max_rows=max_rows,
        )
    )
    train_rows, val_rows = split_verl_rows(
        rows,
        val_ratio=val_ratio,
        val_size=val_size,
        seed=seed,
    )
    writer = parquet_writer or write_verl_parquet_rows
    train_path = out_dir / 'train.parquet'
    val_path = out_dir / 'val.parquet'
    writer(train_rows, train_path)
    writer(val_rows, val_path)
    manifest_path = out_dir / 'manifest.json'
    result = VisuLogicVerlPrepareResult(
        out_dir=out_dir,
        train_path=train_path,
        val_path=val_path,
        manifest_path=manifest_path,
        train_count=len(train_rows),
        val_count=len(val_rows),
        total_count=len(rows),
    )
    manifest = result.to_dict() | {
        'input_jsonl': str(input_jsonl),
        'image_root': str(image_root),
        'image_uri_root': image_uri_root or '',
        'val_ratio': val_ratio,
        'val_size': val_size,
        'seed': seed,
        'strict_images': strict_images,
        'max_rows': max_rows,
        'data_source': 'visulogic',
        'framework': 'verl',
        'taxonomy': 'VLM vanilla-multitask',
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return result


def write_verl_parquet_rows(rows: Sequence[dict[str, Any]], path: Path) -> None:
    try:
        import datasets
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            'writing VERL parquet requires the datasets/pyarrow stack; '
            'run this inside the VERL training container or install datasets'
        ) from exc
    dataset = datasets.Dataset.from_list(list(rows))
    dataset.to_parquet(str(path))


def run_visulogic_verl_dataset_self_test() -> dict[str, object]:
    records = [
        {
            'id': '00000',
            'question': 'Question A?\nA: A\nB: B\nC: C\nD: D',
            'answer': 'D',
            'message': json.dumps(
                [
                    {
                        'role': 'user',
                        'content': [
                            {'type': 'image', 'image': 'images/00000.png'},
                            {'type': 'text', 'text': 'Question A?'},
                        ],
                    }
                ]
            ),
        },
        {
            'id': '00001',
            'question': 'Question B?\nA: A\nB: B\nC: C\nD: D',
            'answer': 'B',
            'message': json.dumps(
                [
                    {
                        'role': 'user',
                        'content': [
                            {'type': 'image', 'image': 'images/00001.png'},
                            {'type': 'text', 'text': 'Question B?'},
                        ],
                    }
                ]
            ),
        },
    ]
    image_root = Path('/workspace/external-data/VisuLogic-Train/images')
    rows = [
        convert_visulogic_record_to_verl_row(
            record,
            image_root=image_root,
            image_uri_root='file:///workspace/external-data/VisuLogic-Train/images',
            row_index=index,
            strict_images=False,
        )
        for index, record in enumerate(records)
    ]
    train_rows, val_rows = split_verl_rows(rows, val_ratio=0.5, seed=1)
    sample = train_rows[0] if train_rows else val_rows[0]
    checks = {
        'has_prompt': bool(sample.get('prompt')),
        'has_image_placeholder': '<image>' in sample['prompt'][0]['content'],
        'has_image_uri': sample['images'][0]['image'].startswith('file://'),
        'has_reward_ground_truth': sample['reward_model']['ground_truth'] in {
            'A',
            'B',
            'C',
            'D',
        },
        'split_counts': [len(train_rows), len(val_rows)],
    }
    passed = all(
        value if isinstance(value, bool) else bool(value)
        for value in checks.values()
    )
    return {'passed': passed, 'checks': checks, 'sample': sample}
