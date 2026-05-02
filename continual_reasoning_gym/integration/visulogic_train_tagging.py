from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any


TAG_SOURCE_KIND = 'train_solution_keyword_heuristic_v1'
VISULOGIC_REASONING_TAGS = (
    'Quantitative Reasoning',
    'Spatial Reasoning',
    'Positional Reasoning',
    'Attribute Reasoning',
    'Stylistic Reasoning',
    'Other',
)
TAG_PATTERN_WEIGHTS: dict[str, tuple[tuple[str, float], ...]] = {
    'Spatial Reasoning': (
        (r'\bspatial\b', 5.0),
        (r'\bthree[- ]dimensional\b', 4.0),
        (r'\b3d\b', 4.0),
        (r'\bpolyhedron\b', 4.0),
        (r'\bcross[- ]section', 4.0),
        (r'\bnet of\b', 4.0),
        (r'\bfold(?:ed|ing)?\b', 3.0),
        (r'\bunfold(?:ed|ing)?\b', 3.0),
        (r'\bsolid shape\b', 3.0),
        (r'\bsurface layout\b', 3.0),
        (r'\bexterior surface\b', 3.0),
        (r'\northographic view', 3.0),
        (r'\bviews? of (?:the )?(?:3d|given)', 3.0),
        (r'\bassembly\b', 2.5),
        (r'\bcombine(?:d|s|ing)?\b', 1.5),
        (r'\bcube(?:s)?\b', 1.5),
        (r'\bprism\b', 1.5),
    ),
    'Quantitative Reasoning': (
        (r'\bquantitative\b', 5.0),
        (r'\bquantity\b', 4.0),
        (r'\bnumerical pattern\b', 4.0),
        (r'\bnumber of\b', 4.0),
        (r'\bcount(?:s|ing)?\b', 3.5),
        (r'\bhow many\b', 3.5),
        (r'\btotal number\b', 3.0),
        (r'\bodd number\b', 2.5),
        (r'\beven number\b', 2.5),
        (r'\bsum\b', 2.0),
        (r'\bdifference\b', 2.0),
        (r'\bplus\b', 1.5),
        (r'\bminus\b', 1.5),
        (r'\barea\b', 1.5),
        (r'\bsides?\b', 1.0),
        (r'\bfaces?\b', 1.0),
        (r'\bintersection(?:s)?\b', 1.0),
    ),
    'Positional Reasoning': (
        (r'\bpositional\b', 5.0),
        (r'\bposition(?:s|al)?\b', 4.0),
        (r'\bplacement\b', 3.0),
        (r'\barrangement\b', 2.5),
        (r'\borientation\b', 2.5),
        (r'\bdirection\b', 2.0),
        (r'\bclockwise\b', 2.0),
        (r'\bcounterclockwise\b', 2.0),
        (r'\brotate(?:d|s|ing)?\b', 1.5),
        (r'\brotation\b', 1.5),
        (r'\btranslat(?:e|ed|ion|ing)?\b', 1.5),
        (r'\bmove(?:s|d|ment|ing)?\b', 1.0),
        (r'\bleft\b', 0.7),
        (r'\bright\b', 0.7),
        (r'\btop\b', 0.7),
        (r'\bbottom\b', 0.7),
        (r'\brow\b', 0.5),
        (r'\bcolumn\b', 0.5),
        (r'\baxis\b', 0.5),
    ),
    'Attribute Reasoning': (
        (r'\battribute\b', 5.0),
        (r'\bpropert(?:y|ies)\b', 4.0),
        (r'\bcharacteristic(?:s)?\b', 2.5),
        (r'\bsymmetr(?:y|ical|ic)\b', 2.5),
        (r'\bcolor(?:s)?\b', 2.0),
        (r'\bline of symmetry\b', 2.0),
        (r'\benclosed\b', 1.5),
        (r'\bclosed\b', 1.0),
        (r'\bopen\b', 1.0),
        (r'\bblack\b', 0.5),
        (r'\bwhite\b', 0.5),
        (r'\bshaded\b', 0.5),
    ),
    'Stylistic Reasoning': (
        (r'\bstylistic\b', 5.0),
        (r'\bstyle pattern\b', 4.0),
        (r'\bstyle\b', 3.0),
        (r'\bfilling pattern\b', 3.0),
        (r'\bline style\b', 3.0),
        (r'\bdashed\b', 2.0),
        (r'\bsolid line\b', 2.0),
        (r'\bblank\b', 0.8),
        (r'\bfilled\b', 0.8),
        (r'\bshading\b', 0.8),
    ),
}
TAG_PRIORITY = {
    tag: index
    for index, tag in enumerate(
        (
            'Spatial Reasoning',
            'Quantitative Reasoning',
            'Positional Reasoning',
            'Attribute Reasoning',
            'Stylistic Reasoning',
            'Other',
        )
    )
}


@dataclass(frozen=True)
class VisuLogicTrainTagDraft:
    row_id: str
    tag: str
    confidence: float
    scores: dict[str, float]
    evidence: dict[str, list[str]]
    source_kind: str = TAG_SOURCE_KIND

    def to_record(self) -> dict[str, object]:
        return {
            'id': self.row_id,
            'tag': self.tag,
            'confidence': self.confidence,
            'source_kind': self.source_kind,
            'scores': self.scores,
            'evidence': self.evidence,
        }


@dataclass(frozen=True)
class VisuLogicTrainTagMapResult:
    solution_jsonl: Path
    out_jsonl: Path
    manifest_path: Path
    train_jsonl: Path | None
    total_solution_rows: int
    unique_id_count: int
    train_row_count: int | None
    tag_counts: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            'solution_jsonl': str(self.solution_jsonl),
            'out_jsonl': str(self.out_jsonl),
            'manifest_path': str(self.manifest_path),
            'train_jsonl': str(self.train_jsonl) if self.train_jsonl else '',
            'total_solution_rows': self.total_solution_rows,
            'unique_id_count': self.unique_id_count,
            'train_row_count': self.train_row_count,
            'tag_counts': dict(self.tag_counts),
        }


def classify_visulogic_train_solution(record: dict[str, Any]) -> VisuLogicTrainTagDraft:
    row_id = str(record.get('id') or '').strip()
    if not row_id:
        raise ValueError('VisuLogic solution row is missing id')
    text = '\n'.join(
        str(record.get(field) or '')
        for field in ('question', 'solution')
    ).lower()
    scores: dict[str, float] = {}
    evidence: dict[str, list[str]] = {}
    for tag, patterns in TAG_PATTERN_WEIGHTS.items():
        tag_score = 0.0
        tag_evidence: list[str] = []
        for pattern, weight in patterns:
            matches = re.findall(pattern, text)
            if not matches:
                continue
            tag_score += weight * len(matches)
            tag_evidence.append(pattern)
        scores[tag] = round(tag_score, 3)
        evidence[tag] = tag_evidence

    best_tag = max(
        scores,
        key=lambda tag: (scores[tag], -TAG_PRIORITY[tag]),
    )
    if scores[best_tag] <= 0:
        best_tag = 'Other'
        confidence = 0.0
    else:
        score_values = sorted(scores.values(), reverse=True)
        best_score = score_values[0]
        second_score = score_values[1] if len(score_values) > 1 else 0.0
        confidence = round((best_score - second_score) / max(best_score, 1.0), 4)
    return VisuLogicTrainTagDraft(
        row_id=row_id,
        tag=best_tag,
        confidence=confidence,
        scores=scores,
        evidence=evidence,
    )


def draft_visulogic_train_tag_map(
    *,
    solution_jsonl: Path,
    out_jsonl: Path,
    train_jsonl: Path | None = None,
    manifest_path: Path | None = None,
    force: bool = False,
    allow_missing_train_ids: bool = False,
) -> VisuLogicTrainTagMapResult:
    if not solution_jsonl.is_file():
        raise FileNotFoundError(f'missing VisuLogic solution jsonl: {solution_jsonl}')
    if train_jsonl is not None and not train_jsonl.is_file():
        raise FileNotFoundError(f'missing VisuLogic train jsonl: {train_jsonl}')
    if out_jsonl.exists() and not force:
        raise FileExistsError(f'output already exists; pass force=True: {out_jsonl}')
    resolved_manifest_path = manifest_path or out_jsonl.with_suffix('.manifest.json')
    if resolved_manifest_path.exists() and not force:
        raise FileExistsError(
            f'manifest already exists; pass force=True: {resolved_manifest_path}'
        )

    drafts_by_id: dict[str, VisuLogicTrainTagDraft] = {}
    duplicate_ids: list[str] = []
    duplicate_conflicts: list[dict[str, object]] = []
    total_solution_rows = 0
    with solution_jsonl.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            total_solution_rows += 1
            draft = classify_visulogic_train_solution(json.loads(line))
            prior = drafts_by_id.get(draft.row_id)
            if prior is None:
                drafts_by_id[draft.row_id] = draft
                continue
            duplicate_ids.append(draft.row_id)
            if prior.tag != draft.tag:
                duplicate_conflicts.append(
                    {
                        'id': draft.row_id,
                        'kept': prior.to_record(),
                        'discarded': draft.to_record(),
                    }
                )
            if draft.confidence > prior.confidence:
                drafts_by_id[draft.row_id] = draft

    train_ids = load_visulogic_train_ids(train_jsonl) if train_jsonl else None
    missing_train_ids: list[str] = []
    extra_solution_ids: list[str] = []
    ordered_ids: list[str]
    if train_ids is None:
        ordered_ids = list(drafts_by_id)
    else:
        ordered_ids = train_ids
        train_id_set = set(train_ids)
        missing_train_ids = [row_id for row_id in train_ids if row_id not in drafts_by_id]
        extra_solution_ids = [
            row_id for row_id in drafts_by_id
            if row_id not in train_id_set
        ]
        if missing_train_ids and not allow_missing_train_ids:
            sample = ', '.join(missing_train_ids[:10])
            raise ValueError(
                'VisuLogic solution tag draft is missing train ids: '
                f'{len(missing_train_ids)} missing; sample ids: {sample}'
            )

    records = [
        drafts_by_id[row_id].to_record()
        for row_id in ordered_ids
        if row_id in drafts_by_id
    ]
    tag_counts = dict(Counter(str(record['tag']) for record in records))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    resolved_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')

    manifest = {
        'schema': 'visulogic_train_tag_map_manifest_v1',
        'source_kind': TAG_SOURCE_KIND,
        'solution_jsonl': str(solution_jsonl),
        'train_jsonl': str(train_jsonl) if train_jsonl else '',
        'out_jsonl': str(out_jsonl),
        'official_row_level_labels': False,
        'uses_eval_or_staged_labels': False,
        'safe_from_eval_leakage': True,
        'coverage_complete_for_train_jsonl': not missing_train_ids,
        'heuristic_tags_require_result_reporting': True,
        'total_solution_rows': total_solution_rows,
        'unique_solution_ids': len(drafts_by_id),
        'train_row_count': len(train_ids) if train_ids is not None else None,
        'written_count': len(records),
        'duplicate_ids': sorted(set(duplicate_ids)),
        'duplicate_conflicts_sample': duplicate_conflicts[:20],
        'missing_train_ids_sample': missing_train_ids[:20],
        'extra_solution_ids_sample': extra_solution_ids[:20],
        'tag_counts': tag_counts,
        'confidence_summary': summarize_confidence(records),
    }
    resolved_manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return VisuLogicTrainTagMapResult(
        solution_jsonl=solution_jsonl,
        out_jsonl=out_jsonl,
        manifest_path=resolved_manifest_path,
        train_jsonl=train_jsonl,
        total_solution_rows=total_solution_rows,
        unique_id_count=len(drafts_by_id),
        train_row_count=len(train_ids) if train_ids is not None else None,
        tag_counts=tag_counts,
    )


def load_visulogic_train_ids(train_jsonl: Path) -> list[str]:
    train_ids: list[str] = []
    with train_jsonl.open(encoding='utf-8') as handle:
        for row_index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            train_ids.append(str(record.get('id') or row_index))
    if len(train_ids) != len(set(train_ids)):
        duplicates = [
            row_id for row_id, count in Counter(train_ids).items()
            if count > 1
        ]
        raise ValueError(f'VisuLogic train jsonl has duplicate ids: {duplicates[:10]}')
    return train_ids


def summarize_confidence(records: list[dict[str, object]]) -> dict[str, int]:
    buckets = Counter()
    for record in records:
        confidence = float(record.get('confidence') or 0.0)
        if confidence >= 0.75:
            buckets['>=0.75'] += 1
        elif confidence >= 0.5:
            buckets['0.50-0.75'] += 1
        elif confidence > 0:
            buckets['0.00-0.50'] += 1
        else:
            buckets['0.00'] += 1
    return dict(buckets)


def run_visulogic_train_tagging_self_test() -> dict[str, object]:
    samples = [
        {
            'id': 'q',
            'question': 'Which option has the right number?',
            'solution': 'Count the number of sides; the numerical pattern increases.',
            'expected': 'Quantitative Reasoning',
        },
        {
            'id': 's',
            'question': 'Which net folds into the cube?',
            'solution': 'This is a spatial reconstruction of a 3D polyhedron.',
            'expected': 'Spatial Reasoning',
        },
        {
            'id': 'p',
            'question': 'Choose the next figure.',
            'solution': 'The element moves clockwise, so the next position is right.',
            'expected': 'Positional Reasoning',
        },
    ]
    results = [
        classify_visulogic_train_solution(sample)
        for sample in samples
    ]
    checks = {
        sample['id']: result.tag == sample['expected']
        for sample, result in zip(samples, results, strict=True)
    }
    return {
        'passed': all(checks.values()),
        'checks': checks,
        'records': [result.to_record() for result in results],
    }
