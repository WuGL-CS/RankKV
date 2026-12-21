import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

_SQUALITY_ROOT = Path(__file__).resolve().parent / "squality" / "v1-3" / "txt"
_MEETINGBANK_HF_ID = "huuuyeah/meetingbank"
_ARXIV_HF_ID = "ccdv/arxiv-summarization"


def _load_longbench_from_local_jsonl(dataset_name: str) -> list[dict] | None:
    root = os.environ.get("RANKKV_LONGBENCH_DIR")
    if not root:
        return None
    path = Path(root).expanduser() / f"{dataset_name}.jsonl"
    with path.open(encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def _load_longbench_from_zip(dataset_name: str) -> list[dict]:
    zip_path = hf_hub_download(repo_id="THUDM/LongBench", repo_type="dataset", filename="data.zip")
    member_name = f"data/{dataset_name}.jsonl"
    records = []
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member_name) as fp:
            for line in fp:
                records.append(json.loads(line.decode("utf-8")))
    return records


def _squality_sample_id(story_uid: str, question_number: int | str) -> str:
    raw = f"squality::{story_uid}::q{question_number}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:48]


def load_squality_dataset(split: str = "test") -> list[dict]:
    """Load vendored SQuALITY v1.3 and expand to (story, question) samples.

    Each sample is LongBench-shaped: context/document, input/question, answers, _id.
    """
    path = _SQUALITY_ROOT / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"SQuALITY split not found: {path}")
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            meta = row.get("metadata") or {}
            story_uid = str(meta.get("uid") or meta.get("passage_id") or "")
            document = row.get("document") or ""
            for q in row.get("questions") or []:
                qnum = q.get("question_number", len(records))
                qtext = (q.get("question_text") or "").strip()
                answers = [
                    str(r.get("response_text") or "").strip()
                    for r in (q.get("responses") or [])
                    if (r.get("response_text") or "").strip()
                ]
                if not document or not qtext or not answers:
                    continue
                sid = _squality_sample_id(story_uid, qnum)
                records.append(
                    {
                        "_id": sid,
                        "id": sid,
                        "context": document,
                        "document": document,
                        "input": qtext,
                        "question": qtext,
                        "answers": answers,
                        "dataset": "squality",
                        "language": "en",
                        "squality_story_uid": story_uid,
                        "squality_question_number": qnum,
                        "squality_split": split,
                    }
                )
    return records


def _booksum_sample_id(idx: int, ctx: str, ans: str) -> str:
    raw = f"booksum_chapter::{idx}::{ctx[:64]}::{ans[:64]}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:48]


def load_booksum_chapter_dataset(
    path: str | Path | None = None,
    *,
    min_context_chars: int = 500,
) -> list[dict]:
    """Load local BookSum chapter JSONL (beacon long-llm conversations format).

    Each row has ``conversations``; longest user turn = chapter, longest assistant = summary.
    """
    path = path or os.environ.get("RANKKV_BOOKSUM_PATH")
    if not path:
        raise ValueError("Set RANKKV_BOOKSUM_PATH to a BookSum JSONL file.")
    src = Path(path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"BookSum chapter file not found: {src}")
    records: list[dict] = []
    with src.open("r", encoding="utf-8") as fp:
        for idx, line in enumerate(fp):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            conv = row.get("conversations") or []
            users: list[str] = []
            assts: list[str] = []
            for turn in conv:
                role = str(turn.get("role") or turn.get("from") or "").lower()
                content = turn.get("content") or turn.get("value") or ""
                if not isinstance(content, str):
                    continue
                if role in {"user", "human"}:
                    users.append(content)
                if role in {"assistant", "gpt"}:
                    assts.append(content)
            if not users or not assts:
                continue
            ctx = max(users, key=len)
            # Strip common wrappers like <Title Start> ... <Title End>
            m = re.search(r"<[^>]+Start>\s*", ctx)
            if m:
                ctx = ctx[m.end() :]
            m2 = re.search(r"<[^>]+End>", ctx)
            if m2:
                ctx = ctx[: m2.start()]
            ctx = ctx.strip()
            ans = max(assts, key=len).strip()
            if len(ctx) < min_context_chars or not ans:
                continue
            sid = _booksum_sample_id(idx, ctx, ans)
            records.append(
                {
                    "_id": sid,
                    "id": sid,
                    "context": ctx,
                    "document": ctx,
                    "input": "",
                    "question": "",
                    "answers": [ans],
                    "dataset": "booksum",
                    "language": "en",
                    "booksum_source": str(src),
                    "booksum_row_index": idx,
                }
            )
    return records


def _meetingbank_sample_id(uid: str, split: str, row_id: int | str) -> str:
    raw = f"meetingbank::{split}::{uid}::{row_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:48]


def load_meetingbank_dataset(
    split: str = "all",
    *,
    hf_home: str | Path | None = None,
) -> list[dict]:
    """Load MeetingBank segment summarization (HF ``huuuyeah/meetingbank``).

    Each sample is LongBench-shaped. ``split`` may be train/validation/test or
    ``all`` (concat; OK for KV-compression eval — RankKV does not train on text).
    """
    if split in {"all", "full", "*"}:
        splits = ("train", "validation", "test")
    elif split in {"train", "validation", "test", "val"}:
        splits = ("validation" if split == "val" else split,)
    else:
        raise ValueError(f"Unsupported MeetingBank split: {split}")

    records: list[dict] = []
    for sp in splits:
        ds = load_dataset(
            _MEETINGBANK_HF_ID,
            split=sp,
            cache_dir=str(Path(hf_home) / "datasets") if hf_home else None,
        )
        for row in ds:
            ctx = (row.get("transcript") or "").strip()
            ans = (row.get("summary") or "").strip()
            if not ctx or not ans:
                continue
            uid = str(row.get("uid") or "")
            rid = row.get("id", len(records))
            sid = _meetingbank_sample_id(uid, sp, rid)
            records.append(
                {
                    "_id": sid,
                    "id": sid,
                    "context": ctx,
                    "document": ctx,
                    "input": "",
                    "question": "",
                    "answers": [ans],
                    "dataset": "meetingbank",
                    "language": "en",
                    "meetingbank_uid": uid,
                    "meetingbank_split": sp,
                    "meetingbank_row_id": rid,
                }
            )
    return records


def _arxiv_sample_id(split: str, row_index: int, article: str, abstract: str) -> str:
    raw = f"arxiv_summ::{split}::{row_index}::{article[:64]}::{abstract[:64]}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:48]


def load_arxiv_summarization_dataset(
    split: str = "test_val",
    *,
    hf_home: str | Path | None = None,
) -> list[dict]:
    """Load ccdv/arxiv-summarization document-level (article → abstract).

    Uses parquet files (no dataset script). Default ``test_val`` = test+validation
    for KV-compression FRI headroom (RankKV does not train on text).
    """
    if split in {"test_val", "test+val", "eval", "all"}:
        # The evaluation pool is the union of test and validation.
        splits = ("test", "validation")
    elif split in {"validation", "test", "val"}:
        splits = ("validation" if split == "val" else split,)
    else:
        raise ValueError(f"Unsupported Arxiv split: {split}")

    file_map = {
        "test": "document/test-00000-of-00001.parquet",
        "validation": "document/validation-00000-of-00001.parquet",
    }
    data_files = {
        sp: hf_hub_download(
            _ARXIV_HF_ID,
            file_map[sp],
            repo_type="dataset",
            cache_dir=str(Path(hf_home) / "hub") if hf_home else None,
        )
        for sp in splits
    }
    ds = load_dataset(
        "parquet", data_files=data_files,
        cache_dir=str(Path(hf_home) / "datasets") if hf_home else None,
    )
    records: list[dict] = []
    for sp in splits:
        for idx, row in enumerate(ds[sp]):
            ctx = (row.get("article") or "").strip()
            ans = (row.get("abstract") or "").strip()
            if not ctx or not ans:
                continue
            sid = _arxiv_sample_id(sp, idx, ctx, ans)
            records.append(
                {
                    "_id": sid,
                    "id": sid,
                    "context": ctx,
                    "document": ctx,
                    "input": "",
                    "question": "",
                    "answers": [ans],
                    "dataset": "arxiv",
                    "language": "en",
                    "arxiv_split": sp,
                    "arxiv_row_index": idx,
                }
            )
    return records


def load_longbench_dataset(dataset_name: str = "hotpotqa", split: str = "test"):
    name = (dataset_name or "").strip().lower()
    if name in {"squality", "squality_v1", "squality_v1_3"}:
        # SQuALITY supports train/dev/test; default test for expansion.
        return load_squality_dataset(split=split if split in {"train", "dev", "test"} else "test")
    if name in {"booksum", "booksum_chapter", "booksum_chapters"}:
        return load_booksum_chapter_dataset()
    if name in {"meetingbank", "meeting_bank", "meeting-bank"}:
        # Default: all splits for long-ctx eligible scale; no training leakage for RankKV.
        mb_split = split if split in {"train", "validation", "test", "val", "all"} else "all"
        if split == "test":
            # run_headroom default split=test → treat as all for MeetingBank pool size.
            mb_split = "all"
        return load_meetingbank_dataset(split=mb_split)
    if name in {"arxiv", "arxiv_summarization", "arxiv-summarization", "ccdv_arxiv"}:
        ax_split = split if split in {"train", "validation", "test", "val", "test_val", "all"} else "test_val"
        if split == "test":
            # run_headroom default → test+val pool for long-ctx scale.
            ax_split = "test_val"
        return load_arxiv_summarization_dataset(split=ax_split)
    if split != "test":
        raise ValueError("LongBench loader currently supports only split='test'")
    local = _load_longbench_from_local_jsonl(name)
    if local is not None:
        return local
    return _load_longbench_from_zip(name)


def load_longbench_samples(n: int = 20, dataset_name: str = "hotpotqa", split: str = "test"):
    dataset = load_longbench_dataset(dataset_name=dataset_name, split=split)
    limit = min(n, len(dataset))
    return [dataset[idx] for idx in range(limit)]


def get_context_text(sample: dict) -> str:
    return sample.get("context") or sample.get("document") or sample.get("passage") or sample.get("input") or ""


def get_question_text(sample: dict) -> str:
    return sample.get("question") or sample.get("input") or sample.get("query") or ""


def get_answers(sample: dict) -> list[str]:
    answers = sample.get("answers")
    if answers is None:
        answer = sample.get("answer")
        if answer is None:
            return []
        if isinstance(answer, (list, tuple)):
            return [str(item) for item in answer]
        return [str(answer)]
    if isinstance(answers, str):
        return [answers]
    return [str(item) for item in answers]


def get_sample_id(sample: dict, default: str | None = None) -> str:
    sample_id = sample.get("_id") or sample.get("id") or sample.get("sample_id")
    if sample_id is None:
        if default is None:
            raise KeyError("Sample does not contain a supported id field")
        return default
    return str(sample_id)


def summarize_sample(sample: dict) -> dict:
    context = get_context_text(sample)
    return {
        "keys": list(sample.keys()),
        "context_length": len(context),
        "has_answers": bool(get_answers(sample)),
    }
