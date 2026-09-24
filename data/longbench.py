import hashlib
import json
import re
import zipfile
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

_SQUALITY_ROOT = Path(__file__).resolve().parent / "squality" / "v1-3" / "txt"
_BOOKSUM_DEFAULT = Path("/data/models/beacon-self-trained/data/long-llm/booksum/test.16K.json")
_MEETINGBANK_HF_HOME = Path(__file__).resolve().parent / "meetingbank" / "hf_cache"
_MEETINGBANK_HF_ID = "huuuyeah/meetingbank"
# ccdv/arxiv-summarization document-level (article → abstract); scout cache preferred.
_ARXIV_HF_HOME = Path(__file__).resolve().parent / "_hf_scout_cache"
_ARXIV_HF_ID = "ccdv/arxiv-summarization"
_LOCAL_LONGBENCH_DIRS = (
    Path("/data/datasets/longBench"),
    Path("/data/datasets/longbench"),
)


def _load_longbench_from_local_jsonl(dataset_name: str) -> list[dict] | None:
    for root in _LOCAL_LONGBENCH_DIRS:
        path = root / f"{dataset_name}.jsonl"
        if not path.is_file():
            continue
        records: list[dict] = []
        with path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    return None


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
    src = Path(path) if path else _BOOKSUM_DEFAULT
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
    import os

    cache_home = Path(hf_home) if hf_home else _MEETINGBANK_HF_HOME
    cache_home.mkdir(parents=True, exist_ok=True)
    # Force local cache (do not inherit a broken global HF_HOME).
    os.environ["HF_HOME"] = str(cache_home)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # Prefer offline when hub snapshot already present.
    hub_snap = cache_home / "hub" / "datasets--huuuyeah--meetingbank" / "snapshots"
    if hub_snap.is_dir() and any(hub_snap.iterdir()):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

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
            cache_dir=str(cache_home / "datasets"),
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
    import os

    cache_home = Path(hf_home) if hf_home else _ARXIV_HF_HOME
    cache_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_home)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    hub_snap = cache_home / "hub" / "datasets--ccdv--arxiv-summarization" / "snapshots"
    if hub_snap.is_dir() and any(hub_snap.iterdir()):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    if split in {"test_val", "test+val", "eval", "all"}:
        # train is huge; H0 uses test+validation only.
        splits = ("test", "validation")
    elif split in {"train", "validation", "test", "val"}:
        splits = ("validation" if split == "val" else split,)
    else:
        raise ValueError(f"Unsupported Arxiv split: {split}")

    file_map = {
        "test": "document/test-00000-of-00001.parquet",
        "validation": "document/validation-00000-of-00001.parquet",
    }
    snap_dir = None
    if hub_snap.is_dir():
        snaps = sorted(p for p in hub_snap.iterdir() if p.is_dir())
        if snaps:
            snap_dir = snaps[-1]
    data_files: dict[str, str] = {}
    for sp in splits:
        local_parquet = (snap_dir / file_map[sp]) if snap_dir is not None else None
        if local_parquet is not None and local_parquet.is_file():
            data_files[sp] = str(local_parquet)
            continue
        try:
            data_files[sp] = hf_hub_download(
                _ARXIV_HF_ID,
                file_map[sp],
                repo_type="dataset",
                local_files_only=True,
            )
        except Exception:
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("HF_DATASETS_OFFLINE", None)
            data_files[sp] = hf_hub_download(
                _ARXIV_HF_ID,
                file_map[sp],
                repo_type="dataset",
            )

    ds = load_dataset("parquet", data_files=data_files)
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
        raise ValueError("LongBench Phase 0 loader currently supports only split='test'")
    local = _load_longbench_from_local_jsonl(name)
    if local is not None:
        return local
    try:
        return load_dataset("THUDM/LongBench", dataset_name, split=split)
    except Exception as exc:
        # HF script datasets / network failures → zip fallback (then re-raise if zip missing).
        try:
            return _load_longbench_from_zip(dataset_name)
        except Exception:
            raise exc from None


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
