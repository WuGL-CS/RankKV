"""OpenAI-compatible chat judge for claim-level AB metrics."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

from eval.judge_env import require_judge_config

# HKUST DeepSeek-V4-Pro gateway notes (benchmarked 2026-05-31):
#   - Non-streaming buffers the WHOLE generation server-side; for judge-sized prompts
#     (>=5k chars) the client sees 0 bytes for >180s and curl times out (rc=28).
#     FIX: stream=true (SSE) -> first byte in ~5-7s; a 4.5k-ctx call completes in ~73s.
#   - The gateway also has intermittent 0-byte cold-start stalls (~1/8 even for tiny pings).
#     FIX: curl --speed-limit 1 --speed-time RANKKV_JUDGE_STALL_SEC abandons a stalled
#     connection fast so the retry loop can use a fresh one.
#   - DeepSeek-V4-Pro is a REASONING model: it streams reasoning_content first and only
#     emits the answer in `content` AFTER thinking finishes. The claim-decomposition judge
#     needs a few thousand reasoning tokens, so a small max_tokens is exhausted mid-thought
#     and `content` stays empty. FIX: keep max_tokens large (default 8192).
# Streaming is the default transport. Override with RANKKV_JUDGE_STREAM=0.
# Lite mode (default): truncated context + 3 scores only — fits reasoning models.
DEFAULT_MAX_TOKENS_FULL = int(os.environ.get("RANKKV_JUDGE_MAX_TOKENS", "8192"))
# Reasoning models need headroom to finish JSON in `content` after thinking.
DEFAULT_MAX_TOKENS_LITE = int(os.environ.get("RANKKV_JUDGE_MAX_TOKENS_LITE", "8192"))
MAX_MAX_TOKENS_LITE = int(os.environ.get("RANKKV_JUDGE_MAX_TOKENS_LITE_CAP", "16384"))


def judge_mode() -> str:
    """lite (default) | full — lite avoids claim-decomposition (runaway reasoning)."""
    return os.environ.get("RANKKV_JUDGE_MODE", "lite").strip().lower()


def _max_tokens_for_mode() -> int:
    return DEFAULT_MAX_TOKENS_LITE if judge_mode() == "lite" else DEFAULT_MAX_TOKENS_FULL


def _is_max_completion_tokens_model(model: str) -> bool:
    """OpenAI-style reasoning/chat models (e.g. gpt-5.3-chat) reject max_tokens and temperature=0."""
    m = (model or "").strip().lower()
    if not m:
        return False
    extra = os.environ.get("RANKKV_JUDGE_MAX_COMPLETION_MODELS", "")
    needles = ["gpt-5", "gpt5", "o3-mini", "o4-mini"]
    needles.extend(x.strip().lower() for x in extra.split(",") if x.strip())
    return any(n in m for n in needles)


def _token_limit_field(model: str) -> str:
    return "max_completion_tokens" if _is_max_completion_tokens_model(model) else "max_tokens"


def _set_token_limit(body: dict[str, Any], model: str, n: int) -> None:
    body.pop("max_tokens", None)
    body.pop("max_completion_tokens", None)
    body[_token_limit_field(model)] = int(n)


def _get_token_limit(body: dict[str, Any], model: str) -> int:
    key = _token_limit_field(model)
    if body.get(key) is not None:
        return int(body[key])
    for alt in ("max_tokens", "max_completion_tokens"):
        if body.get(alt) is not None:
            return int(body[alt])
    return _max_tokens_for_mode()


def _apply_model_defaults(body: dict[str, Any], model: str) -> None:
    if _is_max_completion_tokens_model(model):
        body.pop("temperature", None)
    else:
        body["temperature"] = 0


def _build_judge_chat_body(
    *,
    model: str,
    messages: list[dict[str, str]],
    mode: str | None,
    lite: bool,
) -> dict[str, Any]:
    limit = (
        _max_tokens_for_mode()
        if mode is None
        else (DEFAULT_MAX_TOKENS_LITE if lite else DEFAULT_MAX_TOKENS_FULL)
    )
    body: dict[str, Any] = {"model": model, "messages": messages}
    _apply_model_defaults(body, model)
    _set_token_limit(body, model, limit)
    # GLM-5.2 / similar campus reasoning models: disable thinking so JSON lands in content
    # without a 3–6 min reasoner loop on long Gov summaries.
    think = os.environ.get("RANKKV_JUDGE_ENABLE_THINKING", "").strip().lower()
    ml = (model or "").strip().lower()
    if think in {"0", "false", "no"} or (think != "1" and "glm-5.2" in ml):
        body["enable_thinking"] = False
    return body


JUDGE_SYSTEM = """You are a strict factual evaluator for long-context QA/summarization.
Output ONLY valid JSON (no markdown fences).

THREE METRICS (do not conflate them):
1) JudgeValid_holistic (骨, skeleton): direction & logic vs the QUESTION — on-topic, coherent, answers what was asked.
   NOT the same as reference fact recall. Use [0,1] in 0.05 steps (e.g. 0.35, 0.70). Avoid only 0.00 or 1.00.
   Anchors: 0.00=refusal/off-topic/degenerate; 0.25=mostly off-topic; 0.50=partially on-topic or weak logic;
   0.75=on-topic with minor gaps; 1.00=clearly on-topic and logically sound.
2) reference_coverage → used to compute JudgeFactRecall (肉): how well prediction covers REFERENCE facts.
3) prediction_claims verdicts vs CONTEXT only → used to compute JudgeUnsupported (幻觉): contradicted or
   not_enough_info = unsupported by context (never use reference to excuse invented facts).

Rules:
- Split reference into atomic factual claims (reference_claims).
- Split prediction into atomic factual claims (prediction_claims).
- For each reference claim: coverage = covered | partial | not.
- For each prediction claim: verdict vs CONTEXT only = supported | contradicted | not_enough_info
  with short context_evidence quote.
- Be deterministic and conservative.
"""

JUDGE_USER_TEMPLATE = """Question:
{question}

Context (may be truncated):
{context}

Reference (gold answer):
{reference}

Prediction:
{prediction}

Return JSON:
{{
  "JudgeValid_holistic": <float 0-1 with 0.05 steps>,
  "validity_rationale": "<string>",
  "reference_claims": [
    {{"text": "...", "coverage": "covered|partial|not", "evidence_in_prediction": "..."}}
  ],
  "prediction_claims": [
    {{"text": "...", "verdict": "supported|contradicted|not_enough_info", "context_evidence": "..."}}
  ]
}}"""

JUDGE_SYSTEM_BATCH = """You are a strict factual evaluator for long-context QA/summarization.
Output ONLY valid JSON (no markdown fences). Method labels are for routing only — score each method INDEPENDENTLY.

THREE METRICS per method (do not conflate):
1) JudgeValid_holistic (骨): direction/logic vs QUESTION — on-topic & coherent. [0,1] in 0.05 steps; not only 0/1.
2) reference_coverage (肉 input): covered|partial|not per reference claim — program aggregates JudgeFactRecall.
3) prediction_claims vs CONTEXT only (幻觉 input): supported|contradicted|not_enough_info — program aggregates JudgeUnsupported.

Rules:
- Parse reference_claims ONCE from the gold reference.
- For EACH method: JudgeValid_holistic + reference_coverage (same order as reference_claims) + prediction_claims.
- Scores for M1/M2/M3 are ABSOLUTE; do not normalize across methods.
- Be deterministic and conservative.
"""

JUDGE_USER_TEMPLATE_BATCH = """Question:
{question}

Context (shared by all methods; may be truncated):
{context}

Reference (gold answer; shared):
{reference}

{predictions_block}

Return JSON:
{{
  "reference_claims": [{{"text": "..."}}],
  "methods": {{
    "<method_label>": {{
      "JudgeValid_holistic": <float 0-1 with 0.05 steps>,
      "validity_rationale": "<string>",
      "reference_coverage": [
        {{"coverage": "covered|partial|not", "evidence_in_prediction": "..."}}
      ],
      "prediction_claims": [
        {{"text": "...", "verdict": "supported|contradicted|not_enough_info", "context_evidence": "..."}}
      ]
    }}
  }}
}}

Use these method labels exactly: {method_labels_json}
"""

# --- Lite judge: short prompt, three scalar scores only (no claim lists) ---
JUDGE_LITE_SYSTEM = (
    "You are an evaluation judge. Reply with valid JSON in the assistant message body only. "
    "Do not put the answer in a separate reasoning channel. Two decimal places per score."
)

JUDGE_LITE_USER_TEMPLATE = """Score the prediction against reference and context. Compare all inputs fairly.
Return ONLY one JSON object (no markdown, no extra text):
{{"JudgeValid":0.00,"JudgeFactRecall":0.00,"JudgeUnsupported":0.00}}

Definitions (each in [0.00,1.00], use 0.05 steps):
- JudgeValid (骨): direction/logic vs question — on-topic & coherent (NOT same as fact recall)
- JudgeFactRecall (肉): fraction of reference facts covered by the prediction
- JudgeUnsupported (幻觉): fraction of prediction claims NOT supported by CONTEXT only (higher = more hallucination)

Question: {question}
Context: {context}
Reference: {reference}
Prediction: {prediction}"""

JUDGE_LITE_SYSTEM_BATCH = JUDGE_LITE_SYSTEM

JUDGE_LITE_USER_TEMPLATE_BATCH = """Score each method's prediction INDEPENDENTLY against the same reference and context.
Each score is an ABSOLUTE value in [0.00,1.00], judged on its own merits.
Do NOT distribute or normalize across methods; two methods may receive the same or very different scores.
Return ONLY JSON:
{{"methods":{{"<label>":{{"JudgeValid":0.00,"JudgeFactRecall":0.00,"JudgeUnsupported":0.00}}, ...}}}}

Definitions (each an independent absolute value in [0.00,1.00]):
- JudgeValid (骨, skeleton): is the answer's direction/logic correct and on-topic? high=well-structured & relevant.
- JudgeFactRecall (肉, flesh): fraction of the reference's factual points actually present in the prediction.
- JudgeUnsupported (幻觉): fraction of prediction claims contradicted or not verifiable from CONTEXT only. high=more hallucination.

Question: {question}
Context: {context}
Reference: {reference}

{predictions_block}

Use these method labels exactly: {method_labels_json}"""


def _judge_api_format() -> str:
    explicit = os.environ.get("RANKKV_JUDGE_API_FORMAT", "").strip().lower()
    if explicit:
        return explicit
    base = os.environ.get("RANKKV_JUDGE_BASE_URL", "").lower()
    model = os.environ.get("RANKKV_JUDGE_MODEL", "").strip().lower()
    if "yxai.chat" in base:
        if model.startswith("gpt-"):
            return "openai-responses"
        if model.startswith("claude-"):
            return "anthropic-messages"
        return "gemini-native"
    return "openai"


def _gemini_generate_url(base_url: str, model: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return f"{base}/v1beta/models/{model}:generateContent"


def _responses_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return f"{base}/responses"


def _openai_messages_to_responses(messages: list[dict[str, str]]) -> tuple[str | None, list[dict[str, str]]]:
    instructions: str | None = None
    input_items: list[dict[str, str]] = []
    for msg in messages:
        role = (msg.get("role") or "user").strip().lower()
        text = msg.get("content") or ""
        if role == "system":
            instructions = text if instructions is None else f"{instructions}\n\n{text}"
            continue
        input_items.append({"role": "assistant" if role == "assistant" else "user", "content": text})
    return instructions, input_items


def _responses_response_to_openai(data: dict[str, Any]) -> dict[str, Any]:
    if data.get("status") not in (None, "completed"):
        raise RuntimeError(f"Responses API status={data.get('status')!r}: {data!r}")
    if data.get("error"):
        raise RuntimeError(f"Responses API error: {data['error']}")
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        item_type = (item.get("type") or "").strip().lower()
        if item_type == "reasoning":
            for part in item.get("summary") or []:
                if isinstance(part, dict) and part.get("text"):
                    reasoning_parts.append(part["text"])
            continue
        for part in item.get("content") or []:
            if not isinstance(part, dict):
                continue
            ptype = (part.get("type") or "").strip().lower()
            text = part.get("text") or ""
            if not text:
                continue
            if ptype in {"reasoning", "reasoning_text"}:
                reasoning_parts.append(text)
            else:
                content_parts.append(text)
    if not content_parts and not reasoning_parts:
        raise RuntimeError(f"Responses API returned no text output: {data!r}")
    return {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                },
            }
        ]
    }


def _post_openai_responses(
    *,
    base_url: str,
    api_key: str,
    body: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    model = str(body.get("model") or "")
    url = _responses_url(base_url)
    instructions, input_items = _openai_messages_to_responses(body.get("messages") or [])
    req_body: dict[str, Any] = {"model": model, "input": input_items}
    if instructions:
        req_body["instructions"] = instructions
    max_out = body.get("max_completion_tokens", body.get("max_tokens"))
    if max_out is not None:
        req_body["max_output_tokens"] = int(max_out)
    payload = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    if not raw.strip():
        raise RuntimeError("Empty HTTP response body from Responses judge gateway")
    return _responses_response_to_openai(json.loads(raw))


def _anthropic_messages_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return f"{base}/messages"


def _openai_messages_to_anthropic(messages: list[dict[str, str]]) -> tuple[str | None, list[dict[str, str]]]:
    system: str | None = None
    out: list[dict[str, str]] = []
    for msg in messages:
        role = (msg.get("role") or "user").strip().lower()
        text = msg.get("content") or ""
        if role == "system":
            system = text if system is None else f"{system}\n\n{text}"
            continue
        out.append({"role": "assistant" if role == "assistant" else "user", "content": text})
    return system, out


def _anthropic_response_to_openai(data: dict[str, Any]) -> dict[str, Any]:
    if data.get("type") == "error" or data.get("error"):
        raise RuntimeError(f"Anthropic API error: {data!r}")
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    for block in data.get("content") or []:
        if not isinstance(block, dict):
            continue
        btype = (block.get("type") or "").strip().lower()
        if btype == "text":
            if block.get("text"):
                content_parts.append(block["text"])
        elif btype == "thinking":
            thinking = block.get("thinking") or block.get("text") or ""
            if thinking:
                reasoning_parts.append(thinking)
    if not content_parts and not reasoning_parts:
        raise RuntimeError(f"Anthropic API returned no text output: {data!r}")
    return {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                },
            }
        ]
    }


def _post_anthropic_messages(
    *,
    base_url: str,
    api_key: str,
    body: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    model = str(body.get("model") or "")
    url = _anthropic_messages_url(base_url)
    system, messages = _openai_messages_to_anthropic(body.get("messages") or [])
    req_body: dict[str, Any] = {"model": model, "messages": messages}
    if system:
        req_body["system"] = system
    max_out = body.get("max_completion_tokens", body.get("max_tokens"))
    if max_out is not None:
        req_body["max_tokens"] = int(max_out)
    if not _is_max_completion_tokens_model(model):
        req_body["temperature"] = 0
    payload = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "anthropic-version": os.environ.get("RANKKV_JUDGE_ANTHROPIC_VERSION", "2023-06-01"),
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    if not raw.strip():
        raise RuntimeError("Empty HTTP response body from Anthropic judge gateway")
    return _anthropic_response_to_openai(json.loads(raw))


def _openai_messages_to_gemini(messages: list[dict[str, str]]) -> tuple[dict | None, list[dict]]:
    system_instruction: dict | None = None
    contents: list[dict] = []
    for msg in messages:
        role = (msg.get("role") or "user").strip().lower()
        text = msg.get("content") or ""
        if role == "system":
            system_instruction = {"parts": [{"text": text}]}
            continue
        gemini_role = "model" if role == "assistant" else "user"
        contents.append({"role": gemini_role, "parts": [{"text": text}]})
    return system_instruction, contents


def _gemini_response_to_openai(data: dict[str, Any]) -> dict[str, Any]:
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini API returned no candidates: {data!r}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("text"):
            if part.get("thought") is True:
                reasoning_parts.append(part["text"])
            else:
                content_parts.append(part["text"])
    return {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                },
            }
        ]
    }


def _post_gemini_generate_content(
    *,
    base_url: str,
    api_key: str,
    body: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    model = str(body.get("model") or "")
    url = _gemini_generate_url(base_url, model)
    system_instruction, contents = _openai_messages_to_gemini(body.get("messages") or [])
    gemini_body: dict[str, Any] = {"contents": contents}
    if system_instruction:
        gemini_body["systemInstruction"] = system_instruction
    gen_cfg: dict[str, Any] = {}
    max_out = body.get("max_completion_tokens", body.get("max_tokens"))
    if max_out is not None:
        gen_cfg["maxOutputTokens"] = int(max_out)
    if body.get("temperature") is not None:
        gen_cfg["temperature"] = float(body["temperature"])
    if gen_cfg:
        gemini_body["generationConfig"] = gen_cfg
    payload = json.dumps(gemini_body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    if not raw.strip():
        raise RuntimeError("Empty HTTP response body from Gemini judge gateway")
    return _gemini_response_to_openai(json.loads(raw))


def _chat_url(base_url: str) -> str:
    if base_url.endswith("/chat/completions"):
        return base_url
    return f"{base_url}/chat/completions"


def _assistant_text(message: dict[str, Any]) -> str:
    """Text to parse as judge JSON. Prefer content; else last JSON object in reasoning."""
    content = (message.get("content") or "").strip()
    if content and "{" in content:
        return content
    reasoning = (message.get("reasoning_content") or "").strip()
    if reasoning and "{" in reasoning:
        start = reasoning.rfind("{")
        end = reasoning.rfind("}")
        if start >= 0 and end > start:
            return reasoning[start : end + 1]
    if content:
        return content
    return reasoning


def _use_streaming() -> bool:
    return os.environ.get("RANKKV_JUDGE_STREAM", "1").strip().lower() not in {"0", "false", "no"}


def _parse_sse_stream(text: str) -> dict[str, Any]:
    """Reassemble an OpenAI-style SSE stream into a non-streaming response shape."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = None
    last_obj: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        last_obj = obj
        choices = obj.get("choices") or []
        if not choices:
            continue
        ch0 = choices[0]
        delta = ch0.get("delta") or {}
        msg = ch0.get("message") or {}
        if isinstance(delta, dict):
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
        if isinstance(msg, dict):
            if msg.get("content"):
                content_parts.append(msg["content"])
            if msg.get("reasoning_content"):
                reasoning_parts.append(msg["reasoning_content"])
        if ch0.get("finish_reason"):
            finish_reason = ch0["finish_reason"]
    if last_obj is None:
        raise RuntimeError("Empty SSE stream from judge gateway")
    return {
        "id": last_obj.get("id", ""),
        "model": last_obj.get("model", ""),
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                },
            }
        ],
    }


def _post_chat_completion(
    *,
    url: str,
    api_key: str,
    body: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    """POST chat/completions via streaming curl (proven stable on HKUST gateway).

    Streaming avoids the non-streaming 'server buffers whole reply -> 0 bytes ->
    client idle timeout' failure observed for judge-sized prompts.
    """
    transport = os.environ.get("RANKKV_JUDGE_HTTP", "curl").strip().lower()
    stream = _use_streaming()
    body = dict(body)
    if stream:
        body["stream"] = True
    else:
        body.pop("stream", None)
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    if transport == "urllib":
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
        return _parse_sse_stream(raw) if stream else json.loads(raw)

    timeout_cli = str(max(30, int(timeout_sec)))
    # A healthy streaming judge call yields the first byte in ~5-7s. The gateway
    # intermittently stalls with 0 bytes for minutes; abort such a connection fast
    # (no throughput for `stall_sec`) so the caller can retry on a fresh connection.
    stall_sec = str(int(os.environ.get("RANKKV_JUDGE_STALL_SEC", "45")))
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
        tf.write(payload.decode("utf-8"))
        tmp_path = tf.name
    try:
        cmd = [
            "curl",
            "-sS",
            "-N",
            "--connect-timeout",
            "30",
            "--speed-limit",
            "1",
            "--speed-time",
            stall_sec,
            "-m",
            timeout_cli,
            "-X",
            "POST",
            url,
            "-H",
            "Content-Type: application/json",
            "-H",
            f"Authorization: Bearer {api_key}",
            "-d",
            f"@{tmp_path}",
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"curl judge HTTP failed: {exc.output[:500]}") from exc
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    text = out.strip()
    if not text:
        raise RuntimeError("Empty HTTP response body from judge gateway")
    if stream:
        if "data:" in text:
            return _parse_sse_stream(text)
        # Gateway may ignore stream flag and return a normal JSON body.
        return json.loads(text)
    return json.loads(text)


def _warmup_ping(url: str, api_key: str, model: str) -> None:
    """Reduce cold-start 0-byte stalls on HKUST gateway."""
    body: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": "OK"}]}
    _apply_model_defaults(body, model)
    _set_token_limit(body, model, 8)
    tf = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    json.dump(body, tf)
    tf.close()
    try:
        subprocess.run(
            ["curl", "-sS", "-m", "20", "-X", "POST", url,
             "-H", "Content-Type: application/json", "-H", f"Authorization: Bearer {api_key}",
             "-d", f"@{tf.name}"],
            capture_output=True, timeout=25,
        )
    except Exception:
        pass
    finally:
        try:
            os.unlink(tf.name)
        except OSError:
            pass


def _post_chat_completion_with_fallback(
    *,
    url: str,
    api_key: str,
    body: dict[str, Any],
    timeout_sec: float,
    lite: bool,
) -> dict[str, Any]:
    """Lite: non-stream first (matches working ping); full: stream first."""
    if _judge_api_format() == "gemini-native":
        base, api_key, _ = require_judge_config()
        return _post_gemini_generate_content(
            base_url=base,
            api_key=api_key,
            body=body,
            timeout_sec=timeout_sec,
        )
    if _judge_api_format() == "openai-responses":
        base, api_key, _ = require_judge_config()
        return _post_openai_responses(
            base_url=base,
            api_key=api_key,
            body=body,
            timeout_sec=timeout_sec,
        )
    if _judge_api_format() == "anthropic-messages":
        base, api_key, _ = require_judge_config()
        return _post_anthropic_messages(
            base_url=base,
            api_key=api_key,
            body=body,
            timeout_sec=timeout_sec,
        )
    # Lite historically tries non-stream first (tiny pings). Long Gov prompts +
    # reasoning models (GLM-5.2) buffer until timeout. E1 sets STREAM_FIRST=1.
    stream_first = os.environ.get("RANKKV_JUDGE_STREAM_FIRST", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if not lite:
        order = (True,)
    elif stream_first:
        order = (True, False)
    else:
        order = (False, True)
    last_err: Exception | None = None
    if lite and os.environ.get("RANKKV_JUDGE_WARMUP", "1") != "0":
        _warmup_ping(url, api_key, str(body.get("model", "")))
    for want_stream in order:
        try:
            saved = os.environ.get("RANKKV_JUDGE_STREAM")
            os.environ["RANKKV_JUDGE_STREAM"] = "1" if want_stream else "0"
            try:
                return _post_chat_completion(url=url, api_key=api_key, body=body, timeout_sec=timeout_sec)
            finally:
                if saved is None:
                    os.environ.pop("RANKKV_JUDGE_STREAM", None)
                else:
                    os.environ["RANKKV_JUDGE_STREAM"] = saved
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Judge HTTP failed (stream and non-stream): {last_err}") from last_err


def _allow_reasoning_fallback() -> bool:
    return os.environ.get("RANKKV_JUDGE_ALLOW_REASONING", "0").strip().lower() in {"1", "true", "yes"}


def _parse_lite_json_from_message(message: dict[str, Any]) -> dict[str, Any]:
    """Prefer JSON in `content`; if empty, take last JSON object from reasoning (gateway quirk)."""
    content = (message.get("content") or "").strip()
    reasoning = (message.get("reasoning_content") or "").strip()
    sources: list[tuple[str, str]] = []
    if content:
        sources.append(("content", content))
    if reasoning and "{" in reasoning:
        sources.append(("reasoning_json", reasoning))
    if not sources:
        raise ValueError("empty judge content and reasoning")
    last_err: Exception | None = None
    for _src, text in sources:
        for candidate in (text, *(_json_objects_in_text(text)[:5])):
            try:
                obj = _extract_json(candidate)
                if isinstance(obj, dict):
                    return obj
            except (json.JSONDecodeError, ValueError) as exc:
                last_err = exc
    raise ValueError(
        f"no judge JSON (content_len={len(content)}, reasoning_len={len(reasoning)})"
    ) from last_err


def _escalate_max_tokens(body: dict[str, Any], attempt: int, base: int, model: str) -> None:
    """On retry, increase completion token budget so reasoning models can finish JSON in content."""
    if attempt <= 0:
        n = base
    else:
        n = min(base * (2**attempt), MAX_MAX_TOKENS_LITE)
    _set_token_limit(body, model, n)


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object in judge response")
    return json.loads(text[start : end + 1])


def _round_judge_score(x: float) -> float:
    return round(min(1.0, max(0.0, float(x))), 2)


def _lite_scores_plausible(scores: dict[str, Any]) -> bool:
    """Reject template echoes; allow all-zero only from loose prose parser."""
    if scores.get("validity_rationale") == "loose_content_fallback":
        return True
    jv = float(scores.get("JudgeValid", -1))
    jfr = float(scores.get("JudgeFactRecall", -1))
    ju = float(scores.get("JudgeUnsupported", -1))
    if jv == jfr == ju == 0.0:
        return False
    return 0.0 <= jv <= 1.0 and 0.0 <= jfr <= 1.0 and 0.0 <= ju <= 1.0


def _lite_scores_loose(text: str) -> dict[str, Any] | None:
    """Reasoning models embed scores in prose (e.g. 'JudgeValid should be low, maybe 0')."""
    keys = ["JudgeValid", "JudgeFactRecall", "JudgeUnsupported"]
    out: dict[str, float] = {}
    for i, key in enumerate(keys):
        start = text.find(key)
        if start < 0:
            continue
        end = len(text)
        for nxt in keys[i + 1 :]:
            j = text.find(nxt, start + len(key))
            if j > start:
                end = min(end, j)
        seg = text[start:end]
        nums = [float(x) for x in re.findall(r"\b(0\.\d+|1\.0|1|0)\b", seg)]
        if nums:
            out[key] = min(1.0, max(0.0, nums[-1]))
    low = text.lower()
    if "JudgeUnsupported" not in out and ("unsupported" in low or "hallucin" in low):
        out["JudgeUnsupported"] = (
            0.85 if "mostly" in low or "many" in low else 0.6 if "high" in low else 0.4
        )
    if len(out) < 2:
        return None
    if "JudgeUnsupported" not in out:
        if any(w in low for w in ("hallucin", "fabricat", "unsupported", "not in the reference", "not supported")):
            out["JudgeUnsupported"] = 0.75 if "mostly" in low or "many" in low else 0.45
        else:
            out["JudgeUnsupported"] = 0.15
    while len(out) < 3:
        missing = [k for k in keys if k not in out][0]
        out[missing] = 0.50
    return {
        "JudgeValid": _round_judge_score(out["JudgeValid"]),
        "JudgeFactRecall": _round_judge_score(out["JudgeFactRecall"]),
        "JudgeUnsupported": _round_judge_score(out["JudgeUnsupported"]),
        "validity_rationale": "loose_content_fallback",
    }


def _lite_scores_from_text(text: str) -> dict[str, Any] | None:
    """Extract three scalar scores from line format or JSON (reasoning models)."""
    if not text:
        return None
    score_pat = r"(0\.\d{1,4}|1\.0{0,4}|1|0)"
    jv_m = re.search(rf"JudgeValid\s*:\s*{score_pat}\b", text, re.IGNORECASE)
    jfr_m = re.search(rf"JudgeFactRecall\s*:\s*{score_pat}\b", text, re.IGNORECASE)
    ju_m = re.search(rf"JudgeUnsupported\s*:\s*{score_pat}\b", text, re.IGNORECASE)
    if jv_m and jfr_m and ju_m:
        return {
            "JudgeValid": _round_judge_score(float(jv_m.group(1))),
            "JudgeFactRecall": _round_judge_score(float(jfr_m.group(1))),
            "JudgeUnsupported": _round_judge_score(float(ju_m.group(1))),
            "validity_rationale": "line_format_fallback",
        }
    jv_m = re.search(r'"JudgeValid"\s*:\s*([\d.]+)', text)
    jfr_m = re.search(r'"JudgeFactRecall"\s*:\s*([\d.]+)', text)
    ju_m = re.search(r'"JudgeUnsupported"\s*:\s*([\d.]+)', text)
    if jv_m and jfr_m and ju_m:
        return {
            "JudgeValid": float(jv_m.group(1)),
            "JudgeFactRecall": float(jfr_m.group(1)),
            "JudgeUnsupported": float(ju_m.group(1)),
            "validity_rationale": "json_regex_fallback",
        }
    return None


def _lite_batch_from_text(text: str, labels: list[str]) -> dict[str, dict[str, Any]] | None:
    """Parse multi-method ### label blocks with three score lines each."""
    out: dict[str, dict[str, Any]] = {}
    for label in labels:
        pat = rf"###\s*{re.escape(label)}\s*(.*?)(?=###\s|\Z)"
        m = re.search(pat, text, re.DOTALL | re.IGNORECASE)
        if not m:
            continue
        block = m.group(1)
        scores = _lite_scores_from_text(block)
        if scores:
            out[label] = scores
    return out if len(out) == len(labels) else (out if out else None)


def _json_objects_in_text(text: str) -> list[str]:
    """Yield candidate JSON object substrings (prefer later / larger spans)."""
    spans: list[str] = []
    i = 0
    while i < len(text):
        start = text.find("{", i)
        if start < 0:
            break
        end = text.find("}", start)
        while end > 0:
            spans.append(text[start : end + 1])
            end = text.find("}", end + 1)
        i = start + 1
    spans.sort(key=len, reverse=True)
    return spans


def _parse_judge_payload(message: dict[str, Any], *, lite: bool) -> dict[str, Any]:
    """Parse model message into judge payload."""
    content = (message.get("content") or "").strip()
    reasoning = (message.get("reasoning_content") or "").strip()
    combined = f"{content}\n{reasoning}".strip()
    if lite and not _allow_reasoning_fallback():
        obj = _parse_lite_json_from_message(message)
        for key in ("JudgeValid", "JudgeFactRecall", "JudgeUnsupported"):
            if key not in obj:
                raise ValueError(f"missing {key} in judge content JSON")
        return {
            "JudgeValid": _round_judge_score(float(obj["JudgeValid"])),
            "JudgeFactRecall": _round_judge_score(float(obj["JudgeFactRecall"])),
            "JudgeUnsupported": _round_judge_score(float(obj["JudgeUnsupported"])),
            "validity_rationale": "content_json",
        }
    if lite:
        texts: list[str] = []
        if content:
            texts.append(content)
        if reasoning:
            texts.extend([reasoning[-2500:], reasoning[-1200:], reasoning])
        texts.append((reasoning or combined)[-1200:])
        seen: set[str] = set()
        for text in texts:
            if not text or text in seen:
                continue
            seen.add(text)
            for parser in (_lite_scores_loose, _lite_scores_from_text):
                scores = parser(text)
                if not scores:
                    continue
                if parser is _lite_scores_loose or _lite_scores_plausible(scores):
                    return scores
    candidates = [content, reasoning, combined]
    candidates.extend(_json_objects_in_text(combined))
    last_err: Exception | None = None
    for text in candidates:
        if not text:
            continue
        if lite:
            scores = _lite_scores_from_text(text)
            if scores:
                return scores
        if "JudgeValid" not in text and "{" not in text:
            continue
        try:
            obj = _extract_json(text)
            if lite and "methods" not in obj and obj.get("JudgeValid") is not None:
                return obj
            if not lite or "methods" in obj or "reference_claims" in obj:
                return obj
        except (json.JSONDecodeError, ValueError) as exc:
            last_err = exc
    if os.environ.get("RANKKV_JUDGE_DEBUG", "0") == "1" or lite:
        dbg = Path(__file__).resolve().parents[1] / "experiments" / "phase1_bgap" / "_judge_last_response.txt"
        try:
            dbg.parent.mkdir(parents=True, exist_ok=True)
            dbg.write_text(
                f"content:\n{content}\n\nreasoning:\n{reasoning}\n",
                encoding="utf-8",
            )
        except OSError:
            pass
    raise ValueError(
        f"No JSON in judge response (content_len={len(content)}, reasoning_len={len(reasoning)})"
    ) from last_err


def _coverage_score(label: str) -> float:
    m = {"covered": 1.0, "partial": 0.5, "not": 0.0, "partially_covered": 0.5, "not_covered": 0.0}
    return m.get((label or "").strip().lower(), 0.0)


def _verdict_unsupported(label: str) -> float:
    return 1.0 if (label or "").strip().lower() in {"contradicted", "not_enough_info"} else 0.0


def _judge_valid_derive_mode() -> str:
    """off | calibrate | always — default always for reproducible granular 骨 from claims."""
    raw = os.environ.get("RANKKV_JUDGE_DERIVE_VALID", "always").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return "off"
    if raw in {"1", "true", "yes", "always", "full"}:
        return "always"
    return "calibrate"


def _holistic_valid(payload: dict[str, Any]) -> float | None:
    for key in ("JudgeValid_holistic", "JudgeValid"):
        if payload.get(key) is not None and payload.get(key) != "":
            try:
                return float(payload[key])
            except (TypeError, ValueError):
                pass
    return None


def derive_judge_valid(
    *,
    jfr: float,
    ju: float,
    pred_claims: list[dict[str, Any]],
    holistic: float | None = None,
) -> float:
    """Program 骨 (JudgeValid): on-topic direction/logic + macro alignment with reference + anti-hallucination.

    - 肉 (JFR) = mean reference coverage (separate metric).
    - 幻觉 (JU) = unsupported prediction claims vs context (separate metric).
    - 骨 uses JFR only as macro reference-direction signal, not duplicate atomic recall.
    """
    faith = max(0.0, 1.0 - ju)
    n = len(pred_claims)
    sup = (
        sum(1 for c in pred_claims if (c.get("verdict") or "").strip().lower() == "supported") / n
        if n
        else 0.0
    )

    # 答非所问 / 几乎无 reference 方向
    if jfr < 0.08 and sup < 0.20:
        off = 0.05 + 0.10 * faith
        if holistic is not None and holistic <= 0.15:
            return max(0.0, min(0.20, off))
        return max(0.0, min(0.25, off))

    # 骨：扣题(有 context 依据) + 与 reference 宏观一致 + 低幻觉
    jv = 0.10 + 0.45 * jfr + 0.30 * faith + 0.15 * min(1.0, sup + (0.25 if n > 0 else 0.0))
    jv = max(0.0, min(1.0, jv))

    if holistic is not None and 0.05 < holistic < 0.95:
        jv = 0.65 * jv + 0.35 * holistic
    return jv


def judge_claim_stats(payload: dict[str, Any]) -> dict[str, int | float]:
    """Per-call claim counts for fine-grained tables (from judge JSON)."""
    ref_claims = payload.get("reference_claims") or []
    pred_claims = payload.get("prediction_claims") or []
    cov = sum(1 for c in ref_claims if (c.get("coverage") or "").lower() in {"covered", "partial", "partially_covered"})
    partial = sum(1 for c in ref_claims if (c.get("coverage") or "").lower() in {"partial", "partially_covered"})
    pred_unsup = sum(
        1 for c in pred_claims if (c.get("verdict") or "").lower() in {"contradicted", "not_enough_info"}
    )
    pred_sup = sum(1 for c in pred_claims if (c.get("verdict") or "").lower() == "supported")
    return {
        "n_ref_claims": len(ref_claims),
        "n_pred_claims": len(pred_claims),
        "n_ref_covered_or_partial": cov,
        "n_ref_partial": partial,
        "n_pred_supported": pred_sup,
        "n_pred_unsupported": pred_unsup,
    }


def aggregate_judge_scores(payload: dict[str, Any]) -> dict[str, float]:
    ref_claims = payload.get("reference_claims") or []
    pred_claims = payload.get("prediction_claims") or []
    ref_cov = payload.get("reference_coverage") or []
    # Lite / scalar-only: keep parsed JV/JFR/JU (do NOT zero JU when claim lists are empty).
    if not ref_claims and not pred_claims and not ref_cov:
        if payload.get("JudgeValid") is not None or payload.get("JudgeFactRecall") is not None:
            return {
                "JudgeValid": _round_judge_score(float(payload.get("JudgeValid", 0.0) or 0.0)),
                "JudgeFactRecall": _round_judge_score(float(payload.get("JudgeFactRecall", 0.0) or 0.0)),
                "JudgeUnsupported": _round_judge_score(float(payload.get("JudgeUnsupported", 0.0) or 0.0)),
            }
    holistic = _holistic_valid(payload)

    if ref_cov and len(ref_cov) > 0:
        jfr = sum(_coverage_score(c.get("coverage", "")) for c in ref_cov) / len(ref_cov)
        jun = (
            sum(_verdict_unsupported(c.get("verdict", "")) for c in pred_claims) / len(pred_claims)
            if pred_claims
            else 0.0
        )
    elif ref_claims:
        jfr = sum(_coverage_score(c.get("coverage", "")) for c in ref_claims) / len(ref_claims)
        jun = (
            sum(_verdict_unsupported(c.get("verdict", "")) for c in pred_claims) / len(pred_claims)
            if pred_claims
            else float(payload.get("JudgeUnsupported", 0.0) or 0.0)
        )
    else:
        jfr = float(payload.get("JudgeFactRecall", 0.0) or 0.0)
        if pred_claims:
            jun = sum(_verdict_unsupported(c.get("verdict", "")) for c in pred_claims) / len(pred_claims)
        elif payload.get("JudgeUnsupported") is not None:
            jun = float(payload.get("JudgeUnsupported", 0.0) or 0.0)
        else:
            jun = 0.0

    mode = _judge_valid_derive_mode()
    has_claims = bool(ref_cov or ref_claims or pred_claims)
    if mode == "always" and has_claims:
        jv = derive_judge_valid(jfr=jfr, ju=jun, pred_claims=pred_claims, holistic=holistic)
    elif mode == "calibrate" and has_claims:
        if holistic is not None and holistic not in (0.0, 1.0):
            jv = holistic
        else:
            jv = derive_judge_valid(jfr=jfr, ju=jun, pred_claims=pred_claims, holistic=holistic)
    elif holistic is not None:
        jv = holistic
    else:
        jv = float(payload.get("JudgeValid", 0.0) or 0.0)

    out = {
        "JudgeValid": _round_judge_score(jv),
        "JudgeFactRecall": _round_judge_score(jfr),
        "JudgeUnsupported": _round_judge_score(jun),
    }
    if holistic is not None:
        out["JudgeValid_holistic"] = _round_judge_score(holistic)
    return out


def call_claim_judge(
    *,
    question: str,
    context: str,
    reference: str,
    prediction: str,
    timeout_sec: float = 120.0,
    max_retries: int = 3,
    question_max_chars: int = 4000,
    context_max_chars: int = 8000,
    reference_max_chars: int = 6000,
    prediction_max_chars: int = 4000,
    mode: str | None = None,
) -> dict[str, Any]:
    base, api_key, model = require_judge_config()
    url = _chat_url(base)
    lite = (mode or judge_mode()) == "lite"
    ctx = _truncate_middle(context, context_max_chars) if lite else _clip_field(context, context_max_chars)
    if lite:
        user = JUDGE_LITE_USER_TEMPLATE.format(
            question=_clip_field(question, question_max_chars),
            context=ctx,
            reference=_clip_field(reference, reference_max_chars),
            prediction=_clip_field(prediction, prediction_max_chars),
        )
        messages = [
            {"role": "system", "content": JUDGE_LITE_SYSTEM},
            {"role": "user", "content": user},
        ]
    else:
        user = JUDGE_USER_TEMPLATE.format(
            question=_clip_field(question, question_max_chars),
            context=ctx,
            reference=_clip_field(reference, reference_max_chars),
            prediction=_clip_field(prediction, prediction_max_chars),
        )
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ]
    body = _build_judge_chat_body(model=model, messages=messages, mode=mode, lite=lite)
    base_tokens = _get_token_limit(body, model)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        if lite:
            _escalate_max_tokens(body, attempt, base_tokens, model)
        try:
            raw = _post_chat_completion_with_fallback(
                url=url, api_key=api_key, body=body, timeout_sec=timeout_sec, lite=lite
            )
            payload = _parse_judge_payload(raw["choices"][0]["message"], lite=lite)
            payload["judge_mode_api"] = "lite" if lite else "full"
            if lite and attempt > 0:
                payload["judge_max_tokens_used"] = _get_token_limit(body, model)
            scores = aggregate_judge_scores(payload)
            payload.update(scores)
            return payload
        except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, ValueError, KeyError, RuntimeError) as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Judge API failed after {max_retries} tries: {last_err}") from last_err


def _clip_field(text: str, max_chars: int, *, middle: bool = False) -> str:
    """Clip text for judge payload. max_chars <= 0 means no clip."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if middle:
        half = max_chars // 2
        return text[:half] + "\n...[truncated for judge]...\n" + text[-half:]
    return text[:max_chars]


def _truncate_middle(text: str, max_chars: int) -> str:
    return _clip_field(text, max_chars, middle=True)


def _build_predictions_block(predictions: dict[str, str], *, prediction_max_chars: int) -> str:
    parts: list[str] = []
    for label, pred in predictions.items():
        parts.append(f"### Method: {label}\n{_clip_field(pred, prediction_max_chars)}")
    return "\n\n".join(parts)


def _normalize_batch_method_block(
    block: dict[str, Any], shared_ref: list, *, lite: bool = False
) -> dict[str, Any]:
    if lite:
        out: dict[str, Any] = {
            "JudgeValid": block.get("JudgeValid"),
            "JudgeFactRecall": block.get("JudgeFactRecall"),
            "JudgeUnsupported": block.get("JudgeUnsupported"),
            "validity_rationale": block.get("validity_rationale", ""),
            "reference_claims": [],
            "prediction_claims": [],
        }
        scores = aggregate_judge_scores(out)
        out.update(scores)
        return out
    ref_cov = block.get("reference_coverage") or []
    ref_claims: list[dict[str, Any]] = []
    for i, rc in enumerate(shared_ref):
        base_row: dict[str, Any] = dict(rc) if isinstance(rc, dict) else {"text": str(rc)}
        cov = ref_cov[i] if i < len(ref_cov) and isinstance(ref_cov[i], dict) else {}
        base_row["coverage"] = cov.get("coverage", "not")
        base_row["evidence_in_prediction"] = cov.get("evidence_in_prediction", "")
        ref_claims.append(base_row)
    hol = block.get("JudgeValid_holistic", block.get("JudgeValid"))
    out: dict[str, Any] = {
        "validity_rationale": block.get("validity_rationale", ""),
        "reference_claims": ref_claims,
        "reference_coverage": ref_cov,
        "prediction_claims": block.get("prediction_claims") or [],
    }
    if hol is not None:
        out["JudgeValid_holistic"] = hol
    scores = aggregate_judge_scores(out)
    out.update(scores)
    return out


def call_claim_judge_sample_batch(
    *,
    question: str,
    context: str,
    reference: str,
    predictions: dict[str, str],
    timeout_sec: float = 180.0,
    max_retries: int = 5,
    question_max_chars: int = 4000,
    context_max_chars: int = 8000,
    reference_max_chars: int = 6000,
    prediction_max_chars: int = 3500,
    mode: str | None = None,
) -> dict[str, dict[str, Any]]:
    """One API call per sample: shared context/reference, multiple predictions."""
    if not predictions:
        return {}
    base, api_key, model = require_judge_config()
    url = _chat_url(base)
    labels = list(predictions.keys())
    lite = (mode or judge_mode()) == "lite"
    ctx = _truncate_middle(context, context_max_chars)
    if lite:
        user = JUDGE_LITE_USER_TEMPLATE_BATCH.format(
            question=_clip_field(question, question_max_chars),
            context=ctx,
            reference=_clip_field(reference, reference_max_chars),
            predictions_block=_build_predictions_block(predictions, prediction_max_chars=prediction_max_chars),
            method_labels_json=json.dumps(labels, ensure_ascii=False),
        )
        system = JUDGE_LITE_SYSTEM_BATCH
    else:
        user = JUDGE_USER_TEMPLATE_BATCH.format(
            question=_clip_field(question, question_max_chars),
            context=ctx,
            reference=_clip_field(reference, reference_max_chars),
            predictions_block=_build_predictions_block(predictions, prediction_max_chars=prediction_max_chars),
            method_labels_json=json.dumps(labels, ensure_ascii=False),
        )
        system = JUDGE_SYSTEM_BATCH
    body = _build_judge_chat_body(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        mode=mode,
        lite=lite,
    )
    base_tokens = _get_token_limit(body, model)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        if lite:
            _escalate_max_tokens(body, attempt, base_tokens, model)
        try:
            raw = _post_chat_completion_with_fallback(
                url=url, api_key=api_key, body=body, timeout_sec=timeout_sec, lite=lite
            )
            msg = raw["choices"][0]["message"]
            if lite and not _allow_reasoning_fallback():
                obj = _parse_lite_json_from_message(msg)
                methods = obj.get("methods") or {}
                out: dict[str, dict[str, Any]] = {}
                for label in labels:
                    block = methods.get(label)
                    if not isinstance(block, dict):
                        raise ValueError(f"missing methods.{label} in judge content JSON")
                    out[label] = _normalize_batch_method_block(block, [], lite=True)
                    out[label]["judge_mode_api"] = "lite"
                return out
            if lite:
                combined = f"{msg.get('content') or ''}\n{msg.get('reasoning_content') or ''}"
                batch_parsed = _lite_batch_from_text(combined, labels)
                if batch_parsed and len(batch_parsed) == len(labels):
                    out = {}
                    for label in labels:
                        out[label] = _normalize_batch_method_block(batch_parsed[label], [], lite=True)
                        out[label]["judge_mode_api"] = "lite"
                    return out
            payload = _parse_judge_payload(msg, lite=lite)
            shared_ref = payload.get("reference_claims") or []
            methods = payload.get("methods") or {}
            out = {}
            for label in labels:
                block = methods.get(label)
                if not isinstance(block, dict):
                    raise ValueError(f"Missing methods.{label} in batch judge response")
                out[label] = _normalize_batch_method_block(block, shared_ref, lite=lite)
                out[label]["judge_mode_api"] = "lite" if lite else "full"
            return out
        except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, ValueError, KeyError, RuntimeError) as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Judge API failed after {max_retries} tries: {last_err}") from last_err
