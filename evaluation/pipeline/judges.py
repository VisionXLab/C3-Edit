from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from api_limiter import api_request_slot, provider_request, ProviderCircuitOpen


TAP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "minor_discrepancies": {"type": "string"},
        "significant_discrepancies": {"type": "string"},
        "analysis": {"type": "string"},
        "final_score": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": [
        "minor_discrepancies",
        "significant_discrepancies",
        "analysis",
        "final_score",
    ],
}


def _instruction_following_schema(expected_count: int) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "results": {
                "type": "array",
                "minItems": expected_count,
                "maxItems": expected_count,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "question_id": {"type": "integer"},
                        "answer": {"type": "string", "enum": ["Yes", "No"]},
                        "reason": {"type": "string"},
                    },
                    "required": ["question_id", "answer", "reason"],
                },
            }
        },
        "required": ["results"],
    }


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _extract_content(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("Judge response has no choices")
    content = (choices[0].get("message") or {}).get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
    raise ValueError("Judge response content is not text")


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Judge response must be a JSON object")
    return parsed


def _response_format(
    *,
    name: str,
    schema: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any] | None:
    mode = str(config.get("response_format", "json_schema"))
    if mode == "none":
        return None
    if mode == "json_object":
        return {"type": "json_object"}
    if mode == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        }
    raise ValueError(f"Unsupported judge response_format: {mode}")


def _post_json(
    *,
    endpoint: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _call_judge(
    *,
    prompt: str,
    image_paths: list[Path],
    config: dict[str, Any],
    schema_name: str,
    schema: dict[str, Any],
    system_prompt: bool = False,
) -> dict[str, Any]:
    api_key_env = str(config.get("api_key_env", "GEMINI_API_KEY"))
    api_key = os.environ.get(api_key_env)
    if not api_key:
        return {
            "call_status": "error",
            "attempts": 0,
            "error": f"Missing API key: set {api_key_env}",
        }

    image_content = [
        {"type": "image_url", "image_url": {"url": _image_data_url(path)}}
        for path in image_paths
    ]
    if system_prompt:
        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": str(config.get("user_text", "")).strip(),
                    },
                    *image_content,
                ],
            },
        ]
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    *image_content,
                ],
            }
        ]

    payload: dict[str, Any] = {
        "model": config["model"],
        "messages": messages,
    }
    for key in ("temperature", "max_tokens", "reasoning_effort"):
        value = config.get(key)
        if value is not None and value != "default":
            payload[key] = value
    response_format = _response_format(
        name=schema_name, schema=schema, config=config
    )
    if response_format is not None:
        payload["response_format"] = response_format

    max_retries = int(config.get("max_retries", 2))
    timeout = int(config.get("timeout", 120))
    last_error = ""
    sent_attempts = 0
    for attempt in range(max_retries + 1):
        try:
            with api_request_slot():
                with provider_request(str(config["endpoint"]), api_key):
                    sent_attempts += 1
                    response = _post_json(
                        endpoint=str(config["endpoint"]),
                        api_key=api_key,
                        payload=payload,
                        timeout=timeout,
                    )
            raw_text = _extract_content(response)
            try:
                parsed = _extract_json_object(raw_text)
            except (ValueError, json.JSONDecodeError) as exc:
                return {
                    "call_status": "parse_error",
                    "attempts": attempt + 1,
                    "raw_response": raw_text,
                    "error": str(exc),
                }
            return {
                "call_status": "ok",
                "attempts": attempt + 1,
                "raw_response": raw_text,
                "parsed": parsed,
            }
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    detail = exc.read().decode("utf-8")[:1000]
                except Exception:
                    detail = ""
                last_error = f"{exc}; {detail}"
            else:
                last_error = str(exc)
            if isinstance(exc, ProviderCircuitOpen):
                break
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 403:
                break
            if attempt < max_retries:
                time.sleep(2**attempt)
    return {
        "call_status": "error",
        "attempts": sent_attempts,
        "error": last_error,
    }


def _normalize_answer(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized == "yes":
        return "Yes"
    if normalized == "no":
        return "No"
    return None


def _valid_partial_results(payload: dict[str, Any]) -> dict[int, dict[str, str]]:
    results: dict[int, dict[str, str]] = {}
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        return results
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        try:
            question_id = int(item.get("question_id"))
        except (TypeError, ValueError):
            continue
        answer = _normalize_answer(item.get("answer"))
        if answer is None or question_id in results:
            continue
        results[question_id] = {
            "answer": answer,
            "reason": str(item.get("reason", "")).strip(),
        }
    return results


def _partial_results_from_text(text: str) -> dict[int, dict[str, str]]:
    results: dict[int, dict[str, str]] = {}
    pattern = re.compile(
        r'"question_id"\s*:\s*(\d+).*?'
        r'"answer"\s*:\s*"(Yes|No|yes|no)"'
        r'(?:.*?"reason"\s*:\s*"([^"]*)")?',
        flags=re.DOTALL,
    )
    for match in pattern.finditer(text):
        question_id = int(match.group(1))
        results[question_id] = {
            "answer": "Yes" if match.group(2).lower() == "yes" else "No",
            "reason": (match.group(3) or "").strip(),
        }
    return results


def _render_instruction_prompt(
    template: str,
    *,
    final_instruction: str,
    questions: list[dict[str, Any]],
) -> str:
    required = {
        "{final_instruction}": final_instruction,
        "{check_questions}": json.dumps(
            questions, ensure_ascii=False, indent=2
        ),
    }
    prompt = template
    for placeholder, value in required.items():
        if placeholder not in prompt:
            raise ValueError(
                f"Instruction-following prompt is missing {placeholder}"
            )
        prompt = prompt.replace(placeholder, value)
    prompt = prompt.replace("[ORIGINAL_IMAGE]", "(first attached image)")
    prompt = prompt.replace("[EDITED_IMAGE]", "(second attached image)")
    return prompt


def _judge_signature(
    *,
    source_path: Path,
    edited_path: Path,
    prompt: str,
    config: dict[str, Any],
) -> dict[str, str]:
    signature_config = {
        key: config.get(key)
        for key in (
            "endpoint",
            "model",
            "temperature",
            "max_tokens",
            "reasoning_effort",
            "response_format",
            "single_question_fallback",
        )
    }
    return {
        "source_sha256": file_sha256(source_path),
        "edited_sha256": file_sha256(edited_path),
        "prompt_sha256": _sha256_bytes(prompt.encode("utf-8")),
        "judge_model": str(config["model"]),
        "judge_config_sha256": _sha256_bytes(
            json.dumps(
                signature_config,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ),
    }


def _cache_matches(
    cached: dict[str, Any] | None, signature: dict[str, str]
) -> bool:
    return bool(
        cached
        and cached.get("status") == "ok"
        and all(cached.get(key) == value for key, value in signature.items())
    )


def evaluate_instruction_following(
    *,
    record: dict[str, Any],
    source_path: Path,
    edited_path: Path,
    prompt_template: str,
    config: dict[str, Any],
    cached: dict[str, Any] | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    questions = [
        {
            "question_id": index,
            "check_question": operation["check_question"],
        }
        for index, operation in enumerate(
            record["parsed_output"]["edit_plan"], 1
        )
    ]
    prompt = _render_instruction_prompt(
        prompt_template,
        final_instruction=record["final_instruction"],
        questions=questions,
    )
    signature = _judge_signature(
        source_path=source_path,
        edited_path=edited_path,
        prompt=prompt,
        config=config,
    )
    if not overwrite and _cache_matches(cached, signature):
        return cached  # type: ignore[return-value]

    base = {
        "id": int(record["id"]),
        "mapping_id": record["mapping_id"],
        **signature,
    }
    if dry_run:
        return {
            **base,
            "status": "dry_run",
            "yes_count": None,
            "total_count": len(questions),
            "score": None,
            "checks": [
                {
                    "operation_idx": question["question_id"],
                    "check_question": question["check_question"],
                }
                for question in questions
            ],
        }

    main_response = _call_judge(
        prompt=prompt,
        image_paths=[source_path, edited_path],
        config=config,
        schema_name="instruction_following",
        schema=_instruction_following_schema(len(questions)),
    )
    if main_response["call_status"] not in {"ok", "parse_error"}:
        return {
            **base,
            "status": "error",
            "yes_count": None,
            "total_count": len(questions),
            "score": None,
            "checks": [],
            "attempts": main_response.get("attempts", 0),
            "error": main_response.get("error", ""),
        }

    raw_response = str(main_response.get("raw_response", ""))
    results = (
        _valid_partial_results(main_response["parsed"])
        if main_response["call_status"] == "ok"
        else {}
    )
    results.update(
        {
            question_id: result
            for question_id, result in _partial_results_from_text(
                raw_response
            ).items()
            if question_id not in results
        }
    )
    expected_ids = list(range(1, len(questions) + 1))
    results = {
        question_id: result
        for question_id, result in results.items()
        if question_id in expected_ids
    }

    fallback_attempts = 0
    if bool(config.get("single_question_fallback", True)):
        for question in questions:
            question_id = int(question["question_id"])
            if question_id in results:
                continue
            single_prompt = _render_instruction_prompt(
                prompt_template,
                final_instruction=record["final_instruction"],
                questions=[question],
            )
            fallback = _call_judge(
                prompt=single_prompt,
                image_paths=[source_path, edited_path],
                config=config,
                schema_name="instruction_following_single",
                schema=_instruction_following_schema(1),
            )
            fallback_attempts += int(fallback.get("attempts", 0))
            if fallback.get("call_status") != "ok":
                continue
            single_results = _valid_partial_results(fallback["parsed"])
            if question_id in single_results:
                results[question_id] = single_results[question_id]

    checks = []
    for question in questions:
        question_id = int(question["question_id"])
        result = results.get(question_id)
        check = {
            "operation_idx": question_id,
            "check_question": question["check_question"],
        }
        if result is not None:
            check.update(result)
        checks.append(check)

    if sorted(results) != expected_ids:
        return {
            **base,
            "status": "incomplete",
            "yes_count": None,
            "total_count": len(questions),
            "score": None,
            "checks": checks,
            "attempts": main_response.get("attempts", 0),
            "fallback_attempts": fallback_attempts,
            "error": "missing_question_results",
            "raw_response": raw_response,
        }

    yes_count = sum(
        result["answer"] == "Yes" for result in results.values()
    )
    return {
        **base,
        "status": "ok",
        "yes_count": yes_count,
        "total_count": len(questions),
        "score": yes_count / len(questions),
        "all_pass": yes_count == len(questions),
        "checks": checks,
        "attempts": main_response.get("attempts", 0),
        "fallback_attempts": fallback_attempts,
    }


def evaluate_tap(
    *,
    record: dict[str, Any],
    source_spotlight_path: Path,
    edited_spotlight_path: Path,
    prompt_template: str,
    config: dict[str, Any],
    cached: dict[str, Any] | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    user_text = (
        "Modification instruction:\n"
        f"{record['final_instruction']}"
    )
    signature_prompt = f"{prompt_template}\n\n{user_text}"
    signature = _judge_signature(
        source_path=source_spotlight_path,
        edited_path=edited_spotlight_path,
        prompt=signature_prompt,
        config=config,
    )
    if not overwrite and _cache_matches(cached, signature):
        return cached  # type: ignore[return-value]

    base = {
        "id": int(record["id"]),
        "mapping_id": record["mapping_id"],
        **signature,
    }
    if dry_run:
        return {
            **base,
            "status": "dry_run",
            "score": None,
            "minor_discrepancies": "",
            "significant_discrepancies": "",
            "analysis": "",
        }

    call_config = dict(config)
    call_config["user_text"] = user_text
    response = _call_judge(
        prompt=prompt_template,
        image_paths=[source_spotlight_path, edited_spotlight_path],
        config=call_config,
        schema_name="target_attribute_preservation",
        schema=TAP_SCHEMA,
        system_prompt=True,
    )
    if response["call_status"] != "ok":
        return {
            **base,
            "status": (
                "parse_error"
                if response["call_status"] == "parse_error"
                else "error"
            ),
            "score": None,
            "minor_discrepancies": "",
            "significant_discrepancies": "",
            "analysis": "",
            "attempts": response.get("attempts", 0),
            "error": response.get("error", ""),
            "raw_response": response.get("raw_response", ""),
        }

    parsed = response["parsed"]
    try:
        score = int(parsed.get("final_score"))
    except (TypeError, ValueError):
        score = 0
    if score < 1 or score > 5:
        return {
            **base,
            "status": "parse_error",
            "score": None,
            "minor_discrepancies": "",
            "significant_discrepancies": "",
            "analysis": "",
            "attempts": response.get("attempts", 0),
            "error": "invalid_final_score",
            "raw_response": response.get("raw_response", ""),
        }
    return {
        **base,
        "status": "ok",
        "score": score,
        "minor_discrepancies": str(
            parsed.get("minor_discrepancies", "")
        ).strip(),
        "significant_discrepancies": str(
            parsed.get("significant_discrepancies", "")
        ).strip(),
        "analysis": str(parsed.get("analysis", "")).strip(),
        "attempts": response.get("attempts", 0),
    }


# Python entry point used by metrics_v3 callers.
evaluate_edit_consistency = evaluate_tap
