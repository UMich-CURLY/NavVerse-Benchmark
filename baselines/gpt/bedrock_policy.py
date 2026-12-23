"""Episode-scoped GPT navigation policy through Amazon Bedrock."""

from __future__ import annotations

import json
import time
from typing import Any
from uuid import uuid4

from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.httpsession import URLLib3Session

from baselines.gpt.policy import (
    ACTION_SCHEMA,
    COMPACT_PROMPT,
    DEVELOPER_INSTRUCTIONS,
    SUMMARY_SCHEMA,
    _USAGE_FIELDS,
    _image_data_url,
    parse_action_response,
)


BEDROCK_ASTRA_CONTEXT_WINDOW = 1_050_000
BEDROCK_IMAGE_COMPACTION_THRESHOLD = 95


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _response_text(payload: dict[str, Any]) -> str:
    direct_text = payload.get("output_text")
    if isinstance(direct_text, str) and direct_text:
        return direct_text
    fragments = []
    for item in payload.get("output") or []:
        for content in item.get("content") or []:
            if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                fragments.append(content["text"])
    return "".join(fragments)


def _response_usage(payload: dict[str, Any]) -> dict[str, int]:
    usage = payload.get("usage") or {}
    input_details = usage.get("input_tokens_details") or {}
    output_details = usage.get("output_tokens_details") or {}
    input_tokens = _as_int(usage.get("input_tokens"))
    output_tokens = _as_int(usage.get("output_tokens"))
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": _as_int(input_details.get("cached_tokens")),
        "cache_write_input_tokens": _as_int(input_details.get("cache_write_tokens")),
        "output_tokens": output_tokens,
        "reasoning_output_tokens": _as_int(output_details.get("reasoning_tokens")),
        "total_tokens": _as_int(usage.get("total_tokens")) or input_tokens + output_tokens,
        "model_context_window": BEDROCK_ASTRA_CONTEXT_WINDOW,
    }


class BedrockGPTPolicy:
    """Use a persisted Bedrock Responses chain for each navigation episode."""

    runtime = "bedrock-runtime"

    def __init__(
        self,
        model: str = "gpt-6-astra",
        reasoning_effort: str = "low",
        stop_range_m: float = 1.6,
        max_steps: int = 500,
        compact_at_fraction: float = 0.70,
        region: str = "us-west-2",
        profile: str = "",
        endpoint: str = "",
        route: str = "runtime",
    ):
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "Bedrock GPT support requires the boto3 dependency in "
                "baselines/gpt/requirements.txt"
            ) from exc
        if not 0.5 <= float(compact_at_fraction) < 0.9:
            raise ValueError("compact_at_fraction must be in [0.5, 0.9)")
        if int(max_steps) <= 0:
            raise ValueError("max_steps must be positive")

        requested_model = str(model)
        canonical_model = requested_model.removeprefix("us.").removeprefix("global.").removeprefix("openai.")
        if canonical_model != "gpt-6-astra":
            raise ValueError(f"Bedrock GPT backend supports gpt-6-astra, got {model!r}")
        if route not in {"runtime", "mantle"}:
            raise ValueError(f"Unsupported Bedrock route: {route!r}")
        if requested_model not in {
            canonical_model,
            f"openai.{canonical_model}",
            f"us.openai.{canonical_model}",
            f"global.openai.{canonical_model}",
        }:
            raise ValueError(f"Unsupported Bedrock model ID: {model!r}")
        if route == "mantle" and requested_model.startswith(("us.", "global.")):
            raise ValueError("Bedrock Mantle requires a model ID without an inference profile prefix")
        self.model = canonical_model
        if route == "runtime":
            self.bedrock_model = (
                requested_model
                if requested_model.startswith(("us.", "global."))
                else f"us.openai.{canonical_model}"
            )
        else:
            self.bedrock_model = f"openai.{canonical_model}"
        self.runtime = f"bedrock-{route}"
        self.prompt_cache_mode = "implicit" if route == "runtime" else "explicit"
        self.reasoning_effort = str(reasoning_effort)
        self.stop_range_m = float(stop_range_m)
        self.max_steps = int(max_steps)
        self.compact_at_fraction = float(compact_at_fraction)
        self.region = str(region)
        self.profile = str(profile)
        self._session = boto3.Session(
            profile_name=self.profile or None,
            region_name=self.region,
        )
        if endpoint:
            self.endpoint = endpoint.rstrip("/")
        elif route == "runtime":
            runtime_url = self._session.client("bedrock-runtime").meta.endpoint_url
            self.endpoint = f"{runtime_url.rstrip('/')}/openai/v1/responses"
        else:
            self.endpoint = f"https://bedrock-mantle.{self.region}.api.aws/openai/v1/responses"
        self._http = URLLib3Session()
        self._instruction = ""
        self._step = 0
        self._history: list[dict[str, Any]] = []
        self._previous_response_id: str | None = None
        self._prompt_cache_key = ""
        self._needs_compaction = False
        self._compaction_trigger: dict[str, int] = {}
        self._episode_usage = {name: 0 for name in _USAGE_FIELDS}

    def _record_usage(self, usage: dict[str, int]) -> dict[str, int]:
        for name in _USAGE_FIELDS:
            self._episode_usage[name] += _as_int(usage.get(name))
        return usage

    def _post_responses(
        self,
        input_items: list[dict[str, Any]],
        *,
        output_schema: dict[str, Any],
        schema_name: str,
        max_output_tokens: int,
        previous_response_id: str | None = None,
    ) -> tuple[dict[str, Any], float]:
        credentials = self._session.get_credentials()
        if credentials is None:
            raise RuntimeError("No AWS credentials are available for the Bedrock GPT backend")
        request_payload: dict[str, Any] = {
            "model": self.bedrock_model,
            "input": input_items,
            "reasoning": {"effort": self.reasoning_effort},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "schema": output_schema,
                    "strict": True,
                }
            },
            "max_output_tokens": int(max_output_tokens),
            "store": True,
            "prompt_cache_key": self._prompt_cache_key,
            "prompt_cache_options": {"mode": self.prompt_cache_mode, "ttl": "30m"},
        }
        if previous_response_id:
            request_payload["previous_response_id"] = previous_response_id
        # Send UTF-8 bytes: a str body with non-ASCII text (e.g. an en dash in a compaction summary) gets a
        # character-count Content-Length, so Bedrock receives truncated JSON and returns HTTP 400.
        body = json.dumps(request_payload, ensure_ascii=False).encode("utf-8")
        request = AWSRequest(
            method="POST",
            url=self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        SigV4Auth(credentials.get_frozen_credentials(), "bedrock", self.region).add_auth(request)
        started = time.perf_counter()
        response = self._http.send(request.prepare())
        latency_s = time.perf_counter() - started
        try:
            payload = json.loads(response.content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Bedrock returned a non-JSON response with HTTP status {response.status_code}"
            ) from exc
        if not 200 <= response.status_code < 300:
            error = payload.get("error") or {}
            error_type = error.get("type") or error.get("code") or "unknown_error"
            message = str(error.get("message") or "").casefold()
            categories = [word for word in ("image", "limit", "maximum", "context", "previous_response", "expired")
                          if word in message]
            details = f" categories={','.join(categories)}" if categories else ""
            raise RuntimeError(f"Bedrock Responses request failed: HTTP {response.status_code} {error_type}{details}")
        return payload, latency_s

    @staticmethod
    def _assistant_message(text: str) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }

    def _developer_message(self) -> dict[str, Any]:
        content: dict[str, Any] = {"type": "input_text", "text": DEVELOPER_INSTRUCTIONS}
        if self.prompt_cache_mode == "explicit":
            content["prompt_cache_breakpoint"] = {"mode": "explicit"}
        return {"role": "developer", "content": [content]}

    def _summarize_and_compact(self) -> dict[str, Any]:
        trigger = self._compaction_trigger.copy()
        next_step = self._step + 1
        prompt = (
            "Create a concise navigation memory for the next context window. "
            f"The next action decision is step {next_step} of at most {self.max_steps}. "
            f"Episode goal: {self._instruction}\n"
            "Use the entire observation and action history. Summarize which visually "
            "distinct regions have been explored, landmarks and goal evidence, which "
            "routes appear unexplored, and where to search next and for what. The robot "
            "can descend stairs but cannot climb stairs; exclude routes that require "
            "upward stair travel. Separate observations from hypotheses; do not invent "
            "a floorplan or pose. The last action in the conversation has been executed "
            "by the simulator, but its visual result has not yet been sent. Use at most "
            "four entries per list, with each entry no longer than fifteen words.\n\n"
            f"Additional compaction guidance:\n{COMPACT_PROMPT}"
        )
        summary_message = {
            "role": "user",
            "content": [{"type": "input_text", "text": prompt}],
        }
        previous_response_id = self._previous_response_id
        if previous_response_id:
            summary_input = [summary_message]
        else:
            summary_input = [self._developer_message(), *self._history, summary_message]
        payload, summary_latency_s = self._post_responses(
            summary_input,
            output_schema=SUMMARY_SCHEMA,
            schema_name="navigation_summary",
            max_output_tokens=512,
            previous_response_id=previous_response_id,
        )
        summary_usage = self._record_usage(_response_usage(payload))
        raw_summary = _response_text(payload)
        try:
            summary = json.loads(raw_summary)
        except json.JSONDecodeError as exc:
            raise ValueError("Bedrock returned an invalid navigation summary") from exc
        recent_history = self._history[-4:]
        self._history = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Navigation memory carried across context compaction:\n"
                        + json.dumps(summary, ensure_ascii=False, separators=(",", ":")),
                    }
                ],
            },
            *recent_history,
        ]
        self._needs_compaction = False
        self._compaction_trigger = {}
        self._previous_response_id = None
        self._prompt_cache_key = self._new_prompt_cache_key()
        return {
            "summary": summary,
            "summary_usage": summary_usage,
            "summary_latency_s": summary_latency_s,
            "compact_latency_s": 0.0,
            "trigger": trigger,
            "chain_reset_after_compaction": True,
        }

    @staticmethod
    def _new_prompt_cache_key() -> str:
        return f"navverse-vln-{uuid4().hex}"

    def reset(self, instruction: str) -> None:
        self._instruction = str(instruction)
        if not self._instruction:
            raise ValueError("A navigation instruction is required before inference")
        self._step = 0
        self._history = []
        self._previous_response_id = None
        self._prompt_cache_key = self._new_prompt_cache_key()
        self._needs_compaction = False
        self._compaction_trigger = {}
        self._episode_usage = {name: 0 for name in _USAGE_FIELDS}

    def act(self, image: bytes, instruction: str | None = None) -> dict[str, Any]:
        if instruction is not None and str(instruction) != self._instruction:
            self.reset(str(instruction))
        if not self._instruction:
            raise ValueError("A navigation instruction is required before inference")

        maintenance = {}
        if self._needs_compaction:
            maintenance = self._summarize_and_compact()

        current_step = self._step + 1
        step_budget = (
            f"Current action decision: {current_step} of at most {self.max_steps}. "
            f"STOP range: about {self.stop_range_m:g} m is only an outer range for object goals; "
            "approach to near-touching before STOP, using short moves and fresh observations. "
            "Choose exactly one action for the newest RGB observation."
        )
        if self._step == 0:
            prompt = (
                f"Navigation goal: {self._instruction}\n"
                "Return exactly action and step_size. FORWARD step_size is a distance "
                "from 0.1 to 5 metres. For TURN_LEFT and TURN_RIGHT, step_size is an "
                "angle from 5 to 180 degrees; the action selects the direction. STOP "
                "uses step_size=0. Choose the travel distance from the visible free "
                "space and goal proximity; prefer short moves near obstacles or the target. "
                "The robot follows a smooth timed trajectory for at most 5 seconds of "
                "simulator time, then receives a new observation to replan.\n"
                f"{step_budget} Allowed actions: STOP, FORWARD, TURN_LEFT, TURN_RIGHT."
            )
        else:
            prompt = (
                "This is the next RGB observation in the same navigation episode. "
                "Use the retained observations and actions to assess progress, then choose "
                "one action and step_size for this current image. Each action runs for at "
                f"most 5 seconds of simulator time; a motion may be interrupted for a new "
                f"observation. Use the same units and ranges as before. {step_budget}"
            )
        message = {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": _image_data_url(image)},
            ],
        }
        previous_response_id = self._previous_response_id
        if previous_response_id:
            request_input = [message]
            context_transport = "previous_response_id"
        else:
            request_input = [self._developer_message(), *self._history, message]
            context_transport = "new_chain"
        payload, latency_s = self._post_responses(
            request_input,
            output_schema=ACTION_SCHEMA,
            schema_name="navigation_action",
            max_output_tokens=128,
            previous_response_id=previous_response_id,
        )
        usage = self._record_usage(_response_usage(payload))
        raw_response = _response_text(payload)
        if not raw_response:
            raise RuntimeError("Bedrock returned no final response")
        response_id = payload.get("id")
        if not isinstance(response_id, str) or not response_id:
            raise RuntimeError("Bedrock returned no response id for continuation")
        self._previous_response_id = response_id
        action, step_size = parse_action_response(raw_response)
        self._history.extend([message, self._assistant_message(raw_response)])
        self._step += 1
        used_tokens = usage.get("input_tokens")
        image_count = sum(
            part.get("type") == "input_image"
            for item in self._history
            for part in item.get("content", [])
        )
        if (used_tokens >= self.compact_at_fraction * BEDROCK_ASTRA_CONTEXT_WINDOW
                or (self.runtime == "bedrock-runtime" and image_count >= BEDROCK_IMAGE_COMPACTION_THRESHOLD)):
            self._needs_compaction = True
            self._compaction_trigger = {
                "context_tokens": used_tokens,
                "model_context_window": BEDROCK_ASTRA_CONTEXT_WINDOW,
                "context_image_count": image_count,
                "image_compaction_threshold": BEDROCK_IMAGE_COMPACTION_THRESHOLD,
            }

        return {
            "action": action,
            "step_size": step_size,
            "step": current_step,
            "max_steps": self.max_steps,
            "model": self.model,
            "bedrock_model": self.bedrock_model,
            "runtime": self.runtime,
            "prompt_cache_mode": self.prompt_cache_mode,
            "service_tier": payload.get("service_tier"),
            "reasoning_effort": self.reasoning_effort,
            "raw_response": raw_response,
            "call_id": response_id,
            "context_transport": context_transport,
            "latency_s": latency_s,
            "duration_ms": int(round(latency_s * 1000)),
            "usage": usage,
            "episode_usage": self._episode_usage.copy(),
            "thread_total_usage": self._episode_usage.copy(),
            "cache_hit_ratio": (
                usage["cached_input_tokens"] / usage["input_tokens"]
                if usage["input_tokens"] > 0
                else 0.0
            ),
            "episode_cache_hit_ratio": (
                self._episode_usage["cached_input_tokens"] / self._episode_usage["input_tokens"]
                if self._episode_usage["input_tokens"] > 0
                else 0.0
            ),
            "context_management": {
                "compact_at_fraction": self.compact_at_fraction,
                "compaction_pending": self._needs_compaction,
                "summary_reinjected": bool(maintenance),
                "maintenance": maintenance,
                "trigger": maintenance.get("trigger", self._compaction_trigger.copy()),
                "next_trigger": self._compaction_trigger.copy() if maintenance else {},
            },
        }

    def close(self) -> None:
        return None
