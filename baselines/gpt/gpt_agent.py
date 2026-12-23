import math
from pathlib import Path
import time

import numpy as np

from baselines.base.http_action_agent import HTTPActionServerAgent
from baselines.gpt.pricing import aggregate_standard_api_costs, estimate_standard_api_cost


class GPTAgent(HTTPActionServerAgent):
    def __init__(self, args):
        self._gpt_usage_events = []
        self._gpt_episode_usage = {}
        self._gpt_thread_total_usage = {}
        self._gpt_model = getattr(args, "gpt_model", "gpt-6-astra")
        self._gpt_reasoning_effort = getattr(args, "gpt_reasoning_effort", "low")
        self._gpt_runtime = getattr(args, "gpt_provider", "codex")
        self._gpt_bedrock_model = ""
        repo_root = Path(__file__).resolve().parents[2]
        server_cli_args = [
            "--provider",
            self._gpt_runtime,
            "--reasoning-effort",
            self._gpt_reasoning_effort or "low",
            "--compact-at-fraction",
            str(getattr(args, "gpt_compact_at_fraction", 0.70)),
            "--stop-range-m",
            str(getattr(args, "gpt_stop_range_m", 1.6)),
            "--max-steps",
            str(getattr(args, "gpt_max_steps", 175)),
        ]
        if self._gpt_runtime == "bedrock":
            server_cli_args.extend(
                [
                    "--bedrock-region",
                    str(getattr(args, "gpt_bedrock_region", "us-west-2")),
                    "--bedrock-route",
                    str(getattr(args, "gpt_bedrock_route", "runtime")),
                ]
            )
            profile = str(getattr(args, "gpt_bedrock_profile", "") or "")
            endpoint = str(getattr(args, "gpt_bedrock_endpoint", "") or "")
            if profile:
                server_cli_args.extend(["--bedrock-profile", profile])
            if endpoint:
                server_cli_args.extend(["--bedrock-endpoint", endpoint])
        super().__init__(
            args,
            name="GPT",
            argument_prefix="gpt",
            serve_script=repo_root / "baselines" / "gpt" / "serve_gpt.py",
            default_checkpoint=getattr(args, "gpt_model", "gpt-6-astra"),
            default_port=8300,
            default_env_name="gpt",
            python_env_var="GPT_SERVER_PYTHON",
            server_cli_args=server_cli_args,
        )
        expected_actions = ["STOP", "FORWARD", "TURN_LEFT", "TURN_RIGHT"]
        if self.action_space_list != expected_actions:
            raise ValueError(
                "GPT requires action ids ordered as "
                f"{expected_actions}, got {self.action_space_list}"
            )

    def reset(self):
        super().reset()
        self._gpt_usage_events = []
        self._gpt_episode_usage = {}
        self._gpt_thread_total_usage = {}

    def _record_usage_event(self, result, usage, kind):
        if not usage:
            return
        cost = estimate_standard_api_cost(result.get("model", self._gpt_model), usage)
        self._gpt_usage_events.append(
            {
                "kind": kind,
                "step": int(result.get("step", self.l_step + 1)),
                "call_id": result.get("call_id"),
                "context_transport": result.get("context_transport"),
                "prompt_cache_mode": result.get("prompt_cache_mode"),
                "service_tier": result.get("service_tier"),
                "latency_s": result.get("latency_s"),
                "duration_ms": result.get("duration_ms"),
                "usage": usage,
                "api_standard_cost": cost,
            }
        )

    def act(self, obs, step_data_queue=None):
        del step_data_queue
        started = time.perf_counter()
        result = self._request_action(obs)
        latency_s = time.perf_counter() - started
        self._gpt_model = result.get("model", self._gpt_model)
        self._gpt_reasoning_effort = result.get("reasoning_effort", self._gpt_reasoning_effort)
        self._gpt_runtime = result.get("runtime", self._gpt_runtime)
        self._gpt_bedrock_model = result.get("bedrock_model", self._gpt_bedrock_model)
        self._record_usage_event(result, result.get("usage") or {}, "action")
        maintenance = (result.get("context_management") or {}).get("maintenance") or {}
        self._record_usage_event(result, maintenance.get("summary_usage") or {}, "summary")
        self._gpt_episode_usage = dict(result.get("episode_usage") or self._gpt_episode_usage)
        self._gpt_thread_total_usage = dict(
            result.get("thread_total_usage") or self._gpt_thread_total_usage
        )
        self.l_step += 1
        self.vis_frames["rgb"].append(obs["rgb"].copy())

        if self.max_steps > 0 and self.l_step >= self.max_steps:
            return {"action": "STOP"}

        action_id = int(result.get("action_id", -1))
        if not 0 <= action_id < len(self.action_space_list):
            raise RuntimeError(f"GPT returned invalid action_id={action_id}: {result}")
        action = self.action_space_list[action_id]
        if str(result.get("action", "")).upper() != action:
            raise RuntimeError(f"GPT action/action_id mismatch: {result}")
        if action == "STOP":
            return {"action": "STOP"}

        step_size = float(result.get("step_size", float("nan")))
        min_size, max_size = (0.1, 5.0) if action == "FORWARD" else (5.0, 180.0)
        if not math.isfinite(step_size) or not min_size <= step_size <= max_size:
            raise RuntimeError(f"GPT returned invalid {action} step_size={step_size}: {result}")

        position = np.asarray(obs["position"], dtype=np.float64)
        yaw = self._yaw_from_xyzw(obs["rotation"])
        target = position.copy()
        target_yaw = yaw
        if action == "FORWARD":
            target[0] += step_size * math.cos(yaw)
            target[1] += step_size * math.sin(yaw)
            unit = "m"
        else:
            direction = 1.0 if action == "TURN_LEFT" else -1.0
            target_yaw = (yaw + direction * math.radians(step_size) + math.pi) % (
                2.0 * math.pi
            ) - math.pi
            unit = "deg"

        waypoint = [[float(target[0]), float(target[1]), float(target_yaw)]]
        print(
            f"[{self.name} step {self.l_step - 1}] latency={latency_s * 1000:.2f}ms "
            f"action={action} step_size={step_size:g}{unit} waypoint={waypoint[0]}"
        )
        return {"waypoint": waypoint}

    def get_result_info(self):
        cost_entries = [event["api_standard_cost"] for event in self._gpt_usage_events]
        api_standard_cost = aggregate_standard_api_costs(cost_entries)
        event_usage = api_standard_cost.get("token_usage", {})
        thread_usage = self._gpt_thread_total_usage
        token_fields = (
            "input_tokens",
            "cached_input_tokens",
            "cache_write_input_tokens",
            "output_tokens",
            "reasoning_output_tokens",
            "total_tokens",
        )
        if thread_usage:
            differences = {
                name: int(thread_usage.get(name, 0)) - int(event_usage.get(name, 0))
                for name in token_fields
                if int(thread_usage.get(name, 0)) != int(event_usage.get(name, 0))
            }
            api_standard_cost["accounting"] = {
                "status": "complete" if not differences else "unattributed_thread_usage",
                "costed_usage_source": "recorded_action_and_summary_requests",
                "thread_total_matches_recorded_requests": not differences,
                "thread_total_minus_recorded_tokens": differences,
            }
        else:
            api_standard_cost["accounting"] = {
                "status": "thread_total_unavailable",
                "costed_usage_source": "recorded_action_and_summary_requests",
                "thread_total_matches_recorded_requests": None,
                "thread_total_minus_recorded_tokens": {},
            }
        return {
            "model": self._gpt_model,
            "gpt_runtime": self._gpt_runtime,
            "gpt_bedrock_model": self._gpt_bedrock_model,
            "gpt_reasoning_effort": self._gpt_reasoning_effort,
            "gpt_policy_decisions": self.l_step,
            "gpt_usage_events": self._gpt_usage_events,
            "gpt_episode_usage": self._gpt_episode_usage,
            "gpt_thread_total_usage": self._gpt_thread_total_usage,
            "gpt_api_standard_cost": api_standard_cost,
        }
