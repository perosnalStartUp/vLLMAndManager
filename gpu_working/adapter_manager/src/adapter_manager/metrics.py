from __future__ import annotations

from collections import Counter


class Metrics:
    """Small fixed-schema Prometheus text registry with no request-content labels."""

    def __init__(self) -> None:
        self._requests: Counter[tuple[str, int]] = Counter()
        self._loads: Counter[str] = Counter()
        self._errors: Counter[str] = Counter()
        self.in_flight = 0
        self.queue_depth = 0
        self.loaded_loras = 0
        self.completion_tokens_total = 0
        self.generation_count = 0
        self.generation_seconds_sum = 0.0
        self.last_output_tokens_per_second = 0.0
        self.gpu_available = 0
        self.gpu_count = 0
        self.gpu_memory_used_bytes = 0
        self.gpu_memory_total_bytes = 0

    def record_request(self, route: str, status_code: int) -> None:
        self._requests[(route, status_code)] += 1

    def record_load(self, result: str) -> None:
        self._loads[result] += 1

    def record_error(self, code: str) -> None:
        self._errors[code] += 1

    def record_generation(self, *, completion_tokens: int | None, duration_seconds: float) -> None:
        if duration_seconds < 0:
            raise ValueError("duration_seconds cannot be negative")
        self.generation_count += 1
        self.generation_seconds_sum += duration_seconds
        if completion_tokens is not None:
            if completion_tokens < 0:
                raise ValueError("completion_tokens cannot be negative")
            self.completion_tokens_total += completion_tokens
            if duration_seconds > 0:
                self.last_output_tokens_per_second = completion_tokens / duration_seconds

    def record_gpu(
        self,
        *,
        gpu_count: int,
        used_bytes: int,
        total_bytes: int,
    ) -> None:
        self.gpu_available = 1
        self.gpu_count = gpu_count
        self.gpu_memory_used_bytes = used_bytes
        self.gpu_memory_total_bytes = total_bytes

    def record_gpu_unavailable(self) -> None:
        self.gpu_available = 0

    def render(self) -> str:
        lines = [
            "# HELP adapter_manager_requests_total HTTP requests by route and status.",
            "# TYPE adapter_manager_requests_total counter",
        ]
        for (route, status), count in sorted(self._requests.items()):
            lines.append(
                "adapter_manager_requests_total"
                f'{{route="{self._escape(route)}",status="{status}"}} {count}'
            )
        lines.extend(
            [
                "# HELP adapter_manager_loads_total Adapter load results.",
                "# TYPE adapter_manager_loads_total counter",
            ]
        )
        for result, count in sorted(self._loads.items()):
            lines.append(f'adapter_manager_loads_total{{result="{self._escape(result)}"}} {count}')
        lines.extend(
            [
                "# HELP adapter_manager_errors_total Stable Adapter Manager errors.",
                "# TYPE adapter_manager_errors_total counter",
            ]
        )
        for code, count in sorted(self._errors.items()):
            lines.append(f'adapter_manager_errors_total{{code="{self._escape(code)}"}} {count}')
        lines.extend(
            [
                "# HELP adapter_manager_in_flight Current admitted requests.",
                "# TYPE adapter_manager_in_flight gauge",
                f"adapter_manager_in_flight {self.in_flight}",
                "# HELP adapter_manager_queue_depth Current bounded queue depth.",
                "# TYPE adapter_manager_queue_depth gauge",
                f"adapter_manager_queue_depth {self.queue_depth}",
                "# HELP adapter_manager_loaded_loras Current loaded LoRA adapters.",
                "# TYPE adapter_manager_loaded_loras gauge",
                f"adapter_manager_loaded_loras {self.loaded_loras}",
                "# HELP adapter_manager_completion_tokens_total Observed completion tokens.",
                "# TYPE adapter_manager_completion_tokens_total counter",
                f"adapter_manager_completion_tokens_total {self.completion_tokens_total}",
                "# HELP adapter_manager_generation_seconds Generation duration.",
                "# TYPE adapter_manager_generation_seconds summary",
                f"adapter_manager_generation_seconds_count {self.generation_count}",
                f"adapter_manager_generation_seconds_sum {self.generation_seconds_sum:.9f}",
                "# HELP adapter_manager_output_tokens_per_second Last measured output rate.",
                "# TYPE adapter_manager_output_tokens_per_second gauge",
                (
                    "adapter_manager_output_tokens_per_second "
                    f"{self.last_output_tokens_per_second:.9f}"
                ),
                "# HELP adapter_manager_gpu_available Whether physical GPU telemetry is available.",
                "# TYPE adapter_manager_gpu_available gauge",
                f"adapter_manager_gpu_available {self.gpu_available}",
                "# HELP adapter_manager_gpu_count Number of sampled GPUs.",
                "# TYPE adapter_manager_gpu_count gauge",
                f"adapter_manager_gpu_count {self.gpu_count}",
                "# HELP adapter_manager_gpu_memory_used_bytes Aggregate physical GPU memory used.",
                "# TYPE adapter_manager_gpu_memory_used_bytes gauge",
                f"adapter_manager_gpu_memory_used_bytes {self.gpu_memory_used_bytes}",
                (
                    "# HELP adapter_manager_gpu_memory_total_bytes "
                    "Aggregate physical GPU memory total."
                ),
                "# TYPE adapter_manager_gpu_memory_total_bytes gauge",
                f"adapter_manager_gpu_memory_total_bytes {self.gpu_memory_total_bytes}",
            ]
        )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _escape(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
