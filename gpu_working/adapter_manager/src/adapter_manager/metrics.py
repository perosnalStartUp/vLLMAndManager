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

    def record_request(self, route: str, status_code: int) -> None:
        self._requests[(route, status_code)] += 1

    def record_load(self, result: str) -> None:
        self._loads[result] += 1

    def record_error(self, code: str) -> None:
        self._errors[code] += 1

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
            ]
        )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _escape(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
