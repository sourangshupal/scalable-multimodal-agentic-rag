from __future__ import annotations

import threading
from collections import defaultdict


class MetricsRegistry:
    def __init__(self, max_samples: int = 10000) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = defaultdict(list)
        self._max_samples = max_samples

    @staticmethod
    def _label_items(labels: dict[str, str]) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((str(k), str(v)) for k, v in labels.items()))

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = (name, self._label_items(labels))
        with self._lock:
            self._counters[key] += value

    def observe(self, name: str, value: float, **labels: str) -> None:
        key = (name, self._label_items(labels))
        with self._lock:
            samples = self._histograms[key]
            samples.append(float(value))
            if len(samples) > self._max_samples:
                del samples[: len(samples) - self._max_samples]

    def counter_value(self, name: str, **labels: str) -> float:
        key = (name, self._label_items(labels))
        with self._lock:
            return self._counters.get(key, 0.0)

    def histogram_summary(self, name: str) -> dict[str, float]:
        with self._lock:
            values = [v for (n, _), samples in self._histograms.items() if n == name for v in samples]
        if not values:
            return {"count": 0.0, "sum": 0.0, "avg": 0.0}
        ordered = sorted(values)
        p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
        return {"count": float(len(values)), "sum": float(sum(values)), "avg": float(sum(values) / len(values)), "p95": float(p95)}

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            counters = dict(self._counters)
            histograms = {k: list(v) for k, v in self._histograms.items()}

        def fmt_labels(labels: tuple[tuple[str, str], ...]) -> str:
            if not labels:
                return ""
            return "{" + ",".join(f'{k}="{v}"' for k, v in labels) + "}"

        counter_names = sorted({name for (name, _) in counters})
        for name in counter_names:
            lines.append(f"# TYPE {name} counter")
            for (n, labels), value in sorted(counters.items()):
                if n == name:
                    lines.append(f"{name}{fmt_labels(labels)} {value}")
        hist_names = sorted({name for (name, _) in histograms})
        for name in hist_names:
            lines.append(f"# TYPE {name} summary")
            seen_labels: dict[str, float] = {}
            for (n, labels), samples in histograms.items():
                if n != name:
                    continue
                ordered = sorted(samples)
                p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if ordered else 0.0
                base = fmt_labels(labels)
                lines.append(f"{name}_count{base} {len(samples)}")
                lines.append(f"{name}_sum{base} {sum(samples)}")
                lines.append(f"{name}_p95{base} {p95}")
                seen_labels[base] = p95
        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()
