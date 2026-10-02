"""Spend tracking and budget caps (NFR: GPU hours, $ LLM spend).

Only real work is charged: a cache hit costs nothing. Spend is persisted so a
resumed run respects the cap across restarts.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from autorag.dsl.schema import Price
from autorag.llm import CLAUDE_PRICES
from autorag.log import get_logger

log = get_logger(__name__)


class BudgetExhaustedError(RuntimeError):
    """Raised before work that the remaining budget cannot cover."""


class PriceTable:
    """USD per million tokens. Offline models cost nothing unless priced in the config."""

    def __init__(self, overrides: dict[str, Price] | None = None) -> None:
        self._prices: dict[str, tuple[float, float]] = dict(CLAUDE_PRICES)
        for model, price in (overrides or {}).items():
            self._prices[model] = (price.input_per_mtok, price.output_per_mtok)
        self._warned: set[str] = set()

    @staticmethod
    def billable(model: str) -> bool:
        """Whether calls to this model spend real money. Notional prices set for
        offline models shape the cost metric but never draw down the budget."""
        return model.startswith("claude-")

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price = self._prices.get(model)
        if price is None:
            if model.startswith("claude-") and model not in self._warned:
                self._warned.add(model)
                log.warning("unpriced_model", model=model, hint="add it under `pricing:`")
            return 0.0
        return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


class Budget:
    def __init__(
        self,
        usd_cap: float | None = None,
        compute_hours_cap: float | None = None,
        state_path: Path | None = None,
    ) -> None:
        self.usd_cap = usd_cap
        self.compute_hours_cap = compute_hours_cap
        self._state_path = state_path
        self._lock = threading.Lock()
        self.spent_usd = 0.0
        self.compute_seconds = 0.0
        if state_path and state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.spent_usd = float(state.get("spent_usd", 0.0))
            self.compute_seconds = float(state.get("compute_seconds", 0.0))

    @property
    def compute_hours(self) -> float:
        return self.compute_seconds / 3600.0

    @property
    def exhausted(self) -> bool:
        over_usd = self.usd_cap is not None and self.spent_usd >= self.usd_cap
        over_compute = (
            self.compute_hours_cap is not None and self.compute_hours >= self.compute_hours_cap
        )
        return over_usd or over_compute

    def check(self, what: str = "") -> None:
        if self.exhausted:
            raise BudgetExhaustedError(
                f"budget exhausted before {what or 'more work'}: "
                f"${self.spent_usd:.2f} of ${self.usd_cap or 0:.2f}, "
                f"{self.compute_hours:.2f} of {self.compute_hours_cap or 0:.2f} compute hours"
            )

    def charge_usd(self, amount: float, what: str) -> None:
        if amount <= 0:
            return
        with self._lock:
            self.spent_usd += amount
            self._persist()
        log.debug("spend", usd=amount, what=what, total=self.spent_usd)

    def charge_compute(self, seconds: float, what: str) -> None:
        if seconds <= 0:
            return
        with self._lock:
            self.compute_seconds += seconds
            self._persist()
        log.debug("compute", seconds=seconds, what=what)

    def _persist(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(
            json.dumps({"spent_usd": self.spent_usd, "compute_seconds": self.compute_seconds}),
            encoding="utf-8",
        )

    def snapshot(self) -> dict[str, float | None]:
        return {
            "spent_usd": round(self.spent_usd, 4),
            "usd_cap": self.usd_cap,
            "compute_hours": round(self.compute_hours, 4),
            "compute_hours_cap": self.compute_hours_cap,
        }
