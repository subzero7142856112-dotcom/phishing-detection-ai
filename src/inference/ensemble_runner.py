"""
src/inference/ensemble_runner.py

Runs all loaded ExpertRunner instances on a single text or batch,
and returns a unified dict of raw expert outputs ready for fusion.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.inference.expert_runner import ExpertRunner

logger = logging.getLogger(__name__)


class EnsembleRunner:
    """
    Holds references to up to 3 ExpertRunner instances and runs them
    in sequence, collecting raw outputs into a single structured dict.

    Required experts:
        binary        – BinaryPhishingRiskExpert
        cyber_context – CybersecurityContextExpert
        intent_context – IntentContextExpert

    All three are required for full fusion.  Individual runners may be
    omitted for partial inference (e.g. during development), but a
    warning is logged for each missing expert.
    """

    EXPERT_KEYS = ("binary", "cyber_context", "intent_context")

    def __init__(
        self,
        binary_runner: Optional[ExpertRunner] = None,
        cyber_context_runner: Optional[ExpertRunner] = None,
        intent_context_runner: Optional[ExpertRunner] = None,
    ) -> None:
        self._runners: Dict[str, Optional[ExpertRunner]] = {
            "binary": binary_runner,
            "cyber_context": cyber_context_runner,
            "intent_context": intent_context_runner,
        }

        for key in self.EXPERT_KEYS:
            if self._runners[key] is None:
                logger.warning(
                    "EnsembleRunner: expert '%s' is not loaded. "
                    "Outputs for this expert will be missing.",
                    key,
                )

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_dirs(
        cls,
        binary_dir: Optional[str] = None,
        cyber_context_dir: Optional[str] = None,
        intent_context_dir: Optional[str] = None,
        device: Optional[str] = None,
    ) -> "EnsembleRunner":
        """
        Convenience constructor: load each expert from its model directory.

        Parameters
        ----------
        binary_dir, cyber_context_dir, intent_context_dir:
            Paths to directories produced by export_expert / training.
            Pass None to skip loading that expert.
        device:
            'cuda', 'cpu', or None (auto-detect).
        """

        _TASK_TYPES = {
            "binary": "binary",
            "cyber_context": "multilabel",
            "intent_context": "multiclass",
        }

        def _load(path: Optional[str], tag: str) -> Optional[ExpertRunner]:
            if path is None:
                return None
            try:
                task_type = _TASK_TYPES.get(tag, "binary")
                return ExpertRunner(model_dir=path, task_type=task_type, device=device)
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to load expert '%s' from '%s': %s", tag, path, exc)
                return None

        return cls(
            binary_runner=_load(binary_dir, "binary"),
            cyber_context_runner=_load(cyber_context_dir, "cyber_context"),
            intent_context_runner=_load(intent_context_dir, "intent_context"),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        text: str,
        optional_fields: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Run all available experts on *text* and return a merged output dict.

        Parameters
        ----------
        text:
            Pre-built input text (already formatted by text_builder).
        optional_fields:
            Optional numeric overrides, e.g.::

                {
                    "url_score": 0.6,
                    "sender_score": 0.1,
                    "rule_score": 0.0,
                    "blacklist_hit": 0.0,
                }

            Missing keys default to 0.0.

        Returns
        -------
        dict with keys:
            "binary"         – binary expert output dict (or {})
            "cyber_context"  – cyber-context expert output dict (or {})
            "intent_context" – intent-context expert output dict (or {})
            "optional"       – passthrough of optional_fields (defaults filled)
        """
        optional_fields = _fill_optional(optional_fields or {})
        result: Dict[str, Any] = {"optional": optional_fields}

        for key in self.EXPERT_KEYS:
            runner = self._runners[key]
            if runner is None:
                result[key] = {}
                continue
            try:
                result[key] = runner.predict_text(text)
            except Exception as exc:  # noqa: BLE001
                logger.error("Expert '%s' prediction failed: %s", key, exc)
                result[key] = {"error": str(exc)}

        return result

    def predict_batch(
        self,
        texts: List[str],
        optional_fields_list: Optional[List[Dict[str, float]]] = None,
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """
        Run all experts on a list of texts.

        Parameters
        ----------
        texts:
            List of pre-formatted input strings.
        optional_fields_list:
            List of optional-field dicts, one per text.  If shorter than
            *texts* or None, missing entries default to empty dicts.
        batch_size:
            Batch size forwarded to each ExpertRunner.

        Returns
        -------
        List of per-text result dicts (same structure as `predict`).
        """
        n = len(texts)
        if optional_fields_list is None:
            optional_fields_list = [{} for _ in range(n)]
        else:
            # Pad if necessary
            while len(optional_fields_list) < n:
                optional_fields_list.append({})

        # Collect per-expert batch results
        batch_outputs: Dict[str, List[Dict]] = {}
        for key in self.EXPERT_KEYS:
            runner = self._runners[key]
            if runner is None:
                batch_outputs[key] = [{} for _ in range(n)]
                continue
            try:
                batch_outputs[key] = runner.predict_batch(texts, batch_size=batch_size)
            except Exception as exc:  # noqa: BLE001
                logger.error("Expert '%s' batch prediction failed: %s", key, exc)
                batch_outputs[key] = [{"error": str(exc)} for _ in range(n)]

        # Zip into per-sample dicts
        results = []
        for i in range(n):
            results.append(
                {
                    "binary": batch_outputs["binary"][i],
                    "cyber_context": batch_outputs["cyber_context"][i],
                    "intent_context": batch_outputs["intent_context"][i],
                    "optional": _fill_optional(optional_fields_list[i]),
                }
            )
        return results

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def is_complete(self) -> bool:
        """Return True if all three experts are loaded."""
        return all(self._runners[k] is not None for k in self.EXPERT_KEYS)

    def loaded_experts(self) -> List[str]:
        """Return list of keys for which runners are loaded."""
        return [k for k in self.EXPERT_KEYS if self._runners[k] is not None]

    def __repr__(self) -> str:
        loaded = ", ".join(self.loaded_experts()) or "none"
        return f"EnsembleRunner(loaded=[{loaded}])"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_OPTIONAL_DEFAULTS: Dict[str, float] = {
    "url_score": 0.0,
    "sender_score": 0.0,
    "rule_score": 0.0,
    "blacklist_hit": 0.0,
}


def _fill_optional(d: Dict[str, float]) -> Dict[str, float]:
    """Return a copy of *d* with all optional keys filled to their defaults."""
    out = dict(_OPTIONAL_DEFAULTS)
    out.update({k: float(v) for k, v in d.items() if k in _OPTIONAL_DEFAULTS})
    return out
