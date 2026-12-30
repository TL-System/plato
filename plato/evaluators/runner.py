"""Runner utilities for configured structured evaluators."""

from __future__ import annotations

import logging
from typing import Any

import torch

from plato.config import Config
from plato.evaluators import registry
from plato.evaluators.base import EvaluationInput, EvaluationResult
from plato.evaluators.lighteval import LIGHTEVAL_EVALUATOR, check_exportable
from plato.trainers.strategies.base import TrainingContext

EVALUATION_RESULTS_KEY = "evaluation_results"
EVALUATION_PRIMARY_KEY = "evaluation_primary"


def _evaluation_fail_on_error() -> bool:
    """Return whether configured evaluator failures should abort execution."""
    evaluation_cfg = getattr(Config(), "evaluation", None)
    if evaluation_cfg is None:
        return False

    if isinstance(evaluation_cfg, dict):
        fail_on_error = evaluation_cfg.get("fail_on_error", False)
    else:
        fail_on_error = getattr(evaluation_cfg, "fail_on_error", False)

    return bool(fail_on_error)


def check_configured_evaluation(model: Any, tokenizer: Any | None) -> str | None:
    """Reject invalid settings before training or running an evaluator."""
    name = registry.configured_type(getattr(Config(), "evaluation", None))
    if name == LIGHTEVAL_EVALUATOR:
        check_exportable(model, tokenizer)
    return name


def run_configured_evaluation(
    *,
    model: Any,
    context: TrainingContext,
    trainer: Any | None = None,
    tokenizer: Any | None = None,
    config: dict[str, Any] | None = None,
    testset: Any | None = None,
    sampler: Any | None = None,
    local_metric: float | None = None,
) -> EvaluationResult | None:
    """Run the configured evaluator, storing normalized output in context state."""
    evaluator_type = check_configured_evaluation(model, tokenizer)
    if evaluator_type is None:
        context.state.pop(EVALUATION_RESULTS_KEY, None)
        context.state.pop(EVALUATION_PRIMARY_KEY, None)
        return None

    # A wrong setup stops the run; `fail_on_error` covers failed evaluations only.
    evaluator = registry.get()

    request = EvaluationInput(
        model=model,
        trainer=trainer,
        tokenizer=tokenizer,
        context=context,
        config=config,
        testset=testset,
        sampler=sampler,
        local_metric=local_metric,
    )
    previous_grad_enabled = torch.is_grad_enabled()
    try:
        result = evaluator.evaluate(request)
    except Exception:  # pragma: no cover - exercised via unit tests
        context.state.pop(EVALUATION_RESULTS_KEY, None)
        context.state.pop(EVALUATION_PRIMARY_KEY, None)
        if _evaluation_fail_on_error():
            raise

        logging.exception(
            "Configured evaluator '%s' failed; continuing without structured evaluation. "
            "Set evaluation.fail_on_error = true to make such failures fatal.",
            evaluator_type,
        )
        return None
    finally:
        torch.set_grad_enabled(previous_grad_enabled)

    payload = result.to_dict()

    context.state[EVALUATION_RESULTS_KEY] = {result.evaluator: payload}
    context.state[EVALUATION_PRIMARY_KEY] = {
        "evaluator": result.evaluator,
        "metric": result.primary_metric,
        "value": result.primary_value,
    }
    return result
