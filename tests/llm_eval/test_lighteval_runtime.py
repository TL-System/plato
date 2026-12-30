"""Real Lighteval pipeline tests using the llm_eval extra."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch

from plato.config import Config, ConfigNode
from plato.evaluators import registry
from plato.evaluators.runner import (
    EVALUATION_PRIMARY_KEY,
    EVALUATION_RESULTS_KEY,
    run_configured_evaluation,
)
from plato.trainers.strategies.base import TrainingContext
from tests.llm_eval import helpers


@pytest.fixture(autouse=True)
def restore_grad_mode():
    """Importing Lighteval can disable gradients before the evaluator runs."""
    enabled = torch.is_grad_enabled()
    try:
        yield
    finally:
        torch.set_grad_enabled(enabled)


@pytest.fixture
def runtime_assets(monkeypatch, tmp_path, temp_config):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    for original, local in helpers.make_offline_tasks(tmp_path):
        for attribute in (
            "hf_repo",
            "hf_subset",
            "hf_revision",
            "hf_avail_splits",
            "evaluation_splits",
            "few_shots_split",
            "few_shots_select",
            "generation_size",
        ):
            monkeypatch.setattr(original, attribute, getattr(local, attribute))
    Config().evaluation = ConfigNode.from_object(
        {
            "type": "lighteval",
            "device": "cpu",
            "dtype": "float32",
            "max_length": 64,
            "show_progress": False,
            "fail_on_error": True,
        }
    )
    return helpers.make_model_and_tokenizer()


def test_real_preset_pipeline_normalizes_metrics_and_refreshes_exports(
    runtime_assets, monkeypatch, record_property
):
    from datasets import load_dataset
    from lighteval.pipeline import Pipeline

    model, tokenizer = runtime_assets
    context = TrainingContext()
    observed_runs = []
    original_evaluate = Pipeline.evaluate

    def record_real_evaluate(pipeline):
        original_evaluate(pipeline)
        cache = pipeline.model._cache
        observed_runs.append(
            {
                "export": Path(pipeline.model_config.model_name),
                "output": Path(pipeline.evaluation_tracker.output_dir),
                "cache": cache.cache_dir,
                "responses": {
                    path.parent.parent.name: list(
                        load_dataset("parquet", data_files=str(path), split="train")
                    )
                    for path in cache.cache_dir.rglob("*.parquet")
                },
            }
        )

    monkeypatch.setattr(Pipeline, "evaluate", record_real_evaluate)
    assert registry.get().__class__.__name__ == "LightevalEvaluator"
    original_state = {key: value.clone() for key, value in model.state_dict().items()}
    result = run_configured_evaluation(
        model=model, tokenizer=tokenizer, context=context
    )

    assert result is not None
    expected = {
        key: pytest.approx(2 / 3)
        for key in (
            "ifeval_avg",
            "hellaswag",
            "arc_easy",
            "arc_challenge",
            "arc_avg",
            "piqa",
        )
    }
    assert result.metrics == expected
    assert result.primary_metric == "ifeval_avg"
    assert result.primary_value == pytest.approx(2 / 3)
    assert set(result.metadata["raw_metrics"]) == {
        "ifeval:0",
        "hellaswag:0",
        "arc:easy:0",
        "arc:challenge:0",
        "piqa_hf:0",
        "arc:_average:0",
        "all",
    }
    assert context.state[EVALUATION_PRIMARY_KEY]["value"] == pytest.approx(2 / 3)
    assert context.state[EVALUATION_RESULTS_KEY]["lighteval"] == result.to_dict()
    assert model.training
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original_state[key], rtol=0, atol=0)

    helpers.prefer_token(model, 1)
    second = run_configured_evaluation(
        model=model, tokenizer=tokenizer, context=context
    )
    assert second is not None
    assert second.metrics == {key: pytest.approx(1 / 3) for key in expected}
    assert observed_runs[0]["export"] != observed_runs[1]["export"]
    for observed in observed_runs:
        assert len(observed["responses"]) == 5
        assert all(len(rows) == 3 for rows in observed["responses"].values())
        assert not observed["export"].exists()
        assert not observed["output"].exists()
        assert not observed["cache"].exists()
    for observed, letter, token_id in zip(observed_runs, ("A", "B"), (0, 1)):
        assert all(
            row["sample"]["text"] == [letter]
            for row in observed["responses"]["piqa_hf|0"]
        )
        for row in observed["responses"]["arc:easy|0"]:
            logprobs = row["sample"]["logprobs"]
            assert logprobs[token_id] > logprobs[1 - token_id] + 7.9
    record_property(
        "actual_runtime_rounds",
        json.dumps(
            {
                "normalized": [result.to_dict(), second.to_dict()],
                "cache_responses": [
                    observed["responses"] for observed in observed_runs
                ],
                "temporary_artifact_cleanup": True,
            }
        ),
    )


def test_real_piqa_prompt_and_preset_task_contract(temp_config):
    from lighteval.tasks.registry import Registry

    from plato.evaluators.lighteval import (
        CUSTOM_TASKS_MODULE,
        _resolve_pipeline_tasks,
        _resolve_preset,
    )
    from plato.evaluators.lighteval_tasks import piqa_hf_prompt

    tasks = _resolve_pipeline_tasks(_resolve_preset("smollm_round_fast")["tasks"])
    task_registry = Registry(tasks=",".join(tasks), custom_tasks=CUSTOM_TASKS_MODULE)
    configs = {
        task.name: task.dataset_config for task in task_registry.load_tasks().values()
    }
    assert set(configs) == {
        "ifeval",
        "hellaswag",
        "arc:easy",
        "arc:challenge",
        "piqa_hf",
    }
    for name, metric in (
        ("hellaswag", "em"),
        ("arc:easy", "acc"),
        ("arc:challenge", "acc"),
        ("piqa_hf", "em"),
    ):
        assert [value.metric_name for value in configs[name].metrics] == [metric]
    assert set(configs["ifeval"].metrics[0].metric_name) == {
        "prompt_level_strict_acc",
        "prompt_level_loose_acc",
        "inst_level_strict_acc",
        "inst_level_loose_acc",
    }
    document = piqa_hf_prompt(
        {"goal": "Choose", "sol1": "first", "sol2": "second", "label": "1"}
    )
    assert document.task_name == ""
    assert document.choices == ["A", "B"]
    assert document.gold_index == 1
    assert document.query.endswith("A. first\nB. second\nAnswer: ")


@pytest.mark.parametrize("fail_on_error", [False, True])
def test_real_model_config_failure_clears_stale_results_and_exports(
    runtime_assets, monkeypatch, fail_on_error, record_property, caplog
):
    from plato.evaluators import lighteval

    model, tokenizer = runtime_assets
    Config().evaluation.fail_on_error = fail_on_error
    Config().evaluation.max_length = 0
    context = TrainingContext()
    context.state.update(
        {EVALUATION_RESULTS_KEY: {"stale": {}}, EVALUATION_PRIMARY_KEY: {"stale": 1}}
    )
    exports = []
    original_resolve = lighteval._resolve_model_reference

    def record_export(request, export_dir):
        reference = original_resolve(request, export_dir)
        exports.append(Path(reference.model_name))
        return reference

    monkeypatch.setattr(lighteval, "_resolve_model_reference", record_export)
    original_grad = torch.is_grad_enabled()
    if fail_on_error:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="max_length") as error:
            run_configured_evaluation(model=model, tokenizer=tokenizer, context=context)
        error_text = str(error.value)
    else:
        assert (
            run_configured_evaluation(model=model, tokenizer=tokenizer, context=context)
            is None
        )
        assert "continuing without structured evaluation" in caplog.text
        assert "max_length" in caplog.text
        error_text = caplog.text
    assert EVALUATION_RESULTS_KEY not in context.state
    assert EVALUATION_PRIMARY_KEY not in context.state
    assert torch.is_grad_enabled() == original_grad
    assert len(exports) == 1
    assert not exports[0].exists()
    record_property(
        "actual_negative_case",
        json.dumps(
            {
                "fail_on_error": fail_on_error,
                "error": error_text,
                "stale_context_cleared": True,
                "export_removed": True,
                "grad_mode_restored": True,
            }
        ),
    )


def test_real_missing_primary_metric_is_rejected(runtime_assets):
    model, tokenizer = runtime_assets
    Config().evaluation.primary_metric = "missing"
    Config().evaluation.max_samples = 1
    context = TrainingContext()
    context.state[EVALUATION_PRIMARY_KEY] = {"stale": 1}

    with pytest.raises(ValueError, match="Primary metric 'missing' missing"):
        run_configured_evaluation(model=model, tokenizer=tokenizer, context=context)

    assert EVALUATION_PRIMARY_KEY not in context.state
    assert EVALUATION_RESULTS_KEY not in context.state


@pytest.mark.parametrize("fail_on_error", [False, True])
def test_failure_after_actual_inference_cleans_exports(
    runtime_assets, monkeypatch, record_property, fail_on_error
):
    from lighteval.pipeline import Pipeline

    model, tokenizer = runtime_assets
    Config().evaluation.max_samples = 1
    Config().evaluation.fail_on_error = fail_on_error
    failure = RuntimeError("Deliberate error after actual inference and cache writes")
    observed = {}
    original_run_model = Pipeline._run_model

    def fail_after_real_work(pipeline):
        outputs = original_run_model(pipeline)
        assert sum(len(responses) for responses in outputs.values()) == 5
        cache = pipeline.model._cache.cache_dir
        assert len(list(cache.rglob("*.parquet"))) == 5
        observed.update(
            model=Path(pipeline.model_config.model_name),
            output=Path(pipeline.evaluation_tracker.output_dir),
            cache=cache,
        )
        raise failure

    monkeypatch.setattr(Pipeline, "_run_model", fail_after_real_work)
    context = TrainingContext()
    context.state.update(
        {EVALUATION_RESULTS_KEY: {"stale": {}}, EVALUATION_PRIMARY_KEY: {"stale": 1}}
    )
    if fail_on_error:
        with pytest.raises(RuntimeError) as error:
            run_configured_evaluation(model=model, tokenizer=tokenizer, context=context)
        assert error.value is failure
    else:
        assert (
            run_configured_evaluation(model=model, tokenizer=tokenizer, context=context)
            is None
        )

    assert all(not path.exists() for path in observed.values())
    assert EVALUATION_RESULTS_KEY not in context.state
    assert EVALUATION_PRIMARY_KEY not in context.state
    record_property(
        "actual_post_inference_failure",
        json.dumps(
            {
                "fail_on_error": fail_on_error,
                "response_count_before_injected_failure": 5,
                "cache_files_before_injected_failure": 5,
                "owned_copies_and_cache_removed": True,
                "stale_context_cleared": True,
                "exception": str(failure),
            }
        ),
    )


def test_real_hub_style_response_cache_is_per_run(record_property):
    from lighteval.models.transformers.transformers_model import TransformersModelConfig
    from lighteval.utils.cache_management import SampleCache

    paths = []
    with tempfile.TemporaryDirectory(prefix="plato-lighteval-cache-contract-") as owned:
        for index in (1, 2):
            cache_root = Path(owned) / str(index) / "sample-cache"
            config = TransformersModelConfig(
                model_name="example/model", cache_dir=str(cache_root)
            )
            cache = SampleCache(config)
            assert cache.cache_dir.is_relative_to(cache_root)
            assert cache.existing_indices == {}
            paths.append(cache.cache_dir)
        assert paths[0] != paths[1]
    assert all(not path.exists() for path in paths)
    record_property(
        "actual_hub_style_cache_contract",
        "Validated actual SampleCache path isolation; no Hub model inference claimed.",
    )
