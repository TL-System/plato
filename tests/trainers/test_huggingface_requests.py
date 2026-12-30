"""What a Hugging Face callback asks for is about the client that trains now."""

import json
from pathlib import Path

import pytest
from transformers import TrainerCallback

from plato.config import Config
from plato.datasources import registry
from plato.trainers import huggingface
from plato.trainers.strategies import CustomCollateFnDataLoaderStrategy
from plato.utils.checkpoint_paths import checkpoint_name
from tests.integration.utils import configure_environment
from tests.test_utils.qwen3 import create_tiny_qwen3, reference_config
from tests.trainers.test_huggingface_accumulation import FIVE_ROWS, RegressionModel


class Model(RegressionModel):
    """Remember which rows it was tested with."""

    def __init__(self):
        super().__init__()
        self.tested: list[int] = []

    def forward(self, input_ids, labels, **kwargs):
        if not self.training:
            self.tested += input_ids[:, 1].tolist()
        return super().forward(input_ids, labels, **kwargs)


class Ask(TrainerCallback):
    """Ask for a test, a save and a stop. Write down what happens, from any process."""

    def __init__(self, path, stop_in="on_evaluate"):
        self.path, self.stop_in = str(path), stop_in

    def note(self, **values):
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(json.dumps(values) + "\n")

    def on_train_begin(self, args, state, control, train_dataloader=None, **kwargs):
        assert train_dataloader is not None
        rows = train_dataloader.dataset
        self.note(event="begin", rows=[row["input_ids"][1] for row in rows])

    def on_step_end(self, args, state, control, **kwargs):
        control.should_evaluate = control.should_save = state.global_step == 1
        return control

    def answered(self, name, state, control, **values):
        self.note(event=name, step=state.global_step, **values)
        if state.global_step:
            control.should_training_stop = name == self.stop_in
        return control

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        assert isinstance(model, Model) and metrics is not None
        tested, model.tested = model.tested, []
        return self.answered(
            "on_evaluate", state, control, tested=tested, metrics=sorted(metrics)
        )

    def on_save(self, args, state, control, **kwargs):
        return self.answered("on_save", state, control)

    def on_train_end(self, args, state, control, **kwargs):
        self.note(event="end", step=state.global_step)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Return a function that trains clients in this process, one after the other."""

    def refuse(**kwargs):
        raise AssertionError("A callback must not open the data.")

    monkeypatch.setattr(registry, "get", refuse)

    def train(clients, *callbacks, worker=False):
        config = reference_config(create_tiny_qwen3(tmp_path / "model"))
        config["trainer"].pop("max_concurrency", None)
        config["trainer"].update(
            optimizer="SGD", batch_size=1, epochs=2
        )
        if worker:
            config["trainer"]["max_concurrency"] = 1
        config["parameters"]["optimizer"] = {"lr": 0.001}
        with configure_environment(config, runtime_root=tmp_path):
            Config().params["session_id"] = "run"
            trainer = huggingface.Trainer(model=Model(), callbacks=list(callbacks))
            for client_id, (rows, testset, sampler) in clients.items():
                trainer.set_client_id(client_id)
                trainer.current_round = 1
                trainer.set_test_data(testset, sampler)
                trainer.train(rows, None)
            models = Path(Config().params["model_path"])
            server_model = checkpoint_name(
                Config().trainer.model_name, suffix=".safetensors"
            )
            assert not (models / server_model).exists()
            return trainer, list(models.rglob("*requested*.safetensors"))

    return train


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_both_callback_evaluations_use_the_strategy_metric(tmp_path):
    class Reward(huggingface.TestingStrategy):
        metric = "reward"

        def test_model(self, model, config, testset, sampler, context):
            return -1.0

    notes = tmp_path / "notes"
    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    config["trainer"].pop("max_concurrency", None)
    with configure_environment(config, runtime_root=tmp_path):
        trainer = huggingface.Trainer(
            model=Model(), callbacks=[Ask(notes)], testing_strategy=Reward()
        )
        trainer.set_client_id(1)
        trainer.set_test_data(FIVE_ROWS, None)
        trainer.train(FIVE_ROWS, None)
        assert trainer.test(FIVE_ROWS) == -1
    assert [e["metrics"] for e in events(notes) if e["event"] == "on_evaluate"] == [
        ["reward"],
        ["reward"],
    ]


@pytest.mark.parametrize("worker", [False, True], ids=["in-process", "worker"])
def test_requests_use_the_data_and_the_file_of_the_client(run, tmp_path, worker):
    notes = tmp_path / "notes"
    clients = {
        1: (FIVE_ROWS[:2], FIVE_ROWS[2:], [0, 1]),
        2: (FIVE_ROWS[2:4], FIVE_ROWS[:3], None),
    }
    _, files = run(clients, Ask(notes), worker=worker)
    seen = [event for event in events(notes) if event["event"] in ("begin", "on_evaluate")]
    begin_1, test_1, begin_2, test_2 = seen
    assert (begin_1["rows"], begin_2["rows"]) == ([2, 3], [4, 5])
    assert sorted(test_1["tested"]) == [4, 5] and test_2["tested"] == [2, 3, 4]
    assert test_1["metrics"] == test_2["metrics"] == ["perplexity"]
    # The stop of the first client at step 1 was over for the second one.
    assert [e["step"] for e in events(notes) if e["event"] == "end"] == [1, 1]

    assert len(files) == 2
    assert {file.parent.relative_to(file.parents[3]) for file in files} == {
        Path("private/run/huggingface")
    }


@pytest.mark.parametrize("stop_in", ["on_evaluate", "on_save"])
def test_a_stop_asked_for_in_an_answer_takes_effect_at_once(run, tmp_path, stop_in):
    notes = tmp_path / "notes"
    trainer, _ = run({1: (FIVE_ROWS, FIVE_ROWS, None)}, Ask(notes, stop_in))
    assert trainer.context.state["local_optimizer_steps"] == 1
    assert trainer.current_epoch == 1


def test_a_test_without_test_data_warns_once(run, tmp_path, caplog):
    notes = tmp_path / "notes"
    clients = {1: (FIVE_ROWS, None, None), 2: (FIVE_ROWS, None, None)}
    trainer, _ = run(clients, Ask(notes))
    assert trainer.context.state["local_optimizer_steps"] == 10
    assert "on_evaluate" not in [event["event"] for event in events(notes)]
    assert len([m for m in caplog.messages if "has no test set" in m]) == 1


def test_only_a_trainer_with_callbacks_keeps_the_test_data(run):
    trainer, _ = run({1: (FIVE_ROWS, FIVE_ROWS, None)})
    assert trainer._test_data == (None, None)


def test_the_trainer_takes_other_strategies(run, tmp_path):
    parts = {
        "data_loader_strategy": CustomCollateFnDataLoaderStrategy(collate_fn=list),
        "training_step_strategy": huggingface.HuggingFaceTrainingStepStrategy(),
        "testing_strategy": huggingface.HuggingFaceTestingStrategy(),
    }
    own, _ = run({})
    config = reference_config(tmp_path / "model")
    with configure_environment(config, runtime_root=tmp_path):
        trainer = huggingface.Trainer(model=Model(), **parts)
        for name, part in parts.items():
            assert getattr(trainer, name) is part
            assert getattr(own, name) is not None
