"""Federated learning server for Favor, K-Center and FedAvg on MNIST."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from favor_agent import FavorAgent, settings_from_config
from favor_selection_strategy import FavorSelectionStrategy, KCenterSelectionStrategy

from plato.clients.transport import TransportLimits
from plato.config import Config
from plato.servers import fedavg
from plato.trainers.strategies.testing import format_score, metric_for


def resolve_agent_dir(favor_cfg: Any) -> Path:
    """Resolve the Favor agent directory relative to Plato's base_path."""
    path = Path(favor_cfg.get("agent_path", "favor/agent"))
    return path if path.is_absolute() else Path(Config().params["base_path"]) / path


class Server(fedavg.Server):
    """Server supporting Favor (train/eval), K-Center and FedAvg baselines."""

    def __init__(
        self, model=None, datasource=None, algorithm=None, trainer=None, callbacks=None
    ) -> None:
        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
        )
        config = Config()
        favor_cfg = config.server.get("favor", {})
        self.selection_mode = str(favor_cfg.get("selection", "favor")).lower()
        self.training_mode = str(favor_cfg.get("mode", "eval")).lower() == "train"
        self.agent_dir = resolve_agent_dir(favor_cfg)
        self._needs_profiling = self.selection_mode in ("kcenter", "favor")
        self._profiling = False
        self._target_score: float | None = None

        self._check_config(config)

        if self.selection_mode == "kcenter":
            self.client_selection_strategy = KCenterSelectionStrategy()
        elif self.selection_mode == "favor":
            agent = self._load_or_create_agent(config)
            self.client_selection_strategy = FavorSelectionStrategy(
                agent=agent, training=self.training_mode
            )

    def _check_config(self, config: Any) -> None:
        if self.selection_mode not in ("favor", "kcenter", "fedavg"):
            raise ValueError(
                "server.favor.selection must be 'favor', 'kcenter', or 'fedavg', "
                f"got {self.selection_mode!r}."
            )
        if self.selection_mode == "fedavg":
            return
        if config.args.resume:
            raise SystemExit(
                "Favor and K-Center do not support --resume mid-episode. "
                "Start a new episode without --resume."
            )
        if self.asynchronous_mode:
            raise ValueError("Favor and K-Center require synchronous training.")
        if self.disable_clients:
            raise ValueError(
                "Favor and K-Center require Plato to start clients itself."
            )
        if getattr(config.algorithm, "cross_silo", False):
            raise ValueError("Favor and K-Center do not support cross-silo training.")
        if self.selection_mode == "favor" and self.training_mode:
            if not self.do_test:
                raise ValueError(
                    "Training the Favor agent requires server.do_test = true."
                )
            if int(config.clients.per_round) != 1:
                raise ValueError(
                    "Favor training selects one device per round "
                    "(set clients.per_round = 1)."
                )

    def _load_or_create_agent(self, config: Any) -> FavorAgent:
        expected = settings_from_config(config)
        state_file = self.agent_dir / "state.json"
        if state_file.is_file():
            agent = FavorAgent.load(
                self.agent_dir, training=self.training_mode, expected=expected
            )
            logging.info(
                "[Favor] Loaded agent from %s (episodes=%d, env_steps=%d, "
                "train_steps=%d).",
                self.agent_dir,
                agent.episodes_completed,
                agent.total_env_steps,
                agent.train_steps,
            )
            return agent

        if not self.training_mode:
            raise FileNotFoundError(
                f"No trained Favor agent found at {self.agent_dir}. "
                "Run train_agent.py first."
            )
        return FavorAgent(expected)

    def configure(self) -> None:
        super().configure()
        self._regular_per_round = self.clients_per_round
        metric, _ = metric_for(self.trainer)
        self._target_score = fedavg.check_target(Config().trainer, metric)

    def training_will_start(self) -> None:
        super().training_will_start()
        if self._needs_profiling:
            self._profiling = True
            self._set_round_size(self.total_clients)
            logging.info(
                "[%s] Starting first pass over all %d devices (not counted in rounds).",
                self,
                self.total_clients,
            )

    @property
    def _batched(self) -> bool:
        return super()._batched or (
            self._profiling and self.current_round > 0 and not self._fixed_ids
        )

    def _set_round_size(self, count: int) -> None:
        self.uplink_bandwidth *= self.clients_per_round
        self.clients_per_round = self.context.clients_per_round = count
        self.uplink_bandwidth /= self.clients_per_round
        self.transport_limits = TransportLimits.from_config(count)

    def customize_server_response(self, server_response: dict, client_id) -> dict:
        if self._profiling:
            server_response["current_round"] = 0
        return server_response

    async def _process_reports(self) -> None:
        if not self._profiling:
            await super()._process_reports()
            return

        client_weights = {update.client_id: update.payload for update in self.updates}
        if isinstance(self.client_selection_strategy, KCenterSelectionStrategy):
            self.client_selection_strategy.initialize_profiles(
                client_weights,
                num_clusters=self._regular_per_round,
                rng=self.context.rng,
            )
        elif isinstance(self.client_selection_strategy, FavorSelectionStrategy):
            global_weights = self.require_algorithm().extract_weights()
            self.client_selection_strategy.initialize_profiles(
                global_weights, client_weights
            )

        logging.info(
            "[%s] First pass finished for %d devices; starting round 1.",
            self,
            len(client_weights),
        )
        self._profiling = False
        self._set_round_size(self._regular_per_round)
        self.current_round = self.context.current_round = 0

    async def wrap_up(self) -> None:
        if self.current_round == 0:
            return
        await super().wrap_up()

    def clients_processed(self) -> None:
        super().clients_processed()
        if not isinstance(self.client_selection_strategy, FavorSelectionStrategy):
            return

        target = 1.0 if self._target_score is None else float(self._target_score)
        measured = self._measured_accuracy()
        reached = self._reached_target(measured) is not None
        global_weights = self.require_algorithm().extract_weights()
        reward, loss = self.client_selection_strategy.record_round_outcome(
            self.updates,
            global_weights,
            accuracy=float(measured),
            target=target,
            reached_target=reached,
        )
        score = format_score(self.trainer, measured)
        detail = (
            f" ddqn_loss={loss:.6f} (train_steps="
            f"{self.client_selection_strategy.agent.train_steps})"
            if loss is not None
            else ""
        )
        logging.info(
            "[Favor] Round %d: %s reward=%.4f%s.",
            self.current_round,
            score,
            reward,
            detail,
        )

    def server_will_close(self) -> None:
        super().server_will_close()
        if not isinstance(self.client_selection_strategy, FavorSelectionStrategy):
            return
        strategy = self.client_selection_strategy
        if self._profiling or strategy.episode_steps == 0:
            return

        measured = float(self._measured_accuracy())
        reached = self._reached_target(measured) is not None
        score = format_score(self.trainer, measured)
        selected_flat = [cid for row in strategy.selected_history for cid in row]
        counts = Counter(selected_flat)

        if not self.training_mode:
            logging.info(
                "[Favor] Evaluation finished after %d rounds "
                "(%s, reached_target=%s, unique_clients=%d).",
                self.current_round,
                score,
                reached,
                len(counts),
            )
            return

        agent = strategy.agent
        agent.episodes_completed += 1
        ended_by = "target_accuracy" if reached else "round_limit"
        if reached:
            agent.target_endings += 1
        else:
            agent.limit_endings += 1

        logging.info(
            "[Favor] Episode %d ended by %s after %d rounds "
            "(%s, return=%.4f, unique_clients=%d, limit_endings=%d/%d).",
            agent.episodes_completed, ended_by, self.current_round, score,
            strategy.episode_return, len(counts), agent.limit_endings,
            agent.episodes_completed,
        )
        agent.save(self.agent_dir)
        summary = {
            "episode": agent.episodes_completed, "rounds": self.current_round,
            "final_accuracy": measured, "reached_target": reached, "ended_by": ended_by,
            "discounted_return": strategy.episode_return,
            "total_env_steps": agent.total_env_steps, "train_steps": agent.train_steps,
            "unique_clients": len(counts), "top_clients": counts.most_common(10),
        }
        with (self.agent_dir / "episode_history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
