"""Federated learning server for Favor, K-Center and FedAvg on MNIST."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from favor_agent import FavorAgent
from favor_selection_strategy import FavorSelectionStrategy, KCenterSelectionStrategy

from plato.clients.transport import TransportLimits
from plato.config import Config
from plato.servers import fedavg
from plato.trainers.strategies.testing import format_score, metric_for


def resolve_agent_dir(favor_cfg: Any) -> Path:
    """Resolve the Favor agent directory relative to Plato's base_path."""
    raw = favor_cfg.get("agent_path", "favor/agent")
    path = Path(raw)
    if path.is_absolute():
        return path
    return Path(Config().params["base_path"]) / path


class Server(fedavg.Server):
    """Server supporting Favor (train/eval), K-Center and FedAvg baselines."""

    def __init__(
        self, model=None, datasource=None, algorithm=None, trainer=None, callbacks=None
    ) -> None:
        favor_cfg = Config().server.get("favor", {})
        self.selection_mode = str(favor_cfg.get("selection", "favor")).lower()
        self.training_mode = str(favor_cfg.get("mode", "eval")).lower() == "train"
        self.agent_dir = resolve_agent_dir(favor_cfg)
        self._favor_cfg = favor_cfg
        self._needs_profiling = self.selection_mode in ("kcenter", "favor")
        self._profiling = False
        self._regular_per_round = int(Config().clients.per_round)
        self._target_score: float | None = None

        if self.selection_mode not in ("favor", "kcenter", "fedavg"):
            raise ValueError(
                "server.favor.selection must be 'favor', 'kcenter', or 'fedavg', "
                f"got {self.selection_mode!r}."
            )

        if self.selection_mode != "fedavg" and Config().args.resume:
            raise SystemExit(
                "Favor and K-Center do not support --resume mid-episode. "
                "Start a new episode without --resume."
            )

        strategy = None
        if self.selection_mode == "kcenter":
            strategy = KCenterSelectionStrategy()
        elif self.selection_mode == "favor":
            if self.training_mode and int(Config().clients.per_round) != 1:
                raise ValueError(
                    "Favor training selects one device per round "
                    "(set clients.per_round = 1)."
                )
            agent = self._load_or_create_agent(favor_cfg)
            strategy = FavorSelectionStrategy(agent=agent, training=self.training_mode)

        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            client_selection_strategy=strategy,
        )

    def _load_or_create_agent(self, favor_cfg: Any) -> FavorAgent:
        state_file = self.agent_dir / "state.json"
        if state_file.is_file():
            agent = FavorAgent.load(self.agent_dir, load_replay=self.training_mode)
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

        return FavorAgent(
            num_clients=int(Config().clients.total_clients),
            pca_components=int(favor_cfg.get("pca_components", 100)),
            hidden_units=int(favor_cfg.get("hidden_units", 512)),
            reward_base=float(favor_cfg.get("reward_base", 64.0)),
            discount=float(favor_cfg.get("discount", 0.99)),
            lr=float(favor_cfg.get("lr", 1e-4)),
            target_update_steps=int(favor_cfg.get("target_update_steps", 100)),
            random_rounds=int(favor_cfg.get("random_rounds", 50)),
            replay_capacity=int(favor_cfg.get("replay_capacity", 2000)),
            replay_batch_size=int(favor_cfg.get("replay_batch_size", 32)),
            updates_per_round=int(favor_cfg.get("updates_per_round", 1)),
            seed=int(getattr(Config().server, "random_seed", 1)),
        )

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
        self._needs_profiling = False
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
        if loss is not None:
            logging.info(
                "[Favor] Round %d: %s reward=%.4f ddqn_loss=%.6f (train_steps=%d).",
                self.current_round,
                score,
                reward,
                loss,
                self.client_selection_strategy.agent.train_steps,
            )
        else:
            logging.info(
                "[Favor] Round %d: %s reward=%.4f.",
                self.current_round,
                score,
                reward,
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
        if reached:
            agent.target_endings += 1
            ended_by = "target_accuracy"
        else:
            agent.limit_endings += 1
            ended_by = "round_limit"

        logging.info(
            "[Favor] Episode %d ended by %s after %d rounds "
            "(%s, return=%.4f, unique_clients=%d, limit_endings=%d/%d).",
            agent.episodes_completed,
            ended_by,
            self.current_round,
            score,
            strategy.episode_return,
            len(counts),
            agent.limit_endings,
            agent.episodes_completed,
        )
        agent.save(self.agent_dir)

        summary = {
            "episode": agent.episodes_completed,
            "rounds": self.current_round,
            "final_accuracy": measured,
            "reached_target": reached,
            "ended_by": ended_by,
            "discounted_return": strategy.episode_return,
            "total_env_steps": agent.total_env_steps,
            "train_steps": agent.train_steps,
            "unique_clients": len(counts),
            "top_clients": counts.most_common(10),
        }
        history_path = self.agent_dir / "episode_history.jsonl"
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(summary) + "\n")
