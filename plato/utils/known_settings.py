"""Warn about misspelled settings and reject invalid values at startup."""

import logging
import math
from difflib import get_close_matches

# Plato and its examples read these. A new setting must be added here.
SETTINGS = {
    "clients": """
        accuracy_threshold adaptive attack_type attacker_ids avg_training_time
        clients_requesting_deletion comm_simulation compute_comm_time
        data_deletion_round deleted_data_ratio delta1 delta2 delta3 do_test
        enable_reconnect encrypt_ratio exact_retrain inbound_processors
        iteration lambada_value max_sleep_time outbound_processors per_round
        proximal_term_penalty_constant pruning_amount pruning_target
        quantization_level random_mask random_seed shutdown_delay
        simulation_distribution sleep_simulation speed_simulation test_interval
        total_clients type update_threshold
    """.split(),
    "server": """
        access_key adaptive_mixing address asynchronous augmented_factor
        blacklist_num checkpoint_path clusters cut_off defence_type
        desired_duration detector_type device_wait_timeout diloco
        disable_clients do_clustered_test do_optimized_clustering do_test
        downlink_bandwidth edge_do_test edge_downlink_bandwidth
        edge_uplink_bandwidth exploration_decaying_factor exploration_factor
        fedbuff history_window inbound_processors max_buffered_bytes
        max_chunk_bytes max_payload_bytes max_payload_chunks max_payload_parts
        max_report_bytes mia_eval mia_eval_round min_explore_factor
        minimum_clients_aggregated minimum_edges_aggregated
        mixing_hyperparameter model_path network_to_sync outbound_processors
        payload_timeout penalty periodic_interval ping_interval ping_timeout
        polaris_alpha polaris_beta polaris_staleness_weight port
        quantization_level random_seed reliability_credit_initial request_update
        robustness s3_bucket s3_endpoint_url secret_key secure_aggregation_type
        similarity_weight simulate_wall_time speed_penalty_factor
        staleness_bound staleness_factor
        staleness_weight staleness_weighting_function step_window synchronous
        threshold_factor type uplink_bandwidth use_https window_size
    """.split(),
    "data": """
        anchor_classes block_size celeba_img_size celeba_targets
        client_quantity_concentration concentration consistent_clients
        consistent_clients_size data_files data_path dataset_args dataset_config
        dataset_kwargs dataset_name dataset_revision datasource download
        download_url institution_class_ids keep_anchor_classes_size
        label_concentration label_distribution label_strategy load_test
        load_train max_length max_seq_length messages_field min_partition_size
        modalities_per_client non_iid_clients num_classes pack_sequences
        partition_distribution
        partition_size per_client_classes_size preprocessing_mode
        preprocessing_num_proc random_seed reload_data sampler shuffle_seed
        split_parameter test_args test_kwargs test_split test_subset
        testset_sampler testset_size text_field train_args train_kwargs
        train_split train_subset unlabeled_args unlabeled_kwargs unlabeled_split
        unlabeled_subset validation_share validation_split
    """.split(),
    "trainer": """
        amp batch_size clip_grad_norm create_graph differential_privacy dp_delta
        dp_epsilon dp_max_grad_norm encoder_name epochs global_lr_scheduler
        gradient_accumulation_steps gradient_checkpointing gradient_clip
        gradient_clip_val gradient_clipping input_dim local_steps_per_round
        loss_criterion lr_scheduler lr_sequential_milestones max_concurrency
        max_grad_norm max_physical_batch_size mixed_precision model_dtype
        model_framework model_name model_revision model_seed model_type
        num_classes optimizer prediction_hidden_dim prediction_out_dim
        preserve_optimizer_state projection_hidden_dim projection_out_dim
        random_seed retain_graph rounds target_accuracy target_accuracy_std
        target_perplexity target_perplexity_std tokenizer_name
        tokenizer_revision training_seed type use_amp
    """.split(),
    "algorithm": """
        a adaptive_alpha adaptive_divergence_scale ala_batch_size alpha alpha1
        alpha2 alpha3 alpha_coef attack_method auxiliary_loss_criterions
        auxiliary_loss_criterions_param beta bias_multiplier blend_clients
        blend_modalities boxed class_multiplier clip cost_fn cost_weights cross_silo
        data_transforms default_divergence_scale defense distillation_batch_size
        distillation_epochs distillation_optimizer_name ditto_lambda
        divergence_scale_tau dummy_eval encoder_layer_names epsilon eta
        feat_multiplier feat_threshold feddyn_sample_counts feddyn_weighting
        fishing framework global_layer_names grad_idx history_size
        inflation_level init_data init_params layer_idx learning_rate
        local_epochs local_layer_names local_rounds log_interval losses_weight
        low_momentum lr_decay magnitude map_path match_weights max_ala_epochs
        max_local_epochs measured_share mu noise_base noise_random_seed num_iters
        num_pre_loss
        pattern personalization personalization_epochs perturb_slices_num
        pfedgraph_alpha pfedgraph_lambda pfedgraph_similarity_layers
        pfedgraph_similarity_metric phi proxy_batch_size proxy_seed
        proxy_set_size prune_base prune_pct Q rand_percent random_seed rec_lr
        rec_optim reset_param_weights scale share_gradients shrink_level
        shuffle_batches signed slices_num sparsity target_cls target_cls_idx
        target_eval teacher_weighting temperature threshold total_silos
        total_variation train_local_first trials type use_cosine_annealing
        use_updates victim_client
    """.split(),
    "results": """
        cols record_clients_accuracy result_path rows types
    """.split(),
    "general": """
        base_path debug
    """.split(),
    "parameters": """
        client_model distillation encoder huggingface_token learning_rate limitation
        lora loss_criterion model optimizer personalization supernet
    """.split(),
    "evaluation": """
        backend batch_size device dtype fail_on_error max_length max_samples
        model_parallel preset primary_metric show_progress type
    """.split(),
}


def warn_about_misspelled_settings(config) -> None:
    """Warn about each unknown name that looks like a known one.

    Other unknown names stay silent: examples and users have their own settings.
    """
    checks = [
        ("", config, list(SETTINGS)),
        *(
            (f"{section}.", config[section], names)
            for section, names in SETTINGS.items()
            if isinstance(config.get(section), dict)
        ),
    ]
    for prefix, used, known in checks:
        for name in used:
            if prefix == "trainer." and name.startswith("target_"):
                # Testing strategies can name their own metric.
                continue
            # A lower cutoff than 0.8 would report more names that are no mistake.
            if name not in known and (match := get_close_matches(name, known, 1, 0.8)):
                logging.getLogger(__name__).warning(
                    'Unknown setting "%s%s". Did you mean "%s%s"?',
                    prefix,
                    name,
                    prefix,
                    match[0],
                )


def _seconds(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


# Check only values that would otherwise be ignored, misread or fail mid-run.
_VALUE_CHECKS = (
    (
        "true or false",
        lambda value: isinstance(value, bool),
        """
        clients.do_test clients.speed_simulation clients.sleep_simulation
        clients.comm_simulation clients.compute_comm_time clients.enable_reconnect
        clients.random_mask clients.exact_retrain clients.adaptive
        server.do_test server.edge_do_test server.synchronous server.use_https
        server.disable_clients server.simulate_wall_time server.request_update
        server.adaptive_mixing server.mia_eval server.do_clustered_test
        server.do_optimized_clustering server.robustness
        data.download data.reload_data data.load_train data.load_test
        data.pack_sequences data.celeba_targets.attr data.celeba_targets.identity
        trainer.preserve_optimizer_state trainer.gradient_checkpointing
        trainer.global_lr_scheduler trainer.create_graph trainer.retain_graph
        algorithm.cross_silo algorithm.adaptive_alpha algorithm.blend_clients
        algorithm.blend_modalities algorithm.adaptive_divergence_scale
        algorithm.use_cosine_annealing algorithm.shuffle_batches
        algorithm.train_local_first algorithm.boxed algorithm.clip
        algorithm.dummy_eval algorithm.fishing algorithm.init_params
        algorithm.lr_decay algorithm.match_weights algorithm.reset_param_weights
        algorithm.share_gradients algorithm.target_eval algorithm.use_updates
        results.record_clients_accuracy general.debug evaluation.fail_on_error
        evaluation.show_progress evaluation.model_parallel
        """,
    ),
    (
        "a positive integer",
        lambda value: type(value) is int and value > 0,
        "clients.test_interval algorithm.log_interval",
    ),
    (
        "a finite, positive number of seconds",
        lambda value: _seconds(value) and value > 0,
        """server.periodic_interval server.ping_interval server.ping_timeout
        server.payload_timeout server.device_wait_timeout""",
    ),
    (
        "a finite, nonnegative number of seconds",
        _seconds,
        """clients.avg_training_time clients.max_sleep_time clients.shutdown_delay
        clients.simulation_distribution.mean clients.simulation_distribution.sd
        clients.simulation_distribution.low clients.simulation_distribution.high
        server.desired_duration""",
    ),
    (
        "a table",
        lambda value: isinstance(value, dict),
        "clients.simulation_distribution data.partition_distribution",
    ),
    (
        "pareto, normal, zipf or uniform",
        lambda value: str(value).lower() in ("pareto", "normal", "zipf", "uniform"),
        "clients.simulation_distribution.distribution",
    ),
    (
        "uniform or normal",
        lambda value: str(value).lower() in ("uniform", "normal"),
        "data.partition_distribution.distribution",
    ),
    (
        "iid or noniid",
        lambda value: value in ("iid", "noniid"),
        "data.label_distribution",
    ),
)


def validate_settings(config: dict) -> None:
    """Check effective values after includes and command-line overrides."""
    if "lr" in config.get("trainer", {}):
        raise ValueError("Move trainer.lr to [parameters.optimizer] as lr.")
    for expected, valid, names in _VALUE_CHECKS:
        for name in names.split():
            value = config
            for key in name.split("."):
                if not isinstance(value, dict) or key not in value:
                    break
                value = value[key]
            else:
                if not valid(value):
                    raise ValueError(
                        f"Invalid {name} value {value!r}, expected {expected}."
                    )

    clients = config.get("clients", {})
    if clients.get("sleep_simulation") and "avg_training_time" not in clients:
        raise ValueError("clients.sleep_simulation requires clients.avg_training_time.")
    if config.get("data", {}).get("datasource") == "FEMNIST" and clients.get("do_test"):
        raise ValueError(
            "FEMNIST clients have no test set. Set clients.do_test = false "
            "and server.do_test = true."
        )
