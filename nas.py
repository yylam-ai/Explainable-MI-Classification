"""Fold-local Q-learning searches for NAS-GNN architectures."""
from types import SimpleNamespace
from common import save_weights, seed_all, write_json
from classifiers import adapter, fit_candidate, checkpoint
from progress import capture_rng, restore_rng, save_progress, load_progress, complete
from feature_geometry import feature_definition
from devices import device_metadata


def search(kind, frames, features, scaler, manifest, config, output, device):
    if kind != "gnn":
        raise ValueError(f"Unknown NAS search kind: {kind}")
    from dpnas.lib.MetaQNN.q_learner_gnn_temporal import QLearnerGNNTemporal
    from dpnas.lib.Models.initialization_gnn_temporal import WeightInitGNNTemporal
    output.mkdir(parents=True, exist_ok=True)
    settings = config["nas"]
    seed = config["seed"] + manifest["fold"] - 1
    seed_all(seed)
    metric = settings.get("metric", "accuracy")
    args = SimpleNamespace(task=1, metric=metric, continue_search=False,
                           q_learning_rate=.01, q_discount_factor=.99,
                           save_epoch_metrics=True, checkpoint_interval=1)
    learner = QLearnerGNNTemporal(args, 2, 27, str(output))
    schedule = learner.state_space_params_temporal["epsilon_schedule"]
    initializer = WeightInitGNNTemporal("kaiming-normal")
    write_json(output / "fold_manifest.json", manifest)
    write_json(output / "run_config.json", dict(settings, kind=kind, seed=seed,
                                                metric=metric, epsilon_schedule=schedule,
                                                **device_metadata(config, "nas", kind),
                                                feature_definition=feature_definition(),
                                                score_units="replay_percentage_checkpoint_fraction"))
    params = {key: settings[key] for key in ("learning_rate", "batch_size", "weight_decay")}
    progress_path = output / "search_state.pt"
    progress_identity = dict(kind=kind, manifest=manifest, settings=settings, seed=seed,
                             training_device=str(device))
    saved = load_progress(progress_path, progress_identity)
    count, winner, winner_checkpoint = 0, None, None
    if saved is not None:
        count, winner, winner_checkpoint = saved["count"], saved["winner"], saved["winner_checkpoint"]
        learner.replay_buffer = saved["replay_buffer"]
        learner.q_values_obj.q_values = saved["q_values"]
        learner.arc_count = count
        restore_rng(saved["rng"])
        print(f"Resuming NAS fold {manifest['fold']} {kind} at trial {count + 1}", flush=True)

    def commit():
        save_progress(progress_path, progress_identity, count=count, winner=winner,
                      winner_checkpoint=winner_checkpoint, replay_buffer=learner.replay_buffer,
                      q_values=learner.q_values_obj.q_values, rng=capture_rng())

    def export_tables():
        replay = output / "replay_buffer.tmp.csv.gz"
        q_values = output / "q_values.tmp.csv.gz"
        learner.replay_buffer.to_csv(replay, index=False)
        learner.q_values_obj.save_to_csv(str(q_values))
        replay.replace(output / "replay_buffer.csv.gz")
        q_values.replace(output / "q_values.csv.gz")

    if saved is None:
        commit()  # Preserve the initial search random stream before the first walk.
    trials = [epsilon for epsilon, repetitions in schedule for _ in range(repetitions)]
    if settings["max_trials"] is not None:
        trials = trials[:settings["max_trials"]]
    for epsilon in trials[count:]:
        candidate_path = output / f"candidate_{count + 1:04d}_state.pt"
        learner.generate_search_net_states(epsilon)
        architecture = learner.current_state_string
        if learner.check_search_net_in_replay_buffer():
            learner.add_search_net_to_replay_buffer(True, verbose=False)
        else:
            # Candidate fitting has its own fixed seed; preserve the independent
            # Q-learning random stream so training randomness cannot reset walks.
            search_rng = capture_rng()
            try:
                adapt = adapter("nasgnn", device, architecture)
                candidate = fit_candidate(adapt, frames, features, params,
                                          settings["epochs"], settings["patience"],
                                          metric, seed, config["workers"], initializer,
                                          progress_path=candidate_path)
            finally:
                restore_rng(search_rng)
            score = candidate["val_score"]
            learner.add_search_net_to_replay_buffer(
                False, reward=score, best_val_metric=score * 100,
                val_metric_all_epochs=[h["val_score"] * 100 for h in candidate["history"]],
                train_metric_all_epochs=[h["train_score"] * 100 for h in candidate["history"]],
                test_metric=None, train_flag=True, verbose=False)
            if winner is None or score > winner["val_score"]:
                winner = dict(net=architecture, val_score=score, best_epoch=candidate["best_epoch"],
                              trial=count + 1, fold=manifest["fold"], metric=metric)
                payload = checkpoint(candidate, adapt, f"nas_{kind}_search", manifest, scaler, config)
                payload["selection_metric"] = metric
                payload["seed"] = seed
                payload.update(device_metadata(config, "nas", kind))
                winner_checkpoint = payload
                save_weights(output / "best_model.pt", payload)
                write_json(output / "best_architecture.json", winner)
        learner.arc_count += 1
        learner._sample_replay_for_update_temporal()
        count += 1
        commit()
        export_tables()
        candidate_path.unlink(missing_ok=True)
        print(f"NAS fold {manifest['fold']} {kind} trial {count}: {architecture}", flush=True)
    if winner is None:
        raise ValueError("NAS search produced no successfully trained architectures")
    save_weights(output / "best_model.pt", winner_checkpoint)
    write_json(output / "best_architecture.json", winner)
    export_tables()
    complete(output, dict(fold=manifest["fold"], kind=kind, trials=count, best=winner, test_evaluations=0), ["best_model.pt",
             "best_architecture.json", "replay_buffer.csv.gz", "q_values.csv.gz",
             "run_config.json", "fold_manifest.json"])
    progress_path.unlink(missing_ok=True)
    for path in output.glob("candidate_*_state.pt"):
        path.unlink()
    return winner
