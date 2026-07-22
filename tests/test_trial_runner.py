import random

from src.trial_runner import run_trial, summarize


def test_single_trial_produces_a_complete_log():
    rng = random.Random(7)
    artifacts = run_trial(trial_id=0, rng=rng, gui=False, save_frame=False)
    log = artifacts.log

    assert isinstance(log.nav_success, bool)
    assert isinstance(log.detect_success, bool)
    assert isinstance(log.pick_success, bool)
    assert log.total_time_s > 0
    assert log.start_cell != log.target_cell
    # a pick can only be attempted after the robot reaches the shelf
    if not log.nav_success:
        assert not log.pick_success


def test_summarize_computes_real_rates_from_logs():
    rng = random.Random(11)
    artifacts = [run_trial(trial_id=i, rng=rng, gui=False, save_frame=False) for i in range(3)]
    summary = summarize(artifacts)

    assert summary["n_trials"] == 3
    expected_nav_rate = sum(1 for a in artifacts if a.log.nav_success) / 3
    assert abs(summary["nav_success_rate"] - expected_nav_rate) < 1e-3
    assert 0.0 <= summary["pick_success_rate"] <= 1.0
    assert 0.0 <= summary["detect_success_rate"] <= 1.0
