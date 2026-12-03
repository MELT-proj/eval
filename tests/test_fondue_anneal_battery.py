"""The fondue_anneal_battery.sh driver: argument forwarding, gates, lanes.

The script schedules real GPU work through scripts/fondue_checkpoint.sh and
ssh, so these tests stub both: ``MELT_ANNEAL_SCHEDULER`` points at a script
that records its arguments, and PATH carries an ssh stub that answers (or
refuses) every check. What is tested is the driver's own behaviour: which
arguments it forwards to the scheduler, when a lane stops, and what it
reports.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "fondue_anneal_battery.sh"

#: Records "<args> <config basename>" per call; the driver's own env carries
#: MELT_FONDUE_CONFIG, so the stub can log which config file it was told to edit.
STUB_SCHEDULER = """\
#!/usr/bin/env bash
echo "$* ${MELT_FONDUE_CONFIG##*/}" >> "$SCHED_LOG"
exit 0
"""

STUB_SSH_UP = """\
#!/usr/bin/env bash
exit 0
"""

STUB_SSH_DOWN = """\
#!/usr/bin/env bash
exit 1
"""


def make_tree(tmp_path, ssh_stub=STUB_SSH_UP):
    """Two family roots; only step 56000 is verified, 57000/58000 are not.

    Returns (env, sched_log, lanes_log_dir).
    """
    synth = tmp_path / "fondue-anneal-keep"
    nosynth = tmp_path / "anneal-nosynth-keep"
    for root, steps in ((synth, ("56000", "57000")), (nosynth, ("56000", "58000"))):
        for step in steps:
            (root / f"checkpoint-{step}").mkdir(parents=True)
    (synth / "checkpoint-56000" / ".verified").touch()
    (nosynth / "checkpoint-56000" / ".verified").touch()

    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "ssh").write_text(ssh_stub)
    (stub / "ssh").chmod(0o755)
    scheduler = tmp_path / "stub-scheduler"
    scheduler.write_text(STUB_SCHEDULER)
    scheduler.chmod(0o755)

    sched_log = tmp_path / "sched.log"
    logs = tmp_path / "lane-logs"
    env = {
        "PATH": f"{stub}:/usr/bin:/bin",
        "MELT_ANNEAL_SYNTH_ROOT": str(synth),
        "MELT_ANNEAL_NOSYNTH_ROOT": str(nosynth),
        "MELT_ANNEAL_SCHEDULER": str(scheduler),
        "MELT_ANNEAL_LOGS": str(logs),
        "EVAL_ROOT": str(tmp_path / "eval-runs"),
        "MELT_SSH_SOCKET": "/tmp/none.sock",
        "SCHED_LOG": str(sched_log),
        "HOME": str(tmp_path),
    }
    return env, sched_log, logs


def run_driver(env, *args):
    return subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, check=False
    )


def calls(sched_log):
    return sched_log.read_text().splitlines() if sched_log.exists() else []


def test_preadd_forwards_config_only(tmp_path):
    """The pre-add pass must ask the scheduler for an entry, not a battery.

    Without the forwarding, `--config-only` is dropped and the pre-add loop
    runs a full multi-hour evaluation per checkpoint with no gates and its
    output discarded.
    """
    env, sched_log, _ = make_tree(tmp_path)
    result = run_driver(env)
    preadd = [c for c in calls(sched_log) if "--config-only" in c]
    # every checkpoint folder that exists, both families, as a config edit
    assert len(preadd) == 4, calls(sched_log)
    assert all(c.endswith("--config-only campaign.yaml") for c in preadd), calls(sched_log)
    assert result.returncode != 0  # the unverified steps still stop their lanes


def test_only_verified_steps_get_a_full_battery(tmp_path):
    """One full scheduler call per family (step 56000); nothing else runs."""
    env, sched_log, _ = make_tree(tmp_path)
    result = run_driver(env)
    assert result.returncode != 0, result.stdout
    full = [c for c in calls(sched_log) if "--config-only" not in c]
    assert sorted(c.split()[0] for c in full) == ["56000", "56000"], calls(sched_log)
    assert all(c.endswith("campaign.yaml") for c in full), calls(sched_log)
    # the unverified checkpoints are never scheduled, only pre-added
    assert not any(c.startswith(("57000", "58000")) and "--config-only" not in c for c in calls(sched_log))


def test_unverified_checkpoint_stops_the_lane_loudly(tmp_path):
    env, sched_log, logs = make_tree(tmp_path)
    result = run_driver(env)
    assert result.returncode != 0
    assert "STOPPED ON A GATE" in result.stdout
    for lane in ("synth-pairs", "synth-tails", "nosynth-pairs", "nosynth-tails"):
        assert (logs / f"lane-{lane}.log").exists()


def test_dead_socket_stops_lanes_before_any_full_run(tmp_path):
    env, sched_log, _ = make_tree(tmp_path, ssh_stub=STUB_SSH_DOWN)
    result = run_driver(env)
    assert result.returncode != 0
    # pre-add needs no ssh, so entries exist; no full battery was started
    assert all("--config-only" in c for c in calls(sched_log)), calls(sched_log)
    assert "STOPPED ON A GATE" in result.stdout


def test_dry_run_invokes_nothing(tmp_path):
    env, sched_log, _ = make_tree(tmp_path)
    result = run_driver(env, "--dry-run")
    assert result.returncode == 0, result.stdout
    assert calls(sched_log) == []
    assert ".verified present" in result.stdout
    assert ".verified MISSING — the lane will stop here" in result.stdout
    assert "lane synth/pairs" in result.stdout and "lane nosynth/tails" in result.stdout
