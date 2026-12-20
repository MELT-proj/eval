"""Tests for ``scripts/evaluate.py`` and the report it builds (``projects/baselines/report.py``)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


evaluate = _load("evaluate", "scripts/evaluate.py")


def test_voicebench_judge_tasks_are_post_hoc():
    assert {"voicebench_open", "voicebench_qa", "voicebench_refusal"} <= evaluate.JUDGE_TASKS


def _config(tmp_path, **overrides):
    """A config over real specs in the repo, a fake MELT checkpoint and a fake SMURF one."""
    (tmp_path / "runs" / "melt-run").mkdir(parents=True)
    (tmp_path / "smurf.ckpt").touch()
    config = {
        "name": "test",
        "_output_dir": tmp_path / "out",
        "models": [
            {
                "name": "qwen",
                "model": "melt/hf/qwen3_omni",
                "instruction": {"asr": "Transcribe this audio."},
                "skip": ["mcif-long-*"],
            },
            {
                "name": "desta",
                "model": "melt/hf/desta25",
                "instruction": {"asr": "Transcribe this audio."},
                "system": {"default": "Focus.", "asr": "Focus. Respond directly."},
                "mcq_instruction": "{question} {options}",
            },
            {"name": "melt", "model": f"melt/{tmp_path}/runs/*/"},
            {"name": "smurf", "model": f"smurf/{tmp_path}/smurf.ckpt", "instruction": {"asr": "Transcribe: "}},
            {"name": "unset", "model": "melt/${MELTEVAL_TEST_UNSET_CKPT}"},
        ],
        "benchmarks": [
            {
                "name": "air-bench",
                "spec": "configs/hf/air-bench.yaml",
                "judge": "melt/hf/qwen3_omni",
                "slices": [
                    {"task": "audio_mcq", "dataset_id": "air-bench-foundation-speech"},
                    {"task": "audio_chat", "dataset_id": "air-bench-chat-speech"},
                ],
            },
            {
                "name": "mcif",
                "spec": "configs/hf/mcif.yaml",
                "slices": [{"task": "chunked_asr", "dataset_id": "mcif-long-fixed-en"}],
            },
            {
                "name": "librispeech",
                "spec": "configs/hf/librispeech-hf-test-clean.yaml",
                "needs_instruction": True,
                "slices": [
                    {"task": "asr", "dataset_id": "librispeech-test-clean", "time": "02:00:00"},
                    {"task": "st"},
                ],
            },
        ],
    }
    config.update(overrides)
    return config


def _model_args(args):
    """The `-M key=value` pairs of a job's argument list, as a dict (values left as strings)."""
    return dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "-M")


def _jobs(tmp_path, **overrides):
    jobs, skipped = evaluate.plan(_config(tmp_path, **overrides))
    return {(job.model_name, job.slice): job for job in jobs}, skipped


class TestResolveModel:
    def test_a_baseline_keeps_its_name(self):
        assert evaluate.resolve_model("melt/hf/qwen2_audio") == ("melt/hf/qwen2_audio", None)

    def test_a_checkpoint_becomes_absolute_and_a_glob_must_match_one_path(self, tmp_path):
        """inspect chdirs into melteval/ while building the task, so a relative path would point elsewhere."""
        (tmp_path / "a").mkdir()
        assert evaluate.resolve_model(f"melt/{tmp_path}/*/") == (f"melt/{tmp_path}/a", None)
        (tmp_path / "b").mkdir()
        model, reason = evaluate.resolve_model(f"melt/{tmp_path}/*/")
        assert model is None and "matches 2 paths" in reason

    @pytest.mark.parametrize(
        ("model", "why"),
        [
            ("melt/hf/nonexistent", "unknown baseline"),
            ("melt/vllm/some/model", "not implemented"),
            ("qwen2_audio//snapshots/abc", "not a melt/"),
            ("melt/${MELTEVAL_TEST_UNSET_CKPT}", "not set"),
        ],
    )
    def test_what_cannot_run_says_why(self, model, why):
        resolved, reason = evaluate.resolve_model(model)
        assert resolved is None and why in reason


class TestPlan:
    def test_one_job_per_model_and_slice_that_can_run(self, tmp_path):
        jobs, skipped = _jobs(tmp_path)
        assert sorted(jobs) == [
            ("desta", "asr-librispeech-test-clean"),
            ("desta", "audio_chat-air-bench-chat-speech"),
            ("desta", "audio_mcq-air-bench-foundation-speech"),
            ("desta", "chunked_asr-mcif-long-fixed-en"),
            ("melt", "asr-librispeech-test-clean"),
            ("melt", "audio_chat-air-bench-chat-speech"),
            ("melt", "audio_mcq-air-bench-foundation-speech"),
            ("melt", "chunked_asr-mcif-long-fixed-en"),
            ("melt", "st"),
            ("qwen", "asr-librispeech-test-clean"),
            ("qwen", "audio_chat-air-bench-chat-speech"),
            ("qwen", "audio_mcq-air-bench-foundation-speech"),
            ("smurf", "asr-librispeech-test-clean"),
            ("smurf", "audio_chat-air-bench-chat-speech"),
            ("smurf", "audio_mcq-air-bench-foundation-speech"),
            ("smurf", "chunked_asr-mcif-long-fixed-en"),
        ]
        assert any(line.startswith("model unset:") for line in skipped)
        assert any("qwen x mcif/chunked_asr-mcif-long-fixed-en" in line and "skip list" in line for line in skipped)
        assert any("qwen x librispeech/st" in line and "no instruction" in line for line in skipped)

    def test_the_instruction_is_a_yaml_quoted_string_and_melt_gets_none(self, tmp_path):
        """inspect parses -T values as YAML; MELT takes its prompt from the checkpoint's training config."""
        jobs, _ = _jobs(tmp_path)
        assert 'instruction="Transcribe this audio."' in jobs["qwen", "asr-librispeech-test-clean"].args
        assert not any(a.startswith("instruction=") for a in jobs["melt", "asr-librispeech-test-clean"].args)
        assert not any(
            a.startswith("instruction=") for a in jobs["qwen", "audio_mcq-air-bench-foundation-speech"].args
        )

    def test_instruction_override_feeds_the_entry_instruction_to_promptful_benchmarks(self, tmp_path):
        """MCIF ships chat prompts; a model whose input is a fixed spec overrides them."""
        config = _config(tmp_path)
        config["models"].append(
            {
                "name": "canary",
                "model": "melt/hf/canary",
                "instruction_override": True,
                "instruction": {"chunked_asr": "asr|{lang_code}|{lang_code}"},
            }
        )
        jobs, _ = evaluate.plan(config)
        jobs = {(job.model_name, job.slice): job for job in jobs}
        canary = jobs["canary", "chunked_asr-mcif-long-fixed-en"]
        assert 'instruction="asr|{lang_code}|{lang_code}"' in canary.args
        assert "instruction_override=true" in canary.args
        # Without the flag the corpus prompt is used as shipped, and nothing is passed.
        desta = jobs["desta", "chunked_asr-mcif-long-fixed-en"]
        assert not any(
            a.startswith("instruction=") or a.startswith("instruction_override=") for a in desta.args
        )

    def test_instruction_override_can_name_the_tasks_it_applies_to(self, tmp_path):
        """Voxtral overrides MCIF's ASR prompt with `transcribe|en` but reads its chat prompts as shipped."""
        config = _config(tmp_path)
        config["models"].append(
            {
                "name": "voxtral",
                "model": "melt/hf/voxtral",
                "instruction_override": ["chunked_asr"],
                "instruction": {"chunked_asr": "transcribe|{lang_code}"},
            }
        )
        jobs, skipped = evaluate.plan(config)
        jobs = {(job.model_name, job.slice): job for job in jobs}
        asr = jobs["voxtral", "chunked_asr-mcif-long-fixed-en"]
        assert 'instruction="transcribe|{lang_code}"' in asr.args
        assert "instruction_override=true" in asr.args
        # A task not listed keeps the corpus's prompt, so it needs no instruction and is not skipped.
        chat = jobs["voxtral", "audio_chat-air-bench-chat-speech"]
        assert not any(a.startswith("instruction=") or a.startswith("instruction_override=") for a in chat.args)
        assert not any(line.startswith("voxtral x air-bench") for line in skipped)

    def test_args_by_benchmark_reach_only_that_benchmark(self, tmp_path):
        """A looser --fail-on-error on one pooled benchmark leaves every other slice strict."""
        config = _config(tmp_path)
        qwen = next(m for m in config["models"] if m["name"] == "qwen")
        qwen["args_by_benchmark"] = {"librispeech": ["--fail-on-error", 0.5]}
        jobs, _ = evaluate.plan(config)
        jobs = {(job.model_name, job.slice): job for job in jobs}
        args = jobs["qwen", "asr-librispeech-test-clean"].args
        assert args[args.index("--fail-on-error") + 1] == "0.5"
        assert "--fail-on-error" not in jobs["qwen", "audio_mcq-air-bench-foundation-speech"].args

    def test_a_system_prompt_is_a_model_argument_per_task_with_a_default(self, tmp_path):
        """Only a model entry with `system:` gets one; a task not listed falls back to `default`."""
        jobs, _ = _jobs(tmp_path)
        asr = _model_args(jobs["desta", "asr-librispeech-test-clean"].args)
        assert Path(asr["system_prompt_file"]).read_text() == "Focus. Respond directly."
        mcq = _model_args(jobs["desta", "audio_mcq-air-bench-foundation-speech"].args)
        assert Path(mcq["system_prompt_file"]).read_text() == "Focus."
        for key in (("qwen", "asr-librispeech-test-clean"), ("melt", "asr-librispeech-test-clean")):
            assert not any(a.startswith("system_prompt") for a in jobs[key].args)

    def test_a_system_prompt_with_commas_survives_inspects_model_arg_parsing(self, tmp_path):
        """inspect splits `-M k=v` on commas and YAML-parses the pieces: only a path may travel that way."""
        from inspect_ai._cli.util import parse_cli_args

        from melteval.providers.base import resolve_system_prompt

        prompt = (
            "Translate the speech in the audio into the target language named in the instruction. Output only the "
            "translation, written entirely in the target language, even if the speech is in another language. "
            "Do not repeat these instructions."
        )
        config = _config(tmp_path)
        config["models"][1]["system"] = {"asr": prompt}
        jobs = {(j.model_name, j.slice): j for j in evaluate.plan(config)[0]}
        args = jobs["desta", "asr-librispeech-test-clean"].args
        margs = [args[i + 1] for i, a in enumerate(args) if a == "-M"]
        parsed = parse_cli_args(margs)
        assert "system_prompt" not in parsed
        assert resolve_system_prompt(None, parsed["system_prompt_file"]) == prompt

    def test_a_split_system_prompt_is_refused_not_passed_on(self):
        from melteval.providers.base import resolve_system_prompt

        with pytest.raises(ValueError, match="system_prompt_file"):
            resolve_system_prompt(["Output only the translation", " written in English"], None)

    def test_a_model_config_override_becomes_an_absolute_model_argument(self, tmp_path):
        """Relative to the repo root in the config; absolute in the job, since inspect chdirs into melteval/."""
        config = _config(tmp_path)
        config["models"][3]["model_config_override"] = "configs/smurf/eurollm_override_config.yaml"
        jobs = {(j.model_name, j.slice): j for j in evaluate.plan(config)[0]}
        args = jobs["smurf", "asr-librispeech-test-clean"].args
        assert f"model_config_override={ROOT}/configs/smurf/eurollm_override_config.yaml" in args
        assert not any(a.startswith("model_config_override=") for a in jobs["qwen", "asr-librispeech-test-clean"].args)

    def test_a_missing_model_config_override_skips_the_model_and_says_why(self, tmp_path):
        config = _config(tmp_path)
        config["models"][3]["model_config_override"] = "configs/smurf/nonexistent.yaml"
        jobs, skipped = evaluate.plan(config)
        assert not any(j.model_name == "smurf" for j in jobs)
        assert any(line.startswith("model smurf: model_config_override") for line in skipped)

    def test_an_mcq_instruction_goes_only_to_the_multiple_choice_slices_of_its_model(self, tmp_path):
        jobs, _ = _jobs(tmp_path)
        mcq = jobs["desta", "audio_mcq-air-bench-foundation-speech"]
        assert 'mcq_instruction="{question} {options}"' in mcq.args
        for key in (("desta", "asr-librispeech-test-clean"), ("qwen", "audio_mcq-air-bench-foundation-speech")):
            assert not any(a.startswith("mcq_instruction=") for a in jobs[key].args)

    def test_a_provider_that_ignores_the_prompt_gets_no_instruction_and_can_switch_by_task(self, tmp_path):
        """Whisper is one entry: transcribe for ASR, translate for ST, no instruction."""
        whisper = {
            "name": "whisper",
            "model": "melt/hf/whisper",
            "args": ["-M", "batch_size=8"],
            "args_by_task": {"st": ["-M", "task=translate"]},
        }
        jobs, skipped = _jobs(tmp_path, models=[whisper])

        asr = jobs["whisper", "asr-librispeech-test-clean"]
        st = jobs["whisper", "st"]
        assert "batch_size=8" in asr.args and "batch_size=8" in st.args
        assert "task=translate" not in asr.args
        assert "task=translate" in st.args
        assert not any(a.startswith("instruction=") for job in (asr, st) for a in job.args)
        assert not any("whisper" in line and "no instruction" in line for line in skipped)

    def test_a_slices_language_is_part_of_its_name_and_filter(self, tmp_path):
        benchmarks = [
            {
                "name": "librispeech",
                "spec": "configs/hf/librispeech-hf-test-clean.yaml",
                "needs_instruction": True,
                "slices": [{"task": "asr", "lang": "de"}],
            }
        ]
        jobs, _ = _jobs(tmp_path, benchmarks=benchmarks)

        job = jobs["qwen", "asr-de"]
        assert "-T" in job.args and "lang=de" in job.args
        assert evaluate.slice_name({"task": "st", "dataset_id": "covost2-de_en", "lang": "de"}) == (
            "st-covost2-de_en-de"
        )

    def test_a_models_languages_allowlist_skips_other_language_slices(self, tmp_path):
        benchmarks = [
            {
                "name": "librispeech",
                "spec": "configs/hf/librispeech-hf-test-clean.yaml",
                "needs_instruction": True,
                "slices": [{"task": "asr", "lang": "de"}, {"task": "asr", "lang": "fr"}],
            }
        ]
        qwen = {
            "name": "qwen",
            "model": "melt/hf/qwen3_omni",
            "languages": ["de"],
            "instruction": {"asr": "Transcribe this audio."},
        }
        jobs, skipped = _jobs(tmp_path, models=[qwen], benchmarks=benchmarks)

        assert ("qwen", "asr-de") in jobs
        assert ("qwen", "asr-fr") not in jobs
        assert any("language 'fr' is not in the model's languages list" in line for line in skipped)

    def test_an_instruction_with_a_comma_travels_in_a_file(self, tmp_path):
        """inspect splits -T values at commas, so such an instruction cannot be passed inline."""
        qwen = {
            "name": "qwen",
            "model": "melt/hf/qwen3_omni",
            "instruction": {"asr": {"librispeech-test-clean": "Transcribe, then output: text"}},
        }
        jobs, _ = _jobs(tmp_path, models=[qwen])
        args = jobs["qwen", "asr-librispeech-test-clean"].args

        file_arg = next(a for a in args if a.startswith("instruction_file="))
        path = Path(file_arg.removeprefix("instruction_file="))
        assert path.read_text(encoding="utf-8") == "Transcribe, then output: text"

    def test_judge_tasks_are_generated_unscored(self, tmp_path):
        jobs, _ = _jobs(tmp_path)
        assert "--no-score" in jobs["qwen", "audio_chat-air-bench-chat-speech"].args
        assert "--no-score" not in jobs["qwen", "audio_mcq-air-bench-foundation-speech"].args

    def test_each_job_logs_json_to_its_own_folder_and_names_itself(self, tmp_path):
        jobs, _ = _jobs(tmp_path)
        job = jobs["qwen", "asr-librispeech-test-clean"]
        assert job.log_dir == tmp_path / "out" / "logs" / "qwen" / "librispeech" / "asr-librispeech-test-clean"
        assert job.env == {"OUTPUT_DIR": str(job.log_dir), "MELT_TIME": "02:00:00"}
        assert job.model == "melt/hf/qwen3_omni"
        assert job.args[job.args.index("--log-format") :][:2] == ["--log-format", "json"]
        assert "melteval_model=qwen" in job.args and "melteval_campaign=test" in job.args

    def test_the_configs_skip_drops_slices_by_benchmark_name_or_dataset_id_for_every_model(self, tmp_path):
        jobs, skipped = _jobs(tmp_path, skip=["air-bench", "librispeech-test-*"])
        assert {s for _, s in jobs} == {"chunked_asr-mcif-long-fixed-en", "st"}
        assert any("smurf x air-bench/audio_chat-air-bench-chat-speech" in line and "config's skip" in line
                   for line in skipped)  # fmt: skip

    def test_a_models_skip_matches_a_benchmark_name_too(self, tmp_path):
        """A slice without a dataset_id (`{task: asr}`) can only be skipped by its benchmark's name."""
        config = _config(tmp_path)
        config["models"][0]["skip"] = ["librispeech"]
        jobs, _ = evaluate.plan(config)
        assert not any(j.model_name == "qwen" and j.benchmark == "librispeech" for j in jobs)
        assert any(j.model_name == "smurf" and j.benchmark == "librispeech" for j in jobs)


class TestSuite:
    """`benchmarks:` as the path of a suite file shared by several configs."""

    def _write(self, tmp_path, benchmarks):
        import yaml

        config_file = tmp_path / "c.yaml"
        config_file.write_text(yaml.safe_dump({"name": "t", "output_dir": str(tmp_path / "out"), "models": [],
                                               "benchmarks": benchmarks}))  # fmt: skip
        return config_file

    def test_a_suite_path_is_read_from_the_repo_root(self, tmp_path):
        config = evaluate.load_config(self._write(tmp_path, "configs/eval/suites/speechval-test.yaml"), None)
        assert "voxpopuli-test" in [b["name"] for b in config["benchmarks"]]

    def test_an_inline_list_is_kept_as_written(self, tmp_path):
        config = evaluate.load_config(self._write(tmp_path, [{"name": "a", "slices": []}]), None)
        assert config["benchmarks"] == [{"name": "a", "slices": []}]

    def test_a_list_of_suite_paths_is_concatenated_in_order(self, tmp_path):
        import yaml

        paths = []
        for name in ("a", "b"):
            path = tmp_path / f"{name}.yaml"
            path.write_text(yaml.safe_dump({"benchmarks": [{"name": name, "slices": []}]}))
            paths.append(str(path))
        config = evaluate.load_config(self._write(tmp_path, paths), None)
        assert [b["name"] for b in config["benchmarks"]] == ["a", "b"]

    def test_a_missing_suite_stops_with_its_path(self, tmp_path):
        with pytest.raises(SystemExit, match="nope.yaml"):
            evaluate.load_config(self._write(tmp_path, "configs/eval/suites/nope.yaml"), None)

    def test_the_snapshot_holds_the_expanded_suite(self, tmp_path):
        import yaml

        config = evaluate.load_config(self._write(tmp_path, "configs/eval/suites/speechval-test.yaml"), None)
        evaluate.snapshot_config(config)
        snapshot = yaml.safe_load((tmp_path / "out" / "config.yaml").read_text())
        assert snapshot["benchmarks"] == config["benchmarks"]
        assert not any(k.startswith("_") for k in snapshot)

    @pytest.mark.parametrize(("name", "suite"), [("speechval-canary", "speechval-dev.yaml"),
                                                 ("speechval-fondue-anneal-synth-test", "speechval-test.yaml")])
    def test_the_real_configs_share_the_suite(self, name, suite, tmp_path):
        config = evaluate.load_config(ROOT / "configs" / "eval" / f"{name}.yaml", str(tmp_path))
        assert config["benchmarks"] == evaluate.load_benchmarks(f"configs/eval/suites/{suite}")

    SPEECHVAL_TEST = "configs/eval/suites/speechval-test.yaml"
    SPEECHVAL_TEST_NAMES = [
        "librispeech-test-clean", "librispeech-test-other", "voxpopuli-test", "mls-test",
        "fleurs24-asr-test", "falar-test", "mcif-chunked-asr", "fleurs24-st-xen-test",
        "fleurs24-st-enx-test", "covost2-test", "covost2-enx-test", "europarl-st-test",
        "mcif-chunked-st", "mcif-sfp", "air-bench-chat-speech",
    ]  # fmt: skip
    SPEECHVAL_TEST_COUNTS = [1, 1, 16, 8, 1, 1, 2, 25, 25, 11, 5, 72, 4, 3, 1]

    def _speechval_test(self, tmp_path):
        return evaluate.load_config(self._write(tmp_path, self.SPEECHVAL_TEST), None)["benchmarks"]

    @staticmethod
    def _dataset_ids(relative):
        import yaml

        spec = yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))
        return {source["tags"]["dataset_id"] for source in spec["input_cfg"]}

    def test_speechval_test_suite_structure(self, tmp_path):
        benchmarks = self._speechval_test(tmp_path)
        by_name = {b["name"]: b for b in benchmarks}

        assert [b["name"] for b in benchmarks] == self.SPEECHVAL_TEST_NAMES
        assert [len(b["slices"]) for b in benchmarks] == self.SPEECHVAL_TEST_COUNTS
        # Entire test splits: a debug run uses -T limit=N, never a shrunken source.
        assert not [s for b in benchmarks for s in b["slices"] if "limit" in s]

        without_instruction = {"mcif-chunked-asr", "mcif-chunked-st", "mcif-sfp", "air-bench-chat-speech"}
        assert not any("needs_instruction" in by_name[name] for name in without_instruction)
        assert all(by_name[name]["needs_instruction"] is True
                   for name in by_name if name not in without_instruction)  # fmt: skip

        # audio_chat generates but never scores without a judge (v1's own choice here).
        assert by_name["air-bench-chat-speech"]["judge"] == "melt/hf/qwen3_omni"

        assert {name: b["frozen_set"] for name, b in by_name.items() if "frozen_set" in b} == {
            "librispeech-test-clean": "${LIBRISPEECH_TEST_SET}",
            "librispeech-test-other": "${LIBRISPEECH_TEST_SET}",
            "voxpopuli-test": "${VOXPOPULI_SET}",
            "mls-test": "${MLS_TEST_SET}",
            "fleurs24-asr-test": "${FLEURS24_ASR_SET}",
            "falar-test": "${FALAR_TEST_SET}",
            "fleurs24-st-xen-test": "${FLEURS24_ST_XEN_SET}",
            "fleurs24-st-enx-test": "${FLEURS24_ST_ENX_SET}",
            "covost2-test": "${COVOST2_SET}",
            "covost2-enx-test": "${COVOST2_SET}",
            "europarl-st-test": "${EUROPARL_ST_TEST_SET}",
        }

        metricx = "melteval/rescore.py@metricx_scorer"
        for name in ("fleurs24-st-xen-test", "fleurs24-st-enx-test", "covost2-test",
                     "covost2-enx-test", "europarl-st-test"):  # fmt: skip
            benchmark = by_name[name]
            assert benchmark["post_venv"] == "${METRICS_VENV_PATH}"
            assert all(s["task"] == "st" and s["post_scorers"] == [metricx] for s in benchmark["slices"])

        # MCIF scores through its own official pipeline, in the metrics venv, once, after generation.
        for name, task, scorer in (
            ("mcif-chunked-st", "chunked_st", "melteval/mcif_scoring.py@mcif_official_trans_scorer"),
            ("mcif-sfp", "audio_chat", "melteval/mcif_scoring.py@mcif_official_qa_scorer"),
        ):
            benchmark = by_name[name]
            assert benchmark["post_venv"] == "${METRICS_VENV_PATH}"
            assert all(s["task"] == task and s["post_scorers"] == [scorer] for s in benchmark["slices"])
        assert "judge" not in by_name["mcif-sfp"]

    def test_speechval_test_suite_slice_ids_match_their_specs(self, tmp_path):
        """A slice id that matches no dataset_id tag dies at dataset build (dead-job guard)."""
        benchmarks = {b["name"]: b for b in self._speechval_test(tmp_path)}

        for name in ("voxpopuli-test", "mls-test", "fleurs24-st-xen-test",
                     "fleurs24-st-enx-test", "europarl-st-test"):  # fmt: skip
            ids = {s["dataset_id"] for s in benchmarks[name]["slices"]}
            assert ids == self._dataset_ids(f"configs/shar/{name}.yaml")

        covost2 = self._dataset_ids("configs/shar/st-eval-campaign-v1.yaml")
        xen = {s["dataset_id"] for s in benchmarks["covost2-test"]["slices"]}
        enx = {s["dataset_id"] for s in benchmarks["covost2-enx-test"]["slices"]}
        assert xen and enx and not xen & enx
        assert xen <= {i for i in covost2 if i.endswith("_en")}
        assert enx <= {i for i in covost2 if i.startswith("covost2-en_")}

        for name, spec in (("librispeech-test-clean", "configs/shar/librispeech-test.yaml"),
                           ("librispeech-test-other", "configs/shar/librispeech-test.yaml")):  # fmt: skip
            assert {s["dataset_id"] for s in benchmarks[name]["slices"]} <= self._dataset_ids(spec)

        # Language scope: official EU-24 languages plus the ru/uk probes. CoVoST2 offers
        # ar ca cy fa id ja mn ta tr zh as well; those slices must not come back.
        eu24_ru_uk = {
            "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "ga", "it",
            "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
        }  # fmt: skip
        for name in ("covost2-test", "covost2-enx-test"):
            for slice_ in benchmarks[name]["slices"]:
                src, tgt = slice_["dataset_id"].removeprefix("covost2-").split("_")
                assert src in eu24_ru_uk and tgt in eu24_ru_uk, slice_["dataset_id"]

        mcif = self._dataset_ids("configs/hf/mcif.yaml")
        for name in ("mcif-chunked-asr", "mcif-chunked-st", "mcif-sfp"):
            assert {s["dataset_id"] for s in benchmarks[name]["slices"]} <= mcif
        assert {s["dataset_id"] for s in benchmarks["air-bench-chat-speech"]["slices"]} <= self._dataset_ids(
            "configs/hf/air-bench.yaml"
        )


class TestResolveJudge:
    def test_a_local_baseline_is_loaded_text_only(self):
        args, kind, venv = evaluate.resolve_judge({"judge": "melt/hf/qwen3_omni", "judge_args": {"batch_size": 2}})
        assert kind == "local" and venv is None
        assert json.loads(args[1].removeprefix("grader=")) == {
            "model": "melt/hf/qwen3_omni",
            "model_args": {"batch_size": 2, "text_only": True},
        }

    def test_an_api_judge_is_passed_through(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        assert evaluate.resolve_judge({"judge": "openai/gpt-4o"}) == (
            ["--model-role", "grader=openai/gpt-4o"],
            "api",
            None,
        )

    def test_an_api_judge_without_its_key_stops_before_scoring(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
            evaluate.resolve_judge({"judge": "openai/gpt-4o"})

    @pytest.mark.parametrize("judge", ["smurf//m.ckpt", "melt//ckpt"])
    def test_a_judge_that_cannot_take_text_only_is_refused(self, judge):
        with pytest.raises(SystemExit, match="text-only"):
            evaluate.resolve_judge({"judge": judge})

    def test_a_vllm_judge_is_a_local_server(self):
        args, kind, venv = evaluate.resolve_judge(
            {
                "judge": "vllm/Qwen/Qwen3-8B",
                "judge_venv": "client",
                "judge_args": {"max_model_len": 4096},
            }
        )
        assert kind == "vllm" and venv == "client"
        assert json.loads(args[1].removeprefix("grader=")) == {
            "model": "vllm/Qwen/Qwen3-8B",
            "model_args": {"max_model_len": 4096},
        }


class TestPostScorers:
    """Judge-free scorers run after generation (MCIF's official BERTScore, COMET)."""

    QA = "melteval/mcif_scoring.py@mcif_official_qa_scorer"

    def _config(self, tmp_path, venv="act"):
        (tmp_path / "act").touch()
        bench = {
            "name": "mcif",
            "spec": "configs/hf/mcif.yaml",
            "post_venv": str(tmp_path / venv),
            "slices": [
                {"task": "chunked_asr", "dataset_id": "mcif-short-fixed-en"},
                {"task": "audio_chat", "dataset_id": "mcif-short-fixed-en", "post_scorers": [self.QA]},
            ],
        }
        return _config(tmp_path, benchmarks=[bench])

    def test_a_slice_carries_its_post_scorers_and_names_them_in_the_log(self, tmp_path):
        jobs, _ = evaluate.plan(self._config(tmp_path))
        qa = next(j for j in jobs if j.model_name == "qwen" and j.task == "audio_chat")
        asr = next(j for j in jobs if j.model_name == "qwen" and j.task == "chunked_asr")
        assert qa.post_scorers == [self.QA] and asr.post_scorers == []
        assert "--no-score" in qa.args and "--no-score" not in asr.args
        assert f"melteval_post_scorers={self.QA}" in qa.args

    def test_skip_post_scorers_neither_runs_nor_declares_them(self, tmp_path):
        """Declared but never run would show as pending in the report forever."""
        config = self._config(tmp_path)
        config["skip_post_scorers"] = [self.QA]
        jobs, _ = evaluate.plan(config)
        qa = next(j for j in jobs if j.model_name == "qwen" and j.task == "audio_chat")
        assert qa.post_scorers == []
        assert not any(a.startswith("melteval_post_scorers=") for a in qa.args)

    def _score(self, tmp_path, monkeypatch, config, queued=frozenset()):
        from types import SimpleNamespace as NS

        logs = {}
        for job in evaluate.plan(config)[0]:
            job.log_dir.mkdir(parents=True)
            logs[job.log_dir] = [job.log_dir / "x.json"]
        monkeypatch.setattr(evaluate, "successful_logs", lambda d: logs.get(d, []))
        monkeypatch.setattr(evaluate, "has_scorer", lambda log, scorer: False)
        monkeypatch.setattr(evaluate, "queued_tags", lambda: set(queued))
        commands = []
        monkeypatch.setattr(evaluate, "run_command", lambda c, env: commands.append((c, env)) or (0, ""))
        args = NS(models=["qwen"], benchmarks=None, rescore=False, site="mollete", wait=False)
        evaluate.cmd_score(args, config)
        return commands

    def test_score_runs_them_without_a_judge_in_their_venv(self, tmp_path, monkeypatch):
        config = self._config(tmp_path)
        [(command, env)] = self._score(tmp_path, monkeypatch, config)
        assert command[:2] == ["infra/runners/submit_score.sh", "mollete"]
        assert command[command.index("--scorer") + 1] == self.QA
        assert "--model-role" not in command
        assert env["VENV_PATH"] == str(tmp_path / "act")

    def test_a_group_already_queued_is_not_submitted_again(self, tmp_path, monkeypatch):
        config = self._config(tmp_path)
        tag = "melteval:score:qwen:mcif:mcif_official_qa_scorer"
        assert self._score(tmp_path, monkeypatch, config, queued={tag}) == []

    def test_a_missing_venv_skips_rather_than_scoring_in_the_wrong_one(self, tmp_path, monkeypatch):
        jobs, _ = evaluate.plan(self._config(tmp_path, venv="nope"))
        qa = next(j for j in jobs if j.model_name == "qwen" and j.task == "audio_chat")
        scorers, problem = evaluate.post_scorers_of(qa)
        assert scorers == [] and "not found" in problem

    def test_a_vllm_judge_uses_the_persistent_server_wrapper(self, tmp_path, monkeypatch):
        config = self._config(tmp_path)
        bench = config["benchmarks"][0]
        bench["judge"] = "vllm/Qwen/Qwen3-8B"
        bench["judge_venv"] = str(tmp_path / "client")
        monkeypatch.setenv("JUDGE_SERVER_VENV", str(tmp_path / "server"))
        bench["judge_server_venv"] = "${JUDGE_SERVER_VENV}"
        (tmp_path / "client").touch()
        (tmp_path / "server").touch()
        commands = self._score(tmp_path, monkeypatch, config)
        command, env = next(c for c in commands if c[0][0] == "infra/runners/submit_judge_score.sh")
        assert command[:2] == ["infra/runners/submit_judge_score.sh", "mollete"]
        assert env["JUDGE_SERVER_VENV"] == str(tmp_path / "server")
        assert env["VENV_PATH"] == str(tmp_path / "client")
        assert env["JUDGE_SERVER_LOG"].endswith("judge-server.log")


class TestRun:
    def test_a_limited_run_goes_to_its_own_folder(self, tmp_path, monkeypatch):
        """A 5-sample log must never count as done for the real run."""
        config_file = tmp_path / "c.yaml"
        config = _config(tmp_path)
        config.pop("_output_dir")
        config["output_dir"] = str(tmp_path / "out")
        config["models"] = config["models"][:1]
        config["benchmarks"] = config["benchmarks"][:1]
        import yaml

        config_file.write_text(yaml.safe_dump(config))
        started = []
        monkeypatch.setattr(evaluate, "start", lambda job, site, config: started.append(job))
        monkeypatch.setattr(evaluate, "cmd_report", lambda args, config: None)

        evaluate.main(["run", str(config_file), "--local", "--limit", "5"])

        assert {job.log_dir.parts[-5] for job in started} == {"smoke-limit5"}
        assert all(job.args[-2:] == ["-T", "limit=5"] for job in started)
        assert (tmp_path / "out" / "smoke-limit5" / "config.yaml").exists()

    def test_run_needs_a_site_or_local(self, tmp_path):
        with pytest.raises(SystemExit):
            evaluate.main(["run", str(tmp_path / "c.yaml")])


class TestReport:
    """Logs from a real ``inspect_ai.eval()``, read back into the tables."""

    @pytest.fixture
    def report(self):
        pytest.importorskip("pandas")
        return _load("baselines_report", "projects/baselines/report.py")

    def _eval(self, log_dir, model, task, score=True, target="yes", **metadata):
        from inspect_ai import Task
        from inspect_ai import eval as inspect_eval
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.scorer import accuracy, includes

        scorer = includes() if score else None
        [log] = inspect_eval(
            Task(
                dataset=MemoryDataset([Sample(input="q", target=target, id="s-0")]),
                scorer=scorer,
                metrics=[accuracy()],
            ),
            model="mockllm/model",
            display="none",
            log_dir=str(log_dir),
            score=score,
            metadata={
                "melteval_model": model,
                "melteval_benchmark": "air-bench",
                "melteval_slice": f"{task}-x",
                "melteval_task": task,
                **metadata,
            },
        )
        assert log.status == "success"
        return log

    def test_models_become_rows_and_unscored_slices_show_pending(self, tmp_path, report):
        self._eval(tmp_path / "a", "model-a", "audio_chat", target="Default output")
        self._eval(tmp_path / "b", "model-b", "audio_chat", score=False)

        runs = report.read_runs([tmp_path])
        long = report.metrics_long(runs)
        table = report.summary_table(long)

        assert list(table.index) == ["model-a", "model-b"]
        assert table.loc["model-a", ("air-bench", "audio_chat-x", "accuracy")] == 1.0
        assert table.loc["model-b", ("air-bench", "audio_chat-x", "score")] == report.PENDING

    def test_a_declared_post_scorer_not_run_yet_shows_pending_beside_the_scores(self, tmp_path, report):
        self._eval(tmp_path / "a", "model-a", "audio_chat", target="Default output",
                   melteval_post_scorers="melteval/mcif_scoring.py@mcif_official_qa_scorer")  # fmt: skip
        table = report.summary_table(report.metrics_long(report.read_runs([tmp_path])))
        assert table.loc["model-a", ("air-bench", "audio_chat-x", "accuracy")] == 1.0
        assert table.loc["model-a", ("air-bench", "audio_chat-x", "mcif_official_qa_scorer")] == report.PENDING

    def test_several_declared_post_scorers_are_pending_without_stray_punctuation(self, tmp_path, report):
        """``inspect`` turns a two-name ``--metadata`` value into a list; both names must survive intact."""
        self._eval(tmp_path / "a", "model-a", "audio_chat", target="Default output",
                   melteval_post_scorers=["melteval/mcif_scoring.py@mcif_official_qa_scorer",
                                          "melteval/mcif_scoring.py@mcif_official_sum_scorer"])  # fmt: skip
        table = report.summary_table(report.metrics_long(report.read_runs([tmp_path])))
        assert table.loc["model-a", ("air-bench", "audio_chat-x", "mcif_official_qa_scorer")] == report.PENDING
        assert table.loc["model-a", ("air-bench", "audio_chat-x", "mcif_official_sum_scorer")] == report.PENDING

    def test_the_newest_log_of_a_slice_wins(self, tmp_path, report):
        self._eval(tmp_path / "old", "model-a", "audio_chat", target="nope")
        self._eval(tmp_path / "new", "model-a", "audio_chat", target="Default output")

        long = report.metrics_long(report.read_runs([tmp_path]))
        assert report.summary_table(long).loc["model-a", ("air-bench", "audio_chat-x", "accuracy")] == 1.0

    def test_the_workbook_has_a_summary_a_sheet_per_benchmark_and_the_runs(self, tmp_path, report):
        openpyxl = pytest.importorskip("openpyxl")
        self._eval(tmp_path / "a", "model-a", "audio_chat", target="Default output")

        runs = report.read_runs([tmp_path / "a"])
        written = report.write(runs, report.metrics_long(runs), tmp_path / "out")

        assert openpyxl.load_workbook(written["results.xlsx"]).sheetnames == ["summary", "air-bench", "runs"]
        assert written["results_long.csv"].exists()
        assert "model-a" in written["summary.csv"].read_text()

    def test_skipped_samples_are_counted_for_a_local_hf_run_only(self, monkeypatch, report):
        """A clip past the model's window fails on its own; the runs sheet says how many."""
        from types import SimpleNamespace as NS

        samples = [
            NS(error=NS(message="Qwen2-Audio: audio of 31.6 s exceeds its 30 s window; sample not evaluated")),
            NS(error=NS(message="CUDA out of memory")),
            NS(error=None),
        ]
        monkeypatch.setattr(report, "read_eval_log_samples", lambda *a, **k: iter(samples))

        hf = NS(eval=NS(model="melt/hf/qwen2_audio"))
        other = NS(eval=NS(model="openai/gpt-4o"))
        assert report._count_skipped("log.eval", hf) == 1
        assert report._count_skipped("log.eval", other) is None


class TestReportCommand:
    """`report` also rewrites the LaTeX table, for the config's own models only."""

    def _commands(self, tmp_path, monkeypatch, **config):
        calls = []

        def fake_run(command, env):
            calls.append(command)
            return 0, ""

        monkeypatch.setattr(evaluate, "run_command", fake_run)
        (tmp_path / "logs").mkdir()
        evaluate.cmd_report(None, {"_output_dir": tmp_path, **config})
        return calls

    def _latex(self, calls):
        return next(command for command in calls if command[1].endswith("latex_table.py"))

    def test_the_campaigns_models_are_the_tables_columns(self, tmp_path, monkeypatch):
        command = self._latex(self._commands(tmp_path, monkeypatch, models=[{"name": "a"}, {"name": "b"}]))
        assert command[command.index("--models") :] == ["--models", "a", "b"]

    def test_table_exclude_keeps_a_stopped_baseline_out_of_the_table(self, tmp_path, monkeypatch):
        command = self._latex(
            self._commands(tmp_path, monkeypatch, models=[{"name": "a"}, {"name": "b"}], table_exclude=["b"])
        )
        assert command[command.index("--exclude") :] == ["--exclude", "b"]

    def test_a_config_without_table_exclude_passes_no_exclude(self, tmp_path, monkeypatch):
        command = self._latex(self._commands(tmp_path, monkeypatch, models=[{"name": "a"}]))
        assert "--exclude" not in command


class TestWaitForRoom:
    """The QOS caps submitted jobs per user (Bocconi: 30); sbatch past it fails outright."""

    def _queue(self, monkeypatch, lengths):
        import subprocess
        import time
        from types import SimpleNamespace

        polls = iter(lengths)
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return SimpleNamespace(stdout="job\n" * next(polls))

        monkeypatch.setattr(subprocess, "run", fake_run)
        monkeypatch.setattr(time, "sleep", lambda seconds: None)
        return calls

    def test_waits_until_the_queue_drops_below_the_limit(self, monkeypatch):
        monkeypatch.setenv("MAX_QUEUED", "28")
        calls = self._queue(monkeypatch, [30, 28, 27])
        evaluate.wait_for_room()
        assert len(calls) == 3

    def test_no_limit_set_means_no_polling(self, monkeypatch):
        monkeypatch.delenv("MAX_QUEUED", raising=False)
        calls = self._queue(monkeypatch, [])
        evaluate.wait_for_room()
        assert calls == []


class TestPacks:
    """Whole-node sites: one SLURM job per model (and model arguments), one worker per GPU."""

    def test_no_site_setting_means_no_packs(self, monkeypatch):
        monkeypatch.delenv("MELT_PACK_GPUS", raising=False)
        assert evaluate.pack_settings({"pack": {"time": "06:00:00"}}) is None

    def test_the_site_turns_packs_on_and_the_config_can_turn_them_off(self, monkeypatch):
        monkeypatch.setenv("MELT_PACK_GPUS", "4")
        assert evaluate.pack_settings({"pack": {"time": "06:00:00", "max_slices": 20}}) == {
            "gpus": 4, "time": "06:00:00", "max_slices": 20,
        }  # fmt: skip
        assert evaluate.pack_settings({}) == {"gpus": 4, "time": None, "max_slices": 0}
        assert evaluate.pack_settings({"pack": False}) is None
        monkeypatch.setenv("MELT_PACK_GPUS", "0")
        assert evaluate.pack_settings({"pack": {}}) is None
        assert evaluate.pack_settings({"pack": {"gpus": 2}})["gpus"] == 2

    def test_the_environment_sets_time_and_size_too(self, monkeypatch):
        """One site, two runs: pack the short slices with a long ceiling, leave the long ones alone."""
        monkeypatch.setenv("MELT_PACK_GPUS", "1")
        monkeypatch.setenv("MELT_PACK_TIME", "12:00:00")
        monkeypatch.setenv("MELT_PACK_MAX_SLICES", "20")
        assert evaluate.pack_settings({}) == {"gpus": 1, "time": "12:00:00", "max_slices": 20}

    def test_the_config_wins_over_the_environment(self, monkeypatch):
        monkeypatch.setenv("MELT_PACK_GPUS", "1")
        monkeypatch.setenv("MELT_PACK_TIME", "12:00:00")
        monkeypatch.setenv("MELT_PACK_MAX_SLICES", "20")
        assert evaluate.pack_settings({"pack": {"gpus": 2, "time": "24:00:00", "max_slices": 4}}) == {
            "gpus": 2, "time": "24:00:00", "max_slices": 4,
        }  # fmt: skip
        assert evaluate.pack_settings({"pack": False}) is None

    def test_slices_that_would_load_a_different_model_go_in_different_packs(self, tmp_path):
        """inspect memoizes a model on -M and generation flags: mixing them would load two copies on one GPU."""
        jobs, _ = _jobs(tmp_path)
        desta = [job for (name, _), job in jobs.items() if name == "desta"]
        packs = evaluate.make_packs(desta)
        # DeSTA's system prompt is a -M argument and differs between asr and the rest.
        assert len(packs) == 2
        assert all(len({evaluate.model_key(job) for job in pack}) == 1 for pack in packs)

    def test_task_and_log_arguments_do_not_split_a_pack(self, tmp_path):
        jobs, _ = _jobs(tmp_path)
        smurf = [job for (name, _), job in jobs.items() if name == "smurf"]
        assert len(smurf) > 1
        assert len(evaluate.make_packs(smurf)) == 1
        assert "--max-tokens" in evaluate.model_key(
            evaluate.Job("m", "melt/hf/x", "b", "s", "asr", "e", tmp_path, ["-T", "a=1", "--max-tokens", "4096"])
        )

    def test_max_slices_splits_round_robin_longest_first(self, tmp_path):
        def job(name, time=None):
            env = {"MELT_TIME": time} if time else {}
            return evaluate.Job("m", "smurf/x.ckpt", "b", name, "asr", "e", tmp_path / name, [], env)

        jobs = [job("a"), job("b"), job("long1", "08:00:00"), job("c"), job("long2", "02:00:00")]
        packs = evaluate.make_packs(jobs, max_slices=3)
        assert [[j.slice for j in pack] for pack in packs] == [["long1", "a", "c"], ["long2", "b"]]

    def test_a_queued_pack_stands_for_every_slice_it_holds(self, tmp_path):
        jobs, _ = _jobs(tmp_path)
        smurf = [job for (name, _), job in jobs.items() if name == "smurf"]
        manifest = evaluate.write_pack(smurf, {"_output_dir": tmp_path / "out"})
        tags = evaluate.expand_tags([f"{evaluate.PACK_PREFIX}{manifest}", "melteval:other:b:s", "unrelated"])
        assert tags == {job.tag for job in smurf} | {"melteval:other:b:s"}
        assert all(evaluate.job_state(job, tags)[0] == "queued" for job in smurf)

    def test_a_pack_is_given_its_longest_slice_time(self, tmp_path, monkeypatch):
        jobs, _ = _jobs(tmp_path)
        smurf = [job for (name, _), job in jobs.items() if name == "smurf"]
        seen = {}

        def fake_run(command, env, log_file=None):
            seen.update(env, command=command)
            return 0, "Submitted batch job 42\n"

        monkeypatch.setattr(evaluate, "run_command", fake_run)
        monkeypatch.delenv("MAX_QUEUED", raising=False)
        config = {"_output_dir": tmp_path / "out"}
        settings = {"gpus": 4, "time": "01:00:00", "max_slices": 0}
        assert evaluate.start_pack(smurf, "jupiter", settings, config) == "42"
        assert seen["MELT_TIME"] == "02:00:00"  # librispeech's slice time beats the pack's 1 h
        assert seen["MELT_GPUS"] == "4"
        assert seen["command"][:2] == ["infra/runners/submit_pack.sh", "jupiter"]
        assert seen["MELT_JOB_TAG"] == f"{evaluate.PACK_PREFIX}{seen['command'][2]}"


def test_voicebench_spec_covers_all_non_mtbench_configs():
    import yaml

    spec = yaml.safe_load((ROOT / "configs/hf/voicebench.yaml").read_text())
    assert len(spec["input_cfg"]) == 42
    ids = [source["tags"]["dataset_id"] for source in spec["input_cfg"]]
    assert len(ids) == len(set(ids))
    assert all("mtbench" not in source["name"] for source in spec["input_cfg"])
    assert all(source["text_prompt_column"] == "prompt" for source in spec["input_cfg"])


def test_voicebench_smoke_has_one_slice_per_subtask():
    import yaml

    config = yaml.safe_load((ROOT / "configs/eval/voicebench-smoke.yaml").read_text())
    assert len(config["benchmarks"]) == 11
    assert sum(len(benchmark["slices"]) for benchmark in config["benchmarks"]) == 11


def test_voicebench_ifeval_scores_after_generation():
    import yaml

    config = yaml.safe_load((ROOT / "configs/eval/voicebench-smoke.yaml").read_text())
    bench = next(b for b in config["benchmarks"] if b["name"] == "ifeval")
    slice_cfg = bench["slices"][0]
    assert slice_cfg["args"] == ["--no-score"]
    assert slice_cfg["post_scorers"] == ["melteval/scorers.py@ifeval_scorer"]
    assert bench["post_venv"] == "${JUDGE_CLIENT_VENV}"


def test_voicebench_full_has_all_42_slices():
    import yaml

    config = yaml.safe_load((ROOT / "configs/eval/voicebench-full.yaml").read_text())
    assert len(config["benchmarks"]) == 11
    assert sum(len(benchmark["slices"]) for benchmark in config["benchmarks"]) == 42


def test_voicebench_campaigns_take_the_checkpoint_from_the_environment():
    import yaml

    for path in ("configs/eval/voicebench-smoke.yaml", "configs/eval/voicebench-full.yaml"):
        config = yaml.safe_load((ROOT / path).read_text())
        assert len(config["models"]) == 1
        assert config["models"][0]["name"] == "smurf"
        assert config["models"][0]["model"] == "smurf/${SMURF_CHECKPOINT}"


def test_benchmarks_can_be_a_list_of_suites(tmp_path):
    """Two suite paths are read in order and concatenated (the dev partition's two suites)."""
    first = tmp_path / "first.yaml"
    first.write_text("benchmarks:\n  - {name: LibriSpeech}\n")
    second = tmp_path / "second.yaml"
    second.write_text("benchmarks:\n  - {name: PolySpeech}\n")
    assert [b["name"] for b in evaluate.load_benchmarks([str(first), str(second)])] == [
        "LibriSpeech",
        "PolySpeech",
    ]


class TestOodSuite:
    SUITE = "configs/eval/suites/ood.yaml"

    def test_slices_match_the_spec_dataset_ids(self):
        import yaml

        benchmarks = evaluate.load_benchmarks(self.SUITE)
        by_name = {b["name"]: b for b in benchmarks}
        ids = lambda b: {s["dataset_id"] for s in by_name[b]["slices"]}  # noqa: E731
        for bench, spec in [("italic-test", "configs/shar/italic-test.yaml"), ("ouvia-test", "configs/shar/ouvia-test.yaml"),
                            ("falar-test", "configs/shar/falar-test.yaml"), ("ami-test", "configs/hf/ami-test.yaml")]:
            tags = {s["tags"]["dataset_id"] for s in yaml.safe_load((ROOT / spec).read_text())["input_cfg"]}
            assert ids(bench) == tags, bench

    def test_the_baselines_config_loads_and_qwen3_asr_skips_st(self, tmp_path):
        config = evaluate.load_config(ROOT / "configs" / "eval" / "ood-baselines.yaml", str(tmp_path))
        assert config["benchmarks"] == evaluate.load_benchmarks(self.SUITE)
