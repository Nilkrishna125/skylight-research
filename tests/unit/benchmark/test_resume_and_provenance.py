"""Per-group checkpoints, resume, generation caps and result provenance."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pandas as pd
import pytest

from benchmark import Benchmark
from benchmark.base import CHECKPOINT_FILE
from benchmark.executor import BenchmarkExecutor
from benchmark.executor_config import (
    AdapterConfig,
    BenchmarkConfig,
    filter_existing_results,
    generate_benchmark_stubs,
)
from benchmark.utils.provenance import code_provenance, stable_hash
from sparse_attention_hub.sparse_attention.research_attention import (
    ResearchAttentionConfig,
)

pytestmark = pytest.mark.unit


class ToyBenchmark(Benchmark):
    all_datasets = ["toy"]
    benchmark_name = "toy"
    huggingface_dataset_id = "local/toy"

    def __init__(self, frame: pd.DataFrame) -> None:
        super().__init__(["toy"])
        self.frame = frame

    def _load_datasets(self) -> pd.DataFrame:
        return self.frame.copy()

    def post_run_evaluate(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        return {"answered": int(results_df["predicted_answer"].notna().sum())}


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "context": ["C1", "C1", "C2", "C3"],
            "question": ["q1a", "q1b", "q2", "q3"],
            "answer_prefix": ["A:"] * 4,
            "max_new_tokens": [50, 50, 100, 20],
        }
    )


class RecordingAdapter:
    """Answers every question; optionally fails on one context."""

    def __init__(self, fail_on: str = "") -> None:
        self.fail_on = fail_on
        self.calls: List[Dict[str, Any]] = []
        self.model_name = "toy-model"
        self.sparse_attention_config = None

    def process_request(self, request, generation_kwargs, request_kwargs):
        if request.context == self.fail_on:
            raise RuntimeError("simulated crash")
        self.calls.append(
            {"context": request.context, "max_new_tokens": generation_kwargs["max_new_tokens"]}
        )
        return SimpleNamespace(responses=[f"{request.context}:{q}" for q in request.questions])


def test_each_group_gets_its_own_cap_and_caller_kwargs_are_unchanged():
    adapter = RecordingAdapter()
    kwargs = {"max_new_tokens": 80}
    ToyBenchmark(frame())._process_all_requests(adapter, frame(), kwargs, {})
    caps = {call["context"]: call["max_new_tokens"] for call in adapter.calls}
    # C2's dataset cap (100) is not shrunk by C1's (50); C3 keeps its own 20.
    assert caps == {"C1": 50, "C2": 80, "C3": 20}
    assert kwargs == {"max_new_tokens": 80}


def test_crash_keeps_finished_groups_and_restart_resumes(tmp_path):
    checkpoint = tmp_path / CHECKPOINT_FILE
    benchmark = ToyBenchmark(frame())
    with pytest.raises(RuntimeError, match="simulated crash"):
        benchmark._process_all_requests(
            RecordingAdapter(fail_on="C2"), frame(), {}, {},
            checkpoint_path=checkpoint, checkpoint_identity="id-1",
        )
    lines = checkpoint.read_text().splitlines()
    assert json.loads(lines[0]) == {"schema": 1, "identity_sha256": "id-1"}
    assert [json.loads(line)["responses"] for line in lines[1:]] == [["C1:q1a", "C1:q1b"]]

    resumed = RecordingAdapter()
    results = benchmark._process_all_requests(
        resumed, frame(), {}, {}, checkpoint_path=checkpoint, checkpoint_identity="id-1"
    )
    assert [call["context"] for call in resumed.calls] == ["C2", "C3"]
    assert results["predicted_answer"].tolist() == ["C1:q1a", "C1:q1b", "C2:q2", "C3:q3"]
    assert len(checkpoint.read_text().splitlines()) == 4  # header + 3 groups


def test_interrupted_last_line_is_redone(tmp_path):
    checkpoint = tmp_path / CHECKPOINT_FILE
    benchmark = ToyBenchmark(frame())
    with pytest.raises(RuntimeError):
        benchmark._process_all_requests(
            RecordingAdapter(fail_on="C3"), frame(), {}, {},
            checkpoint_path=checkpoint, checkpoint_identity="id",
        )
    with open(checkpoint, "a") as handle:
        handle.write('{"key": "partial')  # crash in the middle of a write
    resumed = RecordingAdapter()
    benchmark._process_all_requests(
        resumed, frame(), {}, {}, checkpoint_path=checkpoint, checkpoint_identity="id"
    )
    assert [call["context"] for call in resumed.calls] == ["C3"]


def test_checkpoint_from_other_identity_is_refused(tmp_path):
    checkpoint = tmp_path / CHECKPOINT_FILE
    benchmark = ToyBenchmark(frame())
    benchmark._process_all_requests(
        RecordingAdapter(), frame(), {}, {}, checkpoint_path=checkpoint, checkpoint_identity="a"
    )
    with pytest.raises(RuntimeError, match="different configuration or code"):
        benchmark._process_all_requests(
            RecordingAdapter(), frame(), {}, {},
            checkpoint_path=checkpoint, checkpoint_identity="b",
        )


def test_run_benchmark_records_provenance_and_resumes(tmp_path):
    benchmark = ToyBenchmark(frame())
    with pytest.raises(RuntimeError):
        benchmark.run_benchmark(RecordingAdapter(fail_on="C3"), str(tmp_path))
    assert not (tmp_path / "raw_results.csv").exists()
    adapter = RecordingAdapter()
    metrics = benchmark.run_benchmark(adapter, str(tmp_path))
    assert metrics == {"answered": 4}
    assert [call["context"] for call in adapter.calls] == ["C3"]
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["sparse_attention_config_sha256"] == stable_hash(None)
    assert config["code_provenance"] == code_provenance()
    assert len(config["run_identity_sha256"]) == 64


def stubs(root: Path, config: Any) -> list:
    return generate_benchmark_stubs(
        model_names=["org/model"],
        sparse_attention_configs=[("quarot", config)],
        benchmark_configs=[BenchmarkConfig("longbench", ["narrativeqa"])],
        adapter_config=AdapterConfig(),
        base_result_dir=str(root),
    )


def write_result(stub: Any, **config_fields: Any) -> None:
    path = Path(stub.result_dir)
    path.mkdir(parents=True)
    (path / "raw_results.csv").write_text("predicted_answer\nold\n")
    (path / "config.json").write_text(json.dumps(config_fields))


def test_resume_accepts_matching_and_legacy_results(tmp_path):
    config = ResearchAttentionConfig(masker_configs=[])
    matching = stubs(tmp_path / "a", config)
    write_result(
        matching[0],
        sparse_attention_config_sha256=stable_hash(config),
        code_provenance=code_provenance(),
    )
    assert filter_existing_results(matching, verbose=False) == ([], matching)

    legacy = stubs(tmp_path / "b", config)
    write_result(legacy[0])  # written before provenance existed
    assert filter_existing_results(legacy, verbose=False) == ([], legacy)


def test_resume_refuses_other_config_or_code(tmp_path):
    config = ResearchAttentionConfig(masker_configs=[])
    other_config = stubs(tmp_path / "a", config)
    write_result(other_config[0], sparse_attention_config_sha256=stable_hash(None))
    with pytest.raises(ValueError, match="different configuration"):
        filter_existing_results(other_config, verbose=False)

    other_code = stubs(tmp_path / "b", config)
    write_result(
        other_code[0],
        sparse_attention_config_sha256=stable_hash(config),
        code_provenance={"git_commit": "0" * 40, "git_diff_sha256": None},
    )
    with pytest.raises(ValueError, match="different code"):
        filter_existing_results(other_code, verbose=False)


def test_duplicate_config_names_are_rejected():
    fake_executor = SimpleNamespace(logger=logging.getLogger("test"))
    with pytest.raises(ValueError, match="Duplicate sparse config names"):
        BenchmarkExecutor._validate_matrix_parameters(
            fake_executor,
            ["org/model"],
            [("same", None), ("same", ResearchAttentionConfig(masker_configs=[]))],
            [BenchmarkConfig("longbench", ["narrativeqa"])],
            AdapterConfig(),
        )


def test_stable_hash_distinguishes_configs():
    assert stable_hash(None) != stable_hash(ResearchAttentionConfig(masker_configs=[]))
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
