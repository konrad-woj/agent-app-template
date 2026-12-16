"""Phase 2 bake-off plumbing that needs no model weights: prompts, label maps, serving, load, report."""

import asyncio
import importlib
import time
from pathlib import Path

import pytest

from evals.decision_bench import bakeoff
from evals.decision_bench.clients import MODELS, ScoredSpan, load_client
from evals.decision_bench.clients.gliner import drop_overlaps
from evals.decision_bench.clients.phi_map import OPENMED, VELA, is_phi_age, map_span, merge_adjacent, trim
from evals.decision_bench.clients.prompts import input_text, label_descriptions, plain, question
from evals.decision_bench.clients.vela import parts_for
from evals.decision_bench.loadgen import run_load
from evals.decision_bench.metrics import Prediction, accuracy_at_coverage
from evals.decision_bench.schemas import load_label_set
from evals.decision_bench.serving import MicroBatcher, SharedModel, WorkerPool

PHI_LABELS = set(load_label_set("phi_hipaa@1").label_ids)


class TestPrompts:
    def test_plain_rewrites_parentheses_and_whitespace(self) -> None:
        assert plain("Find  published info (findings, guidelines).") == "Find published info, findings, guidelines."
        assert plain("A (b) c") == "A, b, c"

    @pytest.mark.parametrize(
        "ref",
        [
            "routing_scope@1",
            "routing_tool@1",
            "routing_tier@1",
            "eval_claim_support@1",
            "eval_refusal@1",
            "eval_clinical_advice@1",
            "eval_key_points@1",
            "phi_hipaa@1",
        ],
    )
    def test_every_description_is_safe_for_gliner2(self, ref: str) -> None:
        label_set = load_label_set(ref)
        for text in [question(label_set), *label_descriptions(label_set).values()]:
            assert "(" not in text and ")" not in text and "\n" not in text

    def test_input_text(self) -> None:
        claims = load_label_set("eval_claim_support@1")
        assert input_text(claims, "E.", "C.") == "Evidence snippet: E.\n\nClaim from the answer: C."
        assert input_text(load_label_set("routing_tool@1"), None, "hi") == "hi"

    def test_vela_parts(self) -> None:
        assert parts_for(load_label_set("routing_scope@1"), None, "hi") == ([{"type": "user", "text": "hi"}], "user")
        parts, target = parts_for(load_label_set("eval_refusal@1"), "Q?", "A.")
        assert [p["type"] for p in parts] == ["user", "answer"] and target == "answer"
        parts, _ = parts_for(load_label_set("eval_claim_support@1"), "E.", "C.")
        assert [p["type"] for p in parts] == ["context", "answer"]


class TestPhiMap:
    @pytest.mark.parametrize("table", [OPENMED, VELA], ids=["openmed", "vela"])
    def test_every_mapping_targets_a_phi_label(self, table: dict[str, str | None]) -> None:
        assert {v for v in table.values() if v is not None} <= PHI_LABELS

    def test_ages_under_90_are_dropped(self) -> None:
        text = "aged 91, her son is 45"
        assert map_span(text, 5, 7, "age", 0.9, OPENMED) == ScoredSpan(5, 7, "age_over_89", 0.9)
        assert map_span(text, 20, 22, "age", 0.9, OPENMED) is None
        assert is_phi_age("in her nineties") and not is_phi_age("89")

    def test_non_phi_types_and_whitespace(self) -> None:
        assert map_span("He is a nurse", 8, 13, "occupation", 0.9, OPENMED) is None
        assert map_span("Hi Anna", 2, 7, "first_name", 0.9, OPENMED) == ScoredSpan(3, 7, "name", 0.9)
        assert trim("  ab ", 0, 5) == (2, 4)
        with pytest.raises(ValueError, match="no phi_hipaa mapping"):
            map_span("x", 0, 1, "made_up", 0.9, OPENMED)

    def test_merge_adjacent_joins_pieces_of_one_value(self) -> None:
        text = "Anna Novak, +49 30 1234567"
        spans = [ScoredSpan(0, 4, "name", 0.9), ScoredSpan(5, 10, "name", 0.8), ScoredSpan(12, 13, "phone", 0.7)]
        spans.append(ScoredSpan(13, 26, "phone", 0.9))
        assert merge_adjacent(text, spans) == [ScoredSpan(0, 10, "name", 0.8), ScoredSpan(12, 26, "phone", 0.7)]

    def test_drop_overlaps_keeps_the_most_confident(self) -> None:
        spans = [ScoredSpan(0, 5, "name", 0.6), ScoredSpan(3, 8, "geo", 0.9), ScoredSpan(10, 12, "date", 0.5)]
        assert drop_overlaps(spans) == [ScoredSpan(3, 8, "geo", 0.9), ScoredSpan(10, 12, "date", 0.5)]


class TestRegistry:
    @pytest.mark.parametrize("key", sorted(MODELS))
    def test_factories_import_without_model_libraries(self, key: str) -> None:
        module_name, _, class_name = MODELS[key].factory.partition(":")
        assert hasattr(importlib.import_module(module_name), class_name)

    def test_unknown_model(self) -> None:
        with pytest.raises(ValueError, match="unknown model"):
            load_client("gpt-17")

    def test_zero_shot_config_names_known_models_and_datasets(self) -> None:
        cfg = bakeoff.load_config(bakeoff.DEFAULT_CONFIG)
        assert "bosun" not in cfg.models
        for track, names in cfg.datasets.items():
            for name in names:
                assert (bakeoff.DATASETS_DIR / name).is_file()
            assert all(track in MODELS[m].tracks for m in cfg.models if track in MODELS[m].tracks)
        assert set(cfg.latency.workloads) == {"A", "B", "C"}


def _slow_double(x: int) -> int:
    time.sleep(0.01)
    return 2 * x


class TestServingAndLoad:
    def test_shared_model_bounds_concurrency(self) -> None:
        inflight, peak = 0, 0

        def call(x: int) -> int:
            nonlocal inflight, peak
            inflight += 1
            peak = max(peak, inflight)
            time.sleep(0.01)
            inflight -= 1
            return x

        server = SharedModel(call, max_inflight=2)
        result = asyncio.run(run_load(server.submit, list(range(5)), concurrency=8, requests=20, warmup=0))
        assert peak <= 2 and result.errors == 0 and result.latency_ms["n"] == 20

    def test_micro_batcher_batches_and_keeps_order(self) -> None:
        async def go() -> tuple[list[int], list[int]]:
            server = MicroBatcher(lambda xs: [2 * x for x in xs], max_batch=4, max_wait_ms=20)
            outputs = await asyncio.gather(*(server.submit(i) for i in range(10)))
            await server.aclose()
            return list(outputs), server.batch_sizes

        outputs, sizes = asyncio.run(go())
        assert outputs == [2 * i for i in range(10)]
        assert max(sizes) == 4 and sum(sizes) == 10

    def test_micro_batcher_passes_errors_to_every_request(self) -> None:
        def boom(_: list[int]) -> list[int]:
            raise RuntimeError("model down")

        async def go() -> int:
            server = MicroBatcher(boom, max_batch=4, max_wait_ms=5)
            result = await run_load(server.submit, [1, 2], concurrency=2, requests=4, warmup=0)
            await server.aclose()
            return result.errors

        assert asyncio.run(go()) == 4

    def test_worker_pool_runs_in_other_processes(self) -> None:
        server = WorkerPool(_slow_double, time.time, (), processes=2)
        server.warm()

        async def go() -> list[int]:
            outputs = await asyncio.gather(*(server.submit(i) for i in range(6)))
            await server.aclose()
            return list(outputs)

        assert asyncio.run(go()) == [0, 2, 4, 6, 8, 10]

    def test_load_cycles_items_and_records_outputs(self) -> None:
        async def submit(x: int) -> int:
            return x

        result = asyncio.run(run_load(submit, [10, 20, 30], concurrency=2, requests=7, warmup=1))
        assert result.outputs == {0: 10, 1: 20, 2: 30}
        assert result.requests == 7 and result.throughput_rps > 0


def test_accuracy_at_coverage() -> None:
    gold = ["a", "b", "a", "b"]
    preds = [
        Prediction("a", 0.9),
        Prediction("a", 0.8),
        Prediction("a", 0.4),
        Prediction("b", 0.2),
    ]
    assert accuracy_at_coverage(gold, preds, 0.5) == pytest.approx(0.5)  # keeps 0.9 (right) and 0.8 (wrong)
    assert accuracy_at_coverage(gold, preds, 1.0) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        accuracy_at_coverage(gold, preds, 0.0)


def _model_result(model: str, track: str, macro_f1: float, p95: float) -> dict:
    result = {
        "track": track,
        "dataset": "routing_scope.gold.yaml",
        "accuracy": macro_f1,
        "accuracy_ci95": (0.5, 0.9),
        "macro_f1": macro_f1,
        "kappa": 0.5,
        "accuracy_at_50_coverage": 0.9,
        "ece": 0.1,
        "item_latency_ms": {"p50": 20.0},
    }
    row = {
        "concurrency": 25,
        "latency_ms": {"p50": p95 / 2, "p95": p95},
        "throughput_rps": 30.0,
        "label_agreement": 1.0,
    }
    latency = [{"track": track, "variants": {"S1": [row], "S2": []}}]
    return {"model": model, "results": [result], "latency": latency}


def test_report_names_the_leader_and_the_latency_gate(tmp_path: Path) -> None:
    models = [_model_result("fast", "A", 0.6, 120.0), _model_result("good", "A", 0.8, 450.0)]
    env = {"cpu": "test CPU", "cpus": 4, "platform": "linux", "packages": {"torch": "2.12.0"}}
    report = bakeoff.render_report(models, {}, env)
    assert "Zero-shot leader (highest mean macro-F1): good** — p95 450 ms" in report
    assert "misses the 200 ms gate" in report and "quality gate: see cascade.py with the LLM-only run" in report
    assert "| fast | A | S2 | n/a |" in report


def test_report_titles_fine_tuned_runs(tmp_path: Path) -> None:
    models = [_model_result("deberta", "A", 0.8, 150.0), _model_result("gliner-small-ft", "A", 0.7, 90.0)]
    env = {"cpu": "test CPU", "cpus": 4, "platform": "linux", "packages": {"torch": "2.12.0"}}
    report = bakeoff.render_report(models, {}, env)
    assert report.startswith("# Decision bench — Phase 3 fine-tuned bake-off")
    assert "**Leader (highest mean macro-F1): deberta** — p95 150 ms" in report
    assert "meets the 200 ms gate" in report


def test_fine_tuned_entries_point_at_the_finetune_folder() -> None:
    from evals.decision_bench.clients import FINETUNABLE, FINETUNE_DIR, MODELS

    for key in FINETUNABLE:
        spec = MODELS[f"{key}-ft"]
        assert spec.kwargs["model_id"] == MODELS[key].kwargs["model_id"]
        assert spec.kwargs["adapter"] == str(FINETUNE_DIR / key / "adapter")
    assert MODELS["deberta"].kwargs["run_dir"] == str(FINETUNE_DIR / "deberta")
    assert FINETUNE_DIR.parts[-3:] == (".runs", "decision_bench", "finetune")


def test_finetuned_bakeoff_config_loads() -> None:
    cfg = bakeoff.load_config(Path("evals/configs/decision_finetuned.yaml"))
    assert {"gliner-small-ft", "deberta", "vela"} <= set(cfg.models)
