"""Phase 0 probe: CPU latency and identical-output checks for one decision model.

Results: docs/research/2026-12-decision-models-phase0.md. Run one model per process; it prints one JSON line.

    uv run --no-project --python 3.13 --exclude-newer "30 days" \
        --with torch --with transformers --with gliner2 --with tokz-opendecision --with peft --with accelerate \
        python -I docs/research/2026-12-decision-models-phase0-probe.py <model>

Models: gliner-small gliner-base decide gliguard opendecision openmed vela bosun bosun-bf16
"""

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

KEY = sys.argv[1]
LABELS = ["billing", "technical", "account", "sales"]
TEXTS = [
    "I was charged twice for my May invoice.",
    "The app keeps logging me out every few minutes on Android 15, even after I reinstall it and clear the cache.",
    "Can I add three more seats to our team plan?",
    "Please change the email address on my account to the new one.",
]
PII_TEXTS = [
    "Patient Anna Schmidt, born 1984-03-12, phone +49 30 1234567, works at Siemens AG.",
    "Contact John Miller at john.miller@example.com about the claim.",
    "Dr. Lee saw the patient on 2026-11-02 in Boston.",
    "No personal data in this sentence at all.",
]


def rnd(x, nd=6):
    """Round floats recursively so tiny float noise shows up as a separate 'close' check."""
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: rnd(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, nd) for v in x]
    return x


def load():
    """Return (run_one(text) -> json-able output, run_batch(texts) or None, texts, notes)."""
    if KEY in ("gliner-small", "gliner-base", "decide", "gliguard"):
        from gliner2 import AutoExtractor

        rid = {
            "gliner-small": "fastino/gliner2.5-small-v1",
            "gliner-base": "fastino/gliner2.5-base-v1",
            "decide": "fastino/GLiNER2.5-Decide",
            "gliguard": "fastino/gliguard-LLMGuardrails-300M",
        }[KEY]
        m = AutoExtractor.from_pretrained(rid)
        tasks = {"queue": LABELS}

        def one(t):
            return m.classify_text(t, tasks, include_confidence=True)

        def batch(ts):
            return m.batch_classify_text(ts, tasks, batch_size=len(ts), include_confidence=True)

        return one, batch, TEXTS
    if KEY == "opendecision":
        from opendecision import Choice, OpenDecision

        m = OpenDecision.from_pretrained("Tokz-labs/OpenDecision-Small")

        def one(t):
            r = m.decide(t, {"queue": Choice(LABELS)})["queue"]
            return {"best": r.best, "policy": dict(r.policy)}

        return one, None, TEXTS
    if KEY == "openmed":
        from transformers import pipeline

        p = pipeline(
            "token-classification",
            model="OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1",
            aggregation_strategy="simple",
            device="cpu",
        )

        def clean(r):
            return [{k: (float(v) if k == "score" else v) for k, v in e.items()} for e in r]

        def one(t):
            return clean(p(t))

        def batch(ts):
            return [clean(r) for r in p(ts, batch_size=len(ts))]

        return one, batch, PII_TEXTS
    if KEY in ("bosun", "bosun-bf16"):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM

        # Load from the local snapshot path: loading by repo id fails with HF_HUB_OFFLINE=1.
        path = snapshot_download("Hanno-Labs/bosun-v3.1-0.6b", revision="5e78a37c8d86860ebac9ef2d5327d6299498498e")
        dtype = "auto" if KEY == "bosun-bf16" else torch.float32  # fp32 is 2.5x faster on x86 CPU
        m = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=dtype, device_map="cpu")
        m.eval()
        cands = [{"id": c, "label": c.title()} for c in LABELS]

        def one(t, row_id="0"):
            r = m.predict(
                state={"request": t},
                instructions="Choose the support queue.",
                decision_type="choice",
                row_id=row_id,
                candidates=cands,
            )
            probs = r["probabilities"]
            return {"best": LABELS[max(range(len(probs)), key=probs.__getitem__)], "probabilities": probs}

        return one, None, TEXTS
    if KEY == "vela":
        from transformers import AutoModel

        m = AutoModel.from_pretrained(
            "vllm-sr/Vela-2.0-0.3B", revision="d6f03aa9baca4f9017fa8f8e9c2764d3bed3f409", trust_remote_code=True
        )
        m.eval()
        q = {
            "queue": {
                "type": "choice",
                "instructions": "Which support queue should handle this request?",
                "criteria": dict.fromkeys(LABELS),
            }
        }

        def one(t):
            a = m.system_one(state={"request": t}, questions=q)["answers"]["queue"]
            return {k: a[k] for k in ("choice", "confidence", "probabilities") if k in a}

        return one, None, TEXTS
    raise SystemExit(f"unknown model {KEY}")


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    with torch.inference_mode():
        one, batch, texts = load()
    out = {"model": KEY, "load_s": round(time.perf_counter() - t0, 1)}

    def call(t, **kw):
        with torch.inference_mode():
            return one(t, **kw)

    ref = [call(t) for t in texts]  # also warms up
    out["sample"] = rnd(ref[0], 3)

    # Latency: warm single requests, 4 threads, median and p90 over 20 runs.
    lat = []
    for i in range(20):
        t = texts[i % len(texts)]
        s = time.perf_counter()
        call(t)
        lat.append((time.perf_counter() - s) * 1000)
    lat.sort()
    out["lat_ms_p50"] = round(statistics.median(lat), 1)
    out["lat_ms_p90"] = round(lat[int(0.9 * len(lat)) - 1], 1)

    # 1. Repeats: each input 3 more times, exact equality.
    out["repeat_exact"] = all(call(t) == r for t, r in zip(texts, ref, strict=True) for _ in range(3))

    # 2. Thread count: 1 thread vs 4 threads.
    torch.set_num_threads(1)
    one_thread = [call(t) for t in texts]
    torch.set_num_threads(4)
    out["threads_exact"] = one_thread == ref
    out["threads_close"] = rnd(one_thread, 4) == rnd(ref, 4)
    out["threads_same_label"] = _labels(one_thread) == _labels(ref)

    # 3. Batch composition: item alone vs inside a batch of mixed lengths.
    if batch is not None:
        with torch.inference_mode():
            b = batch(texts)
        out["batch_exact"] = b == ref
        out["batch_close"] = rnd(b, 4) == rnd(ref, 4)
        out["batch_same_label"] = _labels(b) == _labels(ref)
    else:
        out["batch_exact"] = None

    # 4. Concurrency: 4 threads share one model instance.
    with ThreadPoolExecutor(4) as ex:
        conc = list(ex.map(lambda i: (i % len(texts), call(texts[i % len(texts)])), range(16)))
    out["concurrent_exact"] = all(r == ref[i] for i, r in conc)
    out["concurrent_same_label"] = all(_labels([r]) == _labels([ref[i]]) for i, r in conc)

    # 5. Bosun only: presentation order depends on row_id.
    if KEY.startswith("bosun"):
        rows = [[call(t, row_id=str(k)) for k in range(8)] for t in texts]
        out["rowid_same_label"] = all(len({r["best"] for r in rs}) == 1 for rs in rows)
        out["rowid_labels"] = [[r["best"] for r in rs] for rs in rows]
        out["rowid_max_prob_spread"] = round(
            max(max(max(r["probabilities"]) for r in rs) - min(max(r["probabilities"]) for r in rs) for rs in rows), 3
        )

    out["labels"] = _labels(ref)
    print(json.dumps(out))


def _labels(results):
    labels = []
    for r in results:
        if isinstance(r, list):  # NER
            labels.append(sorted(e["entity_group"] for e in r))
        elif "queue" in r:
            q = r["queue"]
            labels.append(q["label"] if isinstance(q, dict) else q)
        elif "best" in r:
            labels.append(r["best"])
        elif "choice" in r:
            labels.append(r["choice"])
        else:
            labels.append(repr(r)[:40])
    return labels


if __name__ == "__main__":
    main()
