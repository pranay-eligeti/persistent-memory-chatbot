"""Measure retrieval (embedding vs word overlap) and end-to-end memory behaviour.

Writes results/eval.json. The cases are small and handwritten.
"""
import json
import statistics
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from chatbot import MIN_SIMILARITY, TOP_K, ChatBot, ChatStore, connect
from embedder import Embedder
from llm import OllamaLLM, RecordingLLM

HERE = Path(__file__).parent


def retrieval(cases, embedder):
    with closing(connect(":memory:")) as db:
        store = ChatStore(db, embedder)
        keys = {store.remember("u", text): key for key, text in cases["memories"].items()}
        rows = []
        for query, expected in cases["queries"]:
            found, method = store.search("u", query)
            rows.append({"query": query, "expected": expected, "method": method,
                         "returned": [keys[mid] for mid, _, _ in found]})
    answerable = [r for r in rows if r["expected"]]
    unrelated = [r for r in rows if not r["expected"]]
    return {"hit_at_1": sum(r["returned"][:1] == [r["expected"]] for r in answerable),
            "hit_at_3": sum(r["expected"] in r["returned"] for r in answerable),
            "answerable_queries": len(answerable),
            "unrelated_queries_returning_nothing": sum(not r["returned"] for r in unrelated),
            "unrelated_queries": len(unrelated),
            "mean_memories_returned": round(statistics.mean(len(r["returned"]) for r in rows), 2),
            "rows": rows}


def conversations(cases, embedder, llm):
    rows = []
    for case in cases:
        with closing(connect(":memory:")) as db:
            bot = ChatBot(ChatStore(db, embedder), llm)
            saved = bot.send("u", "save", "remember that " + case["fact"])["saved_id"]
            used = bot.send("u", "later", case["question"])
            in_prompt = case["keyword"].lower() in llm.last_prompt.lower()
            bot.send("u", "later", f"forget {saved}")
            after = bot.send("u", "later", case["question"])
            left_in_prompt = case["keyword"].lower() in llm.last_prompt.lower()
        if "error" in (used["type"], after["type"]):
            raise SystemExit("Model call failed; results would be meaningless. Rerun.")
        keyword = case["keyword"].lower()
        rows.append({**case, "reply_before_forget": used["reply"], "retrieved": saved in used["memory_ids"],
                     "used": keyword in used["reply"].lower(), "reply_after_forget": after["reply"],
                     "absent_after_forget": keyword not in after["reply"].lower(),
                     "in_prompt_before_forget": in_prompt, "in_prompt_after_forget": left_in_prompt,
                     "latency_ms": [used.get("latency_ms"), after.get("latency_ms")]})
    latencies = [v for r in rows for v in r["latency_ms"] if v is not None]
    return {"cases": len(rows), "memory_retrieved": sum(r["retrieved"] for r in rows),
            "fact_used_in_new_session": sum(r["used"] for r in rows),
            "fact_absent_after_forget": sum(r["absent_after_forget"] for r in rows),
            "fact_sent_to_model_before_forget": sum(r["in_prompt_before_forget"] for r in rows),
            "fact_sent_to_model_after_forget": sum(r["in_prompt_after_forget"] for r in rows),
            "model_calls": len(latencies),
            "latency_ms_median": round(statistics.median(latencies), 1),
            "latency_ms_max": max(latencies), "rows": rows}


def main():
    cases = json.loads((HERE / "eval_cases.json").read_text(encoding="utf-8"))
    embedder, llm = Embedder(), RecordingLLM(OllamaLLM())
    if embedder.encode(["warm up"]) is None:
        raise SystemExit(f"Embedding model unavailable ({embedder.error}); set EMBEDDING_MODEL.")
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "model": llm.model,
              "embedding_model": "all-MiniLM-L6-v2",
              "settings": {"min_similarity": MIN_SIMILARITY, "top_k": TOP_K, "num_ctx": llm.num_ctx},
              "note": "Run under the shared inference lock; the machine was also running other work.",
              "retrieval": {"embedding": retrieval(cases, embedder),
                            "lexical": retrieval(cases, None)},
              "conversations": conversations(cases["conversations"], embedder, llm)}
    out = HERE / "results" / "eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, block in report["retrieval"].items():
        print(name, {k: v for k, v in block.items() if k != "rows"})
    print({k: v for k, v in report["conversations"].items() if k != "rows"})


if __name__ == "__main__":
    main()
