"""Record the memory, forgetting, isolation, private-mode and context demos.

Uses the real local model and embedding model; writes results/demo.json.
"""
import hashlib
import json
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from chatbot import INPUT_BUDGET, ChatBot, ChatStore, connect
from embedder import Embedder
from llm import OllamaLLM, RecordingLLM

HERE = Path(__file__).parent
# A made-up brand: the model cannot produce it unless it was in the prompt.
BRAND = "Northwind"
QUESTION = "Which milk should the barista use in my coffee?"
TABLES = ("memories", "memory_vectors", "messages", "message_memories")


def state(db, path):
    return {"rows": {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES},
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    llm, embedder = RecordingLLM(OllamaLLM()), Embedder()
    if embedder.encode(["warm up"]) is None:
        raise SystemExit(f"Embedding model unavailable ({embedder.error}); set EMBEDDING_MODEL.")
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "model": llm.model,
              "embedding_model": "all-MiniLM-L6-v2", "transcript": []}

    def turn(bot, user, session, message, private=False):
        result = bot.send(user, session, message, private)
        if result["type"] == "error":
            raise SystemExit("Model call failed; the recorded checks would be meaningless.")
        entry = {"user": user, "session": session, "message": message, "private": private}
        if result["type"] == "chat":
            entry["prompt_contains_preference"] = BRAND.lower() in llm.last_prompt.lower()
        entry.update({k: result[k] for k in (
            "type", "reply", "retrieval", "memory_ids", "history_messages",
            "estimated_input_tokens", "input_tokens") if k in result})
        report["transcript"].append(entry)
        print(f"[{user}/{session}{' private' if private else ''}] {message}\n  -> {result['reply']}")
        return result

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "chat.db"
        with closing(connect(path)) as db:
            bot = ChatBot(ChatStore(db, embedder), llm)
            turn(bot, "alice", "monday", "remember that I only drink Northwind oat milk in my coffee")
            turn(bot, "alice", "monday", "remember that my dog is called Biscuit")
        with closing(connect(path)) as db:  # later session, new process state
            bot = ChatBot(ChatStore(db, embedder), llm)
            used = turn(bot, "alice", "tuesday", QUESTION)
            other = turn(bot, "bob", "tuesday", QUESTION)
            leaked_to_bob = BRAND.lower() in llm.last_prompt.lower()
            turn(bot, "alice", "tuesday", "forget about the oat milk in my coffee")
            after_same = turn(bot, "alice", "tuesday", QUESTION)
            after_new = turn(bot, "alice", "wednesday", QUESTION)
            left_in_prompt = BRAND.lower() in llm.last_prompt.lower()

            before = state(db, path)
            turn(bot, "alice", "secret", "I am planning a surprise party on Friday.", private=True)
            turn(bot, "alice", "secret", "What day did I just say?", private=True)
            turn(bot, "alice", "secret", "remember that the party is Friday", private=True)
            after = state(db, path)
            raw = path.read_bytes()

            report["checks"] = {
                "preference_used_in_later_session": BRAND.lower() in used["reply"].lower(),
                "other_user_got_no_memory": other["memory_ids"] == [] and not leaked_to_bob
                and BRAND.lower() not in other["reply"].lower(),
                "not_used_after_forget_same_session": BRAND.lower() not in after_same["reply"].lower(),
                "not_used_after_forget_new_session": BRAND.lower() not in after_new["reply"].lower(),
                "preference_not_sent_to_model_after_forget": not left_in_prompt,
                "forgotten_text_absent_from_database_file": BRAND.encode() not in raw,
                "private_mode_left_database_unchanged": before == after,
                "private_text_absent_from_database_file": b"surprise party" not in raw,
            }
            report["private_mode_database"] = {"before": before, "after": after}

            # Context window: 80 synthetic long turns, then one real request.
            for index in range(80):
                bot.store.add_turn("carol", "long", f"Note {index}: " + "the meeting agenda item " * 12,
                                   "Noted. " + "I have read that item. " * 8, [])
            last = turn(bot, "carol", "long", "Reply with a one-line greeting.")
            report["context_window"] = {
                "stored_history_messages": 160,
                "sent_history_messages": last["history_messages"],
                "dropped_messages": last["dropped_messages"],
                "input_budget_tokens": INPUT_BUDGET,
                "estimated_input_tokens": last["estimated_input_tokens"],
                "measured_input_tokens": last.get("input_tokens"), "num_ctx": llm.num_ctx}

    out = HERE / "results" / "demo.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"checks": report["checks"], "context_window": report["context_window"]}, indent=2))


if __name__ == "__main__":
    main()
