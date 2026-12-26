import json
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from local_model import complete
from memory_bot import Memory, ask


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.m = Memory(self.db)

    def test_scope_isolation_and_lookup(self):
        a = self.m.remember("alice", "Favorite coffee: oat latte")
        b = self.m.remember("bob", "Favorite coffee: espresso")
        self.assertEqual(ask(self.m, "alice", "favorite coffee")["memory_ids"], [a])
        result = ask(self.m, "bob", "favorite coffee")
        self.assertEqual(result["memory_ids"], [b])
        self.assertNotIn("latte", result["answer"])

    def test_retrieval_rank_overlap_then_newest(self):
        older = self.m.remember("alice", "Coffee oat")
        newer = self.m.remember("alice", "Coffee oat")
        low = self.m.remember("alice", "Coffee")
        self.assertEqual(self.m.retrieve("alice", "oat coffee")[0], [newer, older, low])
        self.assertEqual(self.m.retrieve("alice", "oat coffee", top_k=1)[0], [newer])

    def test_unmatched_returns_no_evidence(self):
        self.m.remember("alice", "I like coffee.")
        result = ask(self.m, "alice", "what is my favorite fruit?")
        self.assertEqual(result["memory_ids"], [])
        self.assertIn("No matching", result["answer"])

    def test_context_exact_bound_including_serialization(self):
        first = self.m.remember("alice", "coffee " + "x" * 100)
        second = self.m.remember("alice", 'coffee "oat"\nlatte')
        ids, context = self.m.retrieve("alice", "coffee", budget=60)
        self.assertEqual(ids, [second])
        self.assertLessEqual(len(context), 60)
        self.assertEqual(json.loads(context)["text"], 'coffee "oat"\nlatte')
        self.assertEqual(ask(self.m, "alice", "coffee", budget=60)["context_chars"], len(context))
        self.assertNotIn(first, ids)
        self.assertEqual(self.m.retrieve("alice", "coffee", budget=0), ([], ""))

    def test_context_skips_oversized_ranked_entry(self):
        small = self.m.remember("alice", "coffee")
        self.m.remember("alice", "coffee oat " + "x" * 100)
        self.assertEqual(self.m.retrieve("alice", "coffee oat", budget=45)[0], [small])

    def test_forget_and_clear_scoped(self):
        a = self.m.remember("alice", "Favorite tea")
        self.m.remember("alice", "Other tea")
        b = self.m.remember("bob", "Favorite tea")
        self.assertFalse(self.m.forget("bob", a))
        self.assertTrue(self.m.forget("alice", a))
        self.assertFalse(self.m.forget("alice", a))
        self.assertNotIn(a, ask(self.m, "alice", "tea")["memory_ids"])
        self.assertEqual(self.m.clear("alice"), 1)
        self.assertEqual(self.m.list("alice"), [])
        self.assertEqual(self.m.list("bob"), [(b, "Favorite tea")])

    def test_reopen_persists_and_deletion_remains(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            path = Path(temp) / "memory.db"
            with closing(sqlite3.connect(path)) as db:
                m = Memory(db)
                a = m.remember("alice", "Favorite tea")
                b = m.remember("alice", "Favorite coffee")
                m.forget("alice", a)
            with closing(sqlite3.connect(path)) as db:
                m = Memory(db)
                self.assertEqual(m.list("alice"), [(b, "Favorite coffee")])
                self.assertEqual(ask(m, "alice", "tea")["memory_ids"], [])

    def test_ask_never_auto_stores(self):
        ask(self.m, "alice", "Please remember my tea")
        self.assertEqual(self.m.list("alice"), [])

    def test_private_bypasses_memory_and_model(self):
        memory, model = Mock(), Mock()
        result = ask(memory, "alice", "coffee", private=True, model=model)
        self.assertEqual(result["mode"], "private")
        self.assertEqual(result["context_chars"], 0)
        self.assertEqual(memory.mock_calls, [])
        model.assert_not_called()

    def test_private_cli_does_not_create_db(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            path = Path(temp) / "missing.db"
            proc = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("memory_bot.py")),
                                   "--db", str(path), "--scope", "alice", "ask", "coffee", "--private"],
                                  capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(proc.stdout)["mode"], "private")
            self.assertFalse(path.exists())

    def test_model_receives_only_selected_scope_bounded_context(self):
        a = self.m.remember("alice", "coffee oat")
        self.m.remember("bob", "coffee secret espresso")
        model = Mock(return_value="fixture reply")
        result = ask(self.m, "alice", "coffee", budget=40, model=model)
        self.assertEqual(result["mode"], "local_model")
        self.assertEqual(result["memory_ids"], [a])
        self.assertLessEqual(result["context_chars"], 40)
        prompt = model.call_args.args[0][1]["content"]
        self.assertIn("coffee oat", prompt)
        self.assertNotIn("espresso", prompt)
        self.assertEqual(len(self.m.list("alice")), 1)

    def test_model_failure_falls_back(self):
        a = self.m.remember("alice", "coffee oat")
        result = ask(self.m, "alice", "coffee", model=Mock(side_effect=TimeoutError))
        self.assertEqual(result["mode"], "offline")
        self.assertEqual(result["memory_ids"], [a])
        self.assertIn("TimeoutError", result["warning"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.m.remember(" ", "coffee")
        with self.assertRaises(ValueError):
            self.m.remember("alice", "x" * 1001)
        with self.assertRaises(ValueError):
            ask(self.m, "alice", "x" * 1001)
        with self.assertRaises(ValueError):
            ask(self.m, "alice", "coffee", top_k=11)
        with self.assertRaises(ValueError):
            ask(self.m, "alice", "coffee", budget=-1)


class TransportTests(unittest.TestCase):
    def test_public_endpoint_rejected(self):
        with patch("local_model.build_opener") as opener:
            with self.assertRaises(ValueError):
                complete("http://example.com/v1/chat/completions", "local", [])
        opener.assert_not_called()

    def test_mock_response_contract_and_json_request(self):
        response = Mock()
        response.read.return_value = b'{"choices":[{"message":{"content":"fixture reply"}}]}'
        with patch("local_model.build_opener") as opener:
            opener.return_value.open.return_value.__enter__.return_value = response
            self.assertEqual(complete("http://127.0.0.1:1234/v1/chat/completions", "local",
                                      [{"role": "user", "content": "question"}]), "fixture reply")
        req = opener.return_value.open.call_args.args[0]
        self.assertEqual(json.loads(req.data)["messages"][0]["content"], "question")


if __name__ == "__main__":
    unittest.main()
