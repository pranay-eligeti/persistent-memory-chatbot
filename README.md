# Persistent memory chatbot

Explicitly opt in to saving useful facts, retrieve relevant scoped memories under a bounded context budget, inspect and delete records, or ask in private mode without reading/writing memory or calling the model. Offline output is a transparent excerpt, not generated conversation. Optional local LLM receives only selected memory.

```mermaid
flowchart LR
 Remember --> SQLite[Scoped SQLite memories]
 Ask --> Rank[Relevance ranking]
 SQLite --> Rank
 Rank --> Bound[Context budget]
 Bound --> Answer[Offline excerpt or local LLM]
 Forget --> SQLite
 Private --> NoMemory[No memory or model]
```

## Run

```sh
python -B -m unittest discover -v
python memory_bot.py demo
python memory_bot.py --scope alice remember "My favorite coffee is espresso."
python memory_bot.py --scope alice ask "What coffee do I like?"
python memory_bot.py --scope alice list
python memory_bot.py --scope alice ask "What coffee do I like?" --private
```

Use `forget ID` or `clear --confirm` to remove memories for the chosen scope. Scope labels are logical isolation, not authentication. Do not store sensitive data; local database is not encrypted. To enable optional real generation, add `--endpoint http://127.0.0.1:11434/v1/chat/completions --model YOUR_INSTALLED_MODEL` before `ask`. Live model inference not verified; transport tested with mocks.

## Evidence and interview

15 tests passed on Windows Python 3.14.6; actual transcript in `EVIDENCE.txt`. 30-second demo: remember a preference, ask about it across reopen, compare another scope, shrink the character budget, then delete the fact. The demo exercises deterministic retrieval and scope isolation.

Cost: $0 external API fees offline; local compute not measured. Limitations: lexical relevance, a character budget rather than tokenizer-based count, local SQLite only, no production identity management, no real model test.
