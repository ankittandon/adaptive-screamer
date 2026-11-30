# Fine-tuning the styling model

Turn your stored dictation traces into a Together.ai supervised fine-tuning (SFT)
dataset, then run the training job. The goal is to teach the styling model
`raw transcript → the final text you actually kept`.

## 1. Export the dataset

```bash
cargo run -p screamer-styling --bin finetune-export -- \
  "$HOME/Library/Application Support/Screamer/telemetry" > sft.jsonl
```

Each line is one example in Together.ai's chat SFT format:

```json
{"messages":[{"role":"system","content":"<styling prompt>"},{"role":"user","content":"<raw transcript>"},{"role":"assistant","content":"<final settled text>"}]}
```

The system message is the current `SYSTEM_PROMPT` from `screamer-styling`, so
training matches inference. Only the assistant turn should be trained (verify Together's loss masking for
your chosen method; not verified here). The exporter:

- keeps only labeled rows (you corrected or the implicit watcher captured a final),
- drops rows whose correction rewrote more than `--max-edit-ratio` of the words
  (default 0.8 — likely a bad label),
- skips empty transcripts and de-duplicates identical `(raw, final)` pairs.

Flags: `--no-system-prompt` (train prompt-free, to shrink the inference prompt),
`--max-edit-ratio F`. The written/skipped counts print to stderr; Together.ai SFT
needs at least 3 examples.

## 2. Upload the dataset to Together.ai and launch the job

Together has no CLI step here; `evals/styling_sft_together.py` uses the REST API.
The export format above is accepted unchanged (the upload is validated as
`conversation` format). Check the key is available:

```bash
export TOGETHER_API_KEY="$(cat "$HOME/Library/Application Support/Screamer/together.key")"
```

Upload and validate (free):

```bash
cd evals && python styling_sft_together.py
```

Launch the fine-tune (billed; creates a model on your account):

```bash
python styling_sft_together.py --launch --model Qwen/Qwen3.5-9B
```

Together's error for an unsupported base model does not list the supported ones
(see `docs/together-migration-notes.md`), so check the fine-tuning docs for
tunable models. Monitor the job in the Together dashboard, then point
`TOGETHER_MODEL` at the resulting model to use it in the app.

## Notes and next steps

- **Thin data.** With a few dozen labeled rows this validates the pipeline more
  than it produces a strong model. It becomes useful as traces accumulate.
- **Identity-heavy signal.** Many labels (especially implicit captures) have a
  final that nearly equals the raw transcript, so a plain SFT run leans toward
  "copy." A useful refinement is to weight toward rows where the final
  meaningfully differs from the raw, or to filter on the intent/quality judge
  scores (see `evals/`).
- **DPO later.** Preference tuning (chosen = your final text, rejected = the
  first styled paste where they differ) is the natural next step once Together.ai's
  preference line format is confirmed.
