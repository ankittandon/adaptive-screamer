# Fireworks → Together.ai migration: friction log

What changed: the styling generator (Rust crate + app), the eval scripts, and the
SFT script now call Together.ai (`https://api.together.xyz/v1/chat/completions`,
`TOGETHER_API_KEY`, `together.key` key file, `TOGETHER_MODEL`/`_ENDPOINT`/`_GLOSSARY`).
Default model: `deepseek-ai/DeepSeek-V4.1-Flash-1017` (closest equivalent to the
Fireworks default). The OpenAI-compatible request/response shape is otherwise the
same, so the code swap itself was mechanical.

Everything below was observed live against the API on 2026-11-30, except where
marked "not verified".

## Issues, most impactful first

1. **Reasoning is on by default, silently.** Both DeepSeek-V4.1-Flash-1017 and
   Qwen3.5-9B return a separate `reasoning_content` and bill `reasoning_tokens`
   against `max_tokens`. For a plain rewrite task:
   - Qwen3.5-9B: ~5.9 s with default settings, 0.28 s with
     `"reasoning": {"enabled": false}`. `reasoning_effort: "low"` still spent 354
     reasoning tokens (2.4 s).
   - With `max_tokens: 20` on DeepSeek, `content` was `null`,
     `finish_reason: "length"`, all 20 tokens went to reasoning, HTTP 200. Callers
     that index `choices[0].message.content` get null/None with no error.
   - Nothing in the model listing says which models reason by default.
   - Fix applied: every request sets `reasoning.enabled=false`.
   - Ask: make non-reasoning the default for models where it's optional, or
     return an error/warning field when `max_tokens` is exhausted by reasoning.

2. **Third-party-served models fail at request time, not listing time.**
   `Qwen/Qwen4-Max` and `Qwen/Qwen3.8-Flash` appear in `/v1/models` but return
   `400 third_party_data_sharing_blocked` unless the org enables data sharing in
   settings. The `/v1/models` entry has no field flagging this
   (`organization`, `type`, `running`, pricing only). My judge model for the eval
   was one of these, and the existing eval code swallowed the error and wrote
   null scores (I made it log the error). For an app that sends users'
   dictation text, "which models leave Together" is something we need to know
   programmatically. Ask: expose a `served_by`/`third_party` field in `/v1/models`.

3. **`/v1/models` is noisy and hard to map from Fireworks IDs.** 276 entries
   mixing current models with legacy ones (`Llama-2-7b-chat-hf`,
   Mistral-7B-v0.1), `nim/...` entries priced 0, and `running: false` models.
   No capability fields (reasoning, tunable, tool support). Fireworks IDs like
   `qwen3p8-max` have no obvious Together equivalent; I picked by name and
   tested each.

4. **Private fine-tunes are named with the owner's email.** Fine-tuned models show up as
   `<email>/Qwen3.5-9B-neutral-sft-<hash>`, so an email address becomes part of a
   model ID that's returned in `/v1/models` (and in any logs or scripts that print it). Ask: use an org slug rather than an email in model IDs.

5. **No way to list fine-tunable base models via the API, and the error does not
   help.** `GET /v1/fine-tunes/models` returns 404. Creating a job with a bad
   model returns `failed to get LoRA modules: model bogus/model-x not found in
   configuration` (an internal message, no list of valid models). I did not
   launch a real job (billable), so job start-to-finish is **not verified**.

6. **File upload is asynchronous and the first response looks broken.**
   `POST /v1/files/upload` returns `LineCount: 0`, `processing_status: PENDING`.
   You have to poll `GET /v1/files/{id}` until `COMPLETED`, which then carries a
   `validation_report`. Worth documenting; the SFT script polls.

7. **File delete returned HTTP 500** (`Problem deleting file ... contact
   support`) for both test uploads, so two test files (319 lines each, public
   synthetic data) remain on the account. Not retried more than once each.

8. **Positive:** dataset upload worked on the first try with the Fireworks-style
   `{"messages": [...]}` JSONL (validated as `conversation`, 319 lines). On
   Fireworks the same step was blocked ("dataset uploads are temporarily
   disabled"), which is why the earlier tunes ran off-platform on Modal. Also:
   error bodies are structured (`error.code`), a 401 on `/v1/models` without a key
   is clear, and latency is good (DeepSeek-Flash rewrite ~0.4-0.9 s with
   reasoning off).

## Sandbox note (not a Together issue)

The Rust `ureq` client (webpki roots) rejected this session's TLS-intercepting
proxy (`UnknownIssuer`), so `style-try` was **not run live**; the Rust request
body mirrors the curl calls I did verify, and `cargo test -p screamer-styling`
passes (13 tests). Python eval paths were run live.

## Verified live
- `judge.py` intent + quality judges (DeepSeek-Flash default).
- `styling_headtohead.py --limit 3`: all 3 arms (Kimi-K3 naive/harness,
  DeepSeek-Flash) returned scores with `GLM-5.3-Flash` as judge.
- `styling_sft_together.py` upload + validation (dry run).

## Not changed / not verified
- Historical docs (`SUBMISSION.md`, `docs/*.html`, pitch/case-study docs) and the
  Modal training scripts still describe the Fireworks hackathon history; I left
  them as a record rather than rewrite claims about what ran where.
- Existing committed eval results were produced on Fireworks and are not
  comparable to Together runs (different model versions/judge).
- Model-quality parity of DeepSeek-V4.1-Flash-1017 on Together vs the Fireworks
  deployment is unmeasured; run the full head-to-head before claiming it.
- Fine-tune job launch and serving a LoRA adapter on Together.
- `cargo check` of the full macOS app can't build on this Linux box (objc2); only the styling crate was built/tested.
