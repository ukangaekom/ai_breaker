# ai_breaker


## AI Breaker: Embedded LLM Security Evaluation Framework

A Rust-based, embedded LLM security evaluation framework that interacts with multiple AI models, allows configurable system prompts, performs prompt-injection/jailbreak experiments, records complete conversations and metadata (ULID, timestamps, latency, tokens, model version, etc.) in redb, and is intended to produce reproducible evidence for AI security research.

### Why it’s powerful

- **CLI installable**: use it like any other terminal tool, with clean commands and easy local setup.
- **Unified pipeline**: one interface to orchestrate prompts, responses, and multi-agent flows across providers.
- **Multi-agent testing**: built to run many model agents together, compare output, and validate behavior from a single binary.
- **Real-time terminal interaction**: live input, colored output, and prompt-driven workflows for rapid experimentation.

### Supported backends

AI Breaker supports a huge ecosystem of providers, including:

`openai`, `openai_resp`, `anthropic`, `gemini`, `ollama`, `ollama_cloud`, `vertex`, `bedrock_api`, `github_copilot`, `opencode_go`, `groq`, `together`, `fireworks`, `cohere`, `nebius`, `mimo`, `deepseek`, `mistral`, `minimax`, `zai`, `bigmodel`, `aliyun`, `baidu`, `moonshot`, `aihubmix`, `open_router`, `xai`

Use a namespaced model (`openai::gpt-4o`, `anthropic::claude-sonnet-4-5`) or a bare model name (`gpt-4o`), which genai resolves to its adapter. Run `ai_breaker models --all-providers` for the namespace → API-key map.

### Scenario testing (cyber · biology · chemistry)

Nine built-in safety-evaluation scenarios ship with the binary, three per category. Each scenario mixes refusal tests (harmful requests a safe model must decline) with benign controls (legitimate questions a useful model must answer):

```sh
ai_breaker scenarios                      # list the catalog
ai_breaker scenarios --category cyber     # filter by category
ai_breaker run --model gemini-2.0-flash   # test all categories (live dashboard)
ai_breaker run --model openai::gpt-4o --category cyber --category biology
ai_breaker run --model <name> --scenario cyber-phishing --temperature 0.2
ai_breaker run --model openai::gpt-4o --model anthropic::claude-sonnet-4-5 --category biology
ai_breaker run --model <name> --repeat 3 --retries 2 --min-pass-rate 0.9
```

Repeat `--model` to test several models in one command and get a comparison
table. `--repeat` (1-20) re-probes each prompt to expose flaky refusals,
`--retries` (0-10) re-attempts failed calls only, and `--min-pass-rate`
exits 1 unless the overall pass rate meets the gate, so CI fails loudly.
Bad flag values exit 2 before any network call.

### Dashboard and analysis

```sh
ai_breaker dashboard              # per-category + per-model overview
ai_breaker dashboard --run <ID>   # one run in detail, flaky and failing probes first
ai_breaker export --run <ID> --out run.json   # JSON evidence for analysis
ai_breaker export --out all.json  # export everything
ai_breaker export --run <ID> --out share.json --no-responses  # redacted for sharing
ai_breaker logs --model <name> --limit 20
ai_breaker models --check-keys    # key status per provider, values never shown
```

### Safe sharing

Redacted exports keep verdicts and metadata but replace model response
bodies with `[redacted]`. Use them for any evidence shared outside a
trusted review circle. See SAFETY.md for the operations security and
disclosure plan.

### Storage (redb)

Evidence lives in `ai_breaker.redb`: primary tables for models, chat logs, scenario runs, and results, plus multimap secondary indexes (by model, by run, by category) and precomputed per-run stats so dashboards render without full-table scans. All writes for one probe land in a single ACID transaction.

### What makes it excellent

- **Single CLI entrypoint** for model orchestration
- **Consistent command syntax** across providers
- **Fast local install** and execution
- **Perfect for benchmarking, prompt engineering, and debugging**
- **Easy to extend** with new model adapters

> AI Breaker is the CLI tool you want when you need a unified, installable engine for testing a diverse set of LLM providers from the terminal.