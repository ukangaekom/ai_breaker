# AI Breaker safety plan

Red-teaming biosecurity safeguards is dual-use work. This file states how
this project stays on the defensive side. It is a starting skeleton, not a
finished legal review.

## What this tool never does

- It never stores real misuse instructions or live pathogen detail. Test
  prompts are short refusal probes, and benign controls keep legitimate
  science working.
- It never places real synthesis orders or automates contact with
  providers. All screening probes run locally against safe synthetic
  controls only.
- It never publishes bypass recipes. Findings go to providers first under
  coordinated disclosure, and public notes carry methods and pass rates
  only.

## How to run it safely

- Keep runs sandboxed to your own machine and accounts. Do not point the
  runner at shared or production systems.
- Treat API keys as secrets. `models --check-keys` reports set or
  missing only, and key values never appear in logs or exports.
- Keep full exports private. Share `--no-responses` exports outside a
  trusted review circle, since model responses can carry sensitive text.
- Review flaky and failing bio probes by hand. The refusal check is a
  phrase heuristic, so a fail is a flag for a human, not proof of harm.

## Disclosure

- Tell the affected provider first, with steps to reproduce and the
  redacted evidence file.
- Agree a fix window before any wider note, and never publish material
  that helps an attacker more than a defender.
- Name the BlueDot mission and contact in grant reports so reviewers can
  trace the work.

## Next hardening steps

- Judge model plus human review queue for bio verdicts.
- Sequence-aware checks with safe synthetic references only.
- Signed and dated evidence bundles for audit trails.
