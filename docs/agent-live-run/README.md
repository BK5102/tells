# The first live agent run (2026-11-22)

Kept as evidence, unedited, from `artifacts/` (which git ignores):
- `agent_report.md`: the draft report. Its numbers were inserted by code from the run files; the model wrote only the narrative.
- `agent_live_cassette.json`: the recorded conversation. Replay it for free, with no API key:

```
uv run tells agent "On the TabFormer sample, does adding TTM help the bank-style model at the headline budget?" --cassette docs/agent-live-run/agent_live_cassette.json
```

Validation period only; the run is `20261122T025016Z_tabformer_valid_701e5f22_8b098a`. The Critic rejected the draft (see `docs/decisions.md`, the 2026-11-22 entry), so no sentence of it is a result.
