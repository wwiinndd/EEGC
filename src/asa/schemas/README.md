# ASA JSON schemas (R68)

Standalone draft-07 subset schemas validated by `asa.core.schema`:

- `task_card.schema.json` — Supervisor task card (required fields + unit/hypothesis kinds);
- `preprocessing.schema.json` — preprocessing spec (typed filter/window/unit-mapping fields).

Basic validation runs in `asa.agents.roles.validate_proposal`; extra descriptive
fields are allowed (`additionalProperties: true`) so agents are not over-constrained.
