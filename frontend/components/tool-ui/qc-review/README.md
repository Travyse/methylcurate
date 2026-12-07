# QC Review

Implementation for the "qc-review" Tool UI surface.

Renders the HITL review card for quality control parameters. Each row shows a
typed numeric field (label, description, allowed range) pre-filled with the
default from the QC configuration (qc_config.yml or built-in defaults). Inputs
are type-enforced in the field itself: values must parse as numbers and stay
within [min, max] before the submit action is enabled. Submitting unchanged
values accepts the defaults.

## Files

- public exports: components/tool-ui/qc-review/index.tsx
- serializable schema + parse helpers: components/tool-ui/qc-review/schema.ts

## Companion assets

- Docs page: no dedicated docs page yet
- Preset payload: no dedicated preset yet

## Quick check

Run this after edits:

pnpm test
