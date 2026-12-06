# Harmonization Review

Implementation for the "harmonization-review" Tool UI surface.

Renders the HITL review card for proposed metadata harmonizations. Each row
shows the native field/value, the interpreted concept, the proposed
standardized term with its ontology ID, whether the proposal is an ontology
match or LLM fallback, and the reasoning. Every row defaults to approved; the
user can override individual rows with an OLS candidate term or a custom
term, then submit the whole review.

## Files

- public exports: components/tool-ui/harmonization-review/index.tsx
- serializable schema + parse helpers: components/tool-ui/harmonization-review/schema.ts

## Companion assets

- Docs page: no dedicated docs page yet
- Preset payload: no dedicated preset yet

## Quick check

Run this after edits:

pnpm test
