"use client";

import { useCallback, useMemo, useState } from "react";
import type { Action } from "../shared/schema";
import { ActionButtons } from "../shared/action-buttons";
import {
  cn,
  Badge,
  Button,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  Input,
  Separator,
} from "./_adapter";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  ChevronDown,
  ClipboardCheck,
  PencilLine,
} from "lucide-react";
import type {
  HarmonizationReviewProps,
  HarmonizationReviewSubmission,
  OntologyCandidate,
  ReviewDecision,
  ReviewItem,
} from "./schema";

interface RowState {
  decision: "approve" | "override";
  candidateValue: string;
  overrideTerm: string;
  overrideOntologyId: string;
  notes: string;
}

const CUSTOM_CANDIDATE_VALUE = "__custom__";

function itemKey(item: ReviewItem): string {
  return `${item.accession_code}::${item.source_label}`;
}

const MATCH_BADGE_STYLES: Record<
  ReviewItem["match_type"],
  { label: string; className: string }
> = {
  ontology_match: {
    label: "Ontology match",
    className: "border-primary/20 bg-primary/10 text-primary",
  },
  llm_fallback: {
    label: "LLM fallback",
    className:
      "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400",
  },
  missing: {
    label: "Missing",
    className: "border-border bg-muted text-muted-foreground",
  },
};

function MatchBadge({ matchType }: { matchType: ReviewItem["match_type"] }) {
  const { label, className } = MATCH_BADGE_STYLES[matchType];
  return (
    <Badge variant="outline" className={cn("shrink-0", className)}>
      {matchType === "llm_fallback" && (
        <AlertTriangle className="size-3 shrink-0" aria-hidden />
      )}
      {label}
    </Badge>
  );
}

function OntologyIdBadge({ ontologyId }: { ontologyId: string }) {
  return (
    <Badge
      variant="outline"
      className="shrink-0 font-mono text-[11px] text-muted-foreground"
    >
      {ontologyId}
    </Badge>
  );
}

function candidateOntologyId(item: ReviewItem, label: string): string | null {
  const candidate = item.candidates.find(
    (c: OntologyCandidate) => c.label === label,
  );
  return candidate?.ontology_id ?? null;
}

function defaultRowState(item: ReviewItem): RowState {
  const firstCandidate = item.candidates[0]?.label;
  return {
    decision: "approve",
    candidateValue: firstCandidate ?? CUSTOM_CANDIDATE_VALUE,
    overrideTerm: "",
    overrideOntologyId: "",
    notes: "",
  };
}

function effectiveOverrideTerm(row: RowState): string {
  if (row.candidateValue !== CUSTOM_CANDIDATE_VALUE) {
    return row.candidateValue;
  }
  return row.overrideTerm.trim();
}

interface ReviewRowProps {
  item: ReviewItem;
  row: RowState;
  onRowChange: (next: RowState) => void;
}

function ReviewRow({ item, row, onRowChange }: ReviewRowProps) {
  const isOverride = row.decision === "override";
  const overrideTerm = isOverride ? effectiveOverrideTerm(row) : "";
  const overrideTermMissing = isOverride && overrideTerm === "";
  const fieldIdBase = `${item.accession_code}-${item.source_label}`.replace(
    /[^a-zA-Z0-9-]/g,
    "-",
  );

  const handleCandidateChange = (value: string) => {
    onRowChange({
      ...row,
      candidateValue: value,
      overrideOntologyId:
        value === CUSTOM_CANDIDATE_VALUE
          ? ""
          : (candidateOntologyId(item, value) ?? row.overrideOntologyId),
    });
  };

  return (
    <div
      className={cn(
        "flex w-full flex-col gap-2 py-3",
        isOverride && "bg-muted/30",
      )}
      data-slot="harmonization-review-row"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="font-medium text-muted-foreground text-xs tracking-wide">
            {item.field_name}
          </span>
          <div className="flex flex-wrap items-center gap-1.5 text-sm">
            <span
              className="max-w-55 truncate font-medium"
              title={item.source_label}
            >
              {item.source_label}
            </span>
            <ArrowRight
              className="size-3.5 shrink-0 text-muted-foreground"
              aria-hidden
            />
            <span
              className="max-w-55 truncate text-muted-foreground italic"
              title={item.interpreted_concept ?? undefined}
            >
              {item.interpreted_concept ?? "uninterpreted"}
            </span>
            <ArrowRight
              className="size-3.5 shrink-0 text-muted-foreground"
              aria-hidden
            />
            <span
              className="max-w-55 truncate font-medium text-primary"
              title={item.standardized_term}
            >
              {isOverride && overrideTerm
                ? overrideTerm
                : item.standardized_term}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <MatchBadge matchType={item.match_type} />
            {(isOverride && overrideTerm
              ? (candidateOntologyId(item, overrideTerm) ??
                (row.overrideOntologyId.trim() || null))
              : item.ontology_id) && (
              <OntologyIdBadge
                ontologyId={
                  (isOverride && overrideTerm
                    ? (candidateOntologyId(item, overrideTerm) ??
                      row.overrideOntologyId.trim())
                    : item.ontology_id) ?? ""
                }
              />
            )}
            {isOverride && (
              <Badge
                variant="outline"
                className="border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
              >
                <PencilLine className="size-3 shrink-0" aria-hidden />
                Overridden
              </Badge>
            )}
          </div>
          {item.reasoning && !isOverride && (
            <p
              className="line-clamp-2 text-muted-foreground text-xs"
              title={item.reasoning}
            >
              {item.reasoning}
            </p>
          )}
          {row.decision === "approve" && row.notes && !isOverride && (
            <p
              className="line-clamp-2 text-muted-foreground text-xs italic"
              title={row.notes}
            >
              Your note: {row.notes}
            </p>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          <Button
            type="button"
            size="sm"
            variant={row.decision === "approve" ? "default" : "ghost"}
            onClick={() =>
              onRowChange({ ...defaultRowState(item), notes: row.notes })
            }
            aria-pressed={row.decision === "approve"}
            className="h-8 gap-1 px-2.5"
          >
            <Check className="size-3.5" aria-hidden />
            Approve
          </Button>
          <Button
            type="button"
            size="sm"
            variant={isOverride ? "default" : "ghost"}
            onClick={() =>
              onRowChange(
                isOverride
                  ? { ...row, decision: "approve" }
                  : { ...row, decision: "override" },
              )
            }
            aria-pressed={isOverride}
            className="h-8 gap-1 px-2.5"
          >
            <PencilLine className="size-3.5" aria-hidden />
            Override
          </Button>
        </div>
      </div>

      {isOverride && (
        <div className="flex flex-col gap-2 rounded-xl border bg-card p-3">
          <div className="grid @sm/review-row:grid-cols-2 gap-2">
            <label className="flex flex-col gap-1 font-medium text-xs">
              Replacement term
              <select
                value={row.candidateValue}
                onChange={(e) => handleCandidateChange(e.target.value)}
                className="h-9 w-full min-w-0 rounded-md border border-input bg-transparent px-3 text-sm shadow-xs outline-none focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/50"
              >
                {item.candidates.map((candidate: OntologyCandidate) => (
                  <option key={candidate.label} value={candidate.label}>
                    {candidate.label}
                    {candidate.ontology_id ? ` (${candidate.ontology_id})` : ""}
                  </option>
                ))}
                <option value={CUSTOM_CANDIDATE_VALUE}>Custom term…</option>
              </select>
            </label>
            {row.candidateValue === CUSTOM_CANDIDATE_VALUE && (
              <label
                htmlFor={`${fieldIdBase}-custom-term`}
                className="flex flex-col gap-1 font-medium text-xs"
              >
                Custom standardized term
                <Input
                  id={`${fieldIdBase}-custom-term`}
                  value={row.overrideTerm}
                  placeholder="Type the corrected term"
                  onChange={(e) =>
                    onRowChange({ ...row, overrideTerm: e.target.value })
                  }
                  aria-invalid={overrideTermMissing}
                />
              </label>
            )}
            <label
              htmlFor={`${fieldIdBase}-ontology-id`}
              className="flex flex-col gap-1 font-medium text-xs"
            >
              Ontology ID (optional)
              <Input
                id={`${fieldIdBase}-ontology-id`}
                value={row.overrideOntologyId}
                placeholder="e.g. MONDO:0004976"
                onChange={(e) =>
                  onRowChange({ ...row, overrideOntologyId: e.target.value })
                }
              />
            </label>
            <label
              htmlFor={`${fieldIdBase}-notes`}
              className="flex flex-col gap-1 font-medium text-xs"
            >
              Notes (optional)
              <Input
                id={`${fieldIdBase}-notes`}
                value={row.notes}
                placeholder="Why you made this change"
                onChange={(e) => onRowChange({ ...row, notes: e.target.value })}
              />
            </label>
          </div>
          {overrideTermMissing && (
            <p className="text-destructive text-xs">
              A replacement term is required to override this mapping.
            </p>
          )}
        </div>
      )}
    </div>
  );
}

interface HarmonizationReviewReceiptProps {
  id: string;
  title: string;
  items: ReviewItem[];
  choice: HarmonizationReviewSubmission;
  className?: string;
}

function HarmonizationReviewReceipt({
  id,
  title,
  items,
  choice,
  className,
}: HarmonizationReviewReceiptProps) {
  const [open, setOpen] = useState(false);
  const decisionsBykey = new Map(
    choice.decisions.map((decision) => [
      `${decision.accession_code}::${decision.source_label}`,
      decision,
    ]),
  );
  const overriddenCount = choice.decisions.filter(
    (decision) => decision.decision === "override",
  ).length;

  return (
    <div
      className={cn(
        "flex w-full max-w-2xl flex-col",
        "text-foreground",
        "motion-safe:fade-in motion-safe:zoom-in-95 motion-safe:animate-in motion-safe:fill-mode-both motion-safe:blur-in-sm motion-safe:duration-300 motion-safe:ease-[cubic-bezier(0.16,1,0.3,1)]",
        className,
      )}
      data-slot="harmonization-review"
      data-tool-ui-id={id}
      data-receipt="true"
      role="status"
      aria-label="Harmonization review submitted"
    >
      <Collapsible open={open} onOpenChange={setOpen} className="w-full">
        <div className="flex w-full flex-col overflow-hidden rounded-2xl border bg-card/60 shadow-xs">
          <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-2 px-4 py-3 text-left hover:bg-muted/40">
            <ClipboardCheck
              className="size-4 shrink-0 text-primary"
              aria-hidden
            />
            <span className="shrink-0 font-medium text-sm">
              Review submitted — {items.length - overriddenCount} approved,{" "}
              {overriddenCount} overridden
            </span>
            <span className="min-w-0 flex-1 truncate text-muted-foreground text-xs">
              {title}
            </span>
            <ChevronDown
              className={cn(
                "size-4 shrink-0 text-muted-foreground transition-transform",
                open && "rotate-180",
              )}
              aria-hidden
            />
          </CollapsibleTrigger>
          <CollapsibleContent>
            <div className="flex flex-col px-4 pb-3">
              <Separator className="mb-2" />
              {items.map((item) => {
                const decision = decisionsBykey.get(itemKey(item));
                const isOverride = decision?.decision === "override";
                const finalTerm =
                  isOverride && decision?.override_term
                    ? decision.override_term
                    : item.standardized_term;
                const finalOntologyId =
                  (isOverride && decision?.override_ontology_id) ||
                  (isOverride
                    ? (candidateOntologyId(item, finalTerm) ?? item.ontology_id)
                    : item.ontology_id);
                return (
                  <div
                    key={itemKey(item)}
                    className="flex flex-wrap items-center gap-x-2 gap-y-0.5 py-1 text-sm"
                  >
                    <span
                      className="max-w-50 truncate"
                      title={item.source_label}
                    >
                      {item.source_label}
                    </span>
                    <ArrowRight
                      className="size-3 shrink-0 text-muted-foreground"
                      aria-hidden
                    />
                    <span
                      className="max-w-60 truncate font-medium text-primary"
                      title={finalTerm}
                    >
                      {finalTerm}
                    </span>
                    {finalOntologyId && (
                      <OntologyIdBadge ontologyId={finalOntologyId} />
                    )}
                    {isOverride && (
                      <Badge
                        variant="outline"
                        className="border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
                      >
                        Overridden
                      </Badge>
                    )}
                  </div>
                );
              })}
            </div>
          </CollapsibleContent>
        </div>
      </Collapsible>
    </div>
  );
}

function rowStateFromDecision(
  item: ReviewItem,
  decision: ReviewDecision | undefined,
): RowState {
  const base = defaultRowState(item);
  if (!decision || decision.decision !== "override") {
    return { ...base, notes: decision?.notes ?? "" };
  }
  const term = decision.override_term ?? "";
  const matchesCandidate = item.candidates.some(
    (candidate: OntologyCandidate) => candidate.label === term,
  );
  return {
    decision: "override",
    candidateValue: matchesCandidate ? term : CUSTOM_CANDIDATE_VALUE,
    overrideTerm: matchesCandidate ? "" : term,
    overrideOntologyId: decision.override_ontology_id ?? "",
    notes: decision.notes ?? "",
  };
}

export function HarmonizationReview({
  id,
  title,
  description,
  items,
  decisions,
  className,
  choice,
  onSubmit,
}: HarmonizationReviewProps) {
  const [rowStates, setRowStates] = useState<Record<string, RowState>>(() => {
    const prefilledByKey = new Map(
      (decisions ?? []).map((decision) => [
        `${decision.accession_code}::${decision.source_label}`,
        decision,
      ]),
    );
    const initial: Record<string, RowState> = {};
    for (const item of items) {
      initial[itemKey(item)] = rowStateFromDecision(
        item,
        prefilledByKey.get(itemKey(item)),
      );
    }
    return initial;
  });

  const isReceipt = choice != null;
  const viewKey = isReceipt
    ? `receipt-${choice?.decisions.length}`
    : "interactive";

  const overriddenCount = useMemo(
    () =>
      items.filter((item) => rowStates[itemKey(item)]?.decision === "override")
        .length,
    [items, rowStates],
  );

  const isValid = useMemo(
    () =>
      items.every((item) => {
        const row = rowStates[itemKey(item)];
        return (
          !row ||
          row.decision === "approve" ||
          effectiveOverrideTerm(row) !== ""
        );
      }),
    [items, rowStates],
  );

  const handleRowChange = useCallback((key: string, next: RowState) => {
    setRowStates((prev) => ({ ...prev, [key]: next }));
  }, []);

  const handleApproveAll = useCallback(() => {
    setRowStates((prev) => {
      const next: Record<string, RowState> = {};
      for (const item of items) {
        next[itemKey(item)] = {
          ...(prev[itemKey(item)] ?? defaultRowState(item)),
          decision: "approve",
        };
      }
      return next;
    });
  }, [items]);

  const handleSubmit = useCallback(() => {
    if (!onSubmit || !isValid) return;
    const decisions: ReviewDecision[] = items.map((item) => {
      const row = rowStates[itemKey(item)] ?? defaultRowState(item);
      if (row.decision === "override") {
        const term = effectiveOverrideTerm(row);
        return {
          accession_code: item.accession_code,
          source_label: item.source_label,
          decision: "override" as const,
          override_term: term,
          override_ontology_id:
            row.overrideOntologyId.trim() ||
            candidateOntologyId(item, term) ||
            null,
          notes: row.notes.trim() || null,
        };
      }
      return {
        accession_code: item.accession_code,
        source_label: item.source_label,
        decision: "approve" as const,
        override_term: null,
        override_ontology_id: null,
        notes: row.notes.trim() || null,
      };
    });
    const submission: HarmonizationReviewSubmission = {
      action: "submit",
      decisions,
    };
    onSubmit(submission);
  }, [items, isValid, onSubmit, rowStates]);

  const actions: Action[] = [
    { id: "approve_all", label: "Approve all", variant: "ghost" },
    {
      id: "submit",
      label:
        overriddenCount > 0
          ? `Submit review (${overriddenCount} overridden)`
          : "Submit review",
      variant: "default",
      disabled: !isValid,
    },
  ];

  return (
    <div key={viewKey} className="contents">
      {isReceipt && choice ? (
        <HarmonizationReviewReceipt
          id={id}
          title={title}
          items={items}
          choice={choice}
          className={className}
        />
      ) : (
        <article
          className={cn(
            "@container/review flex w-full max-w-2xl flex-col gap-3",
            "text-foreground",
            className,
          )}
          data-slot="harmonization-review"
          data-tool-ui-id={id}
          role="group"
          aria-labelledby={`${id}-title`}
        >
          <div className="flex w-full flex-col gap-1 rounded-2xl border bg-card p-5 shadow-xs">
            <h2
              id={`${id}-title`}
              className="font-semibold text-base leading-tight"
            >
              {title}
            </h2>
            {description && (
              <p className="text-muted-foreground text-sm">{description}</p>
            )}
          </div>
          <div className="flex w-full flex-col overflow-hidden rounded-2xl border bg-card px-4 shadow-xs">
            {items.map((item, index) => {
              const key = itemKey(item);
              const row = rowStates[key] ?? defaultRowState(item);
              return (
                <div key={key} className="@container/review-row">
                  {index > 0 && <Separator />}
                  <ReviewRow
                    item={item}
                    row={row}
                    onRowChange={(next) => handleRowChange(key, next)}
                  />
                </div>
              );
            })}
          </div>
          <div className="@container/actions">
            <ActionButtons
              actions={actions}
              onAction={(actionId) => {
                if (actionId === "approve_all") {
                  handleApproveAll();
                } else if (actionId === "submit") {
                  handleSubmit();
                }
              }}
            />
          </div>
        </article>
      )}
    </div>
  );
}
