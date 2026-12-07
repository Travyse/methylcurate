"use client";

import { useCallback, useMemo, useState } from "react";
import type { Action } from "../shared/schema";
import { ActionButtons } from "../shared/action-buttons";
import {
  cn,
  Badge,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  Input,
  Separator,
} from "./_adapter";
import { ChevronDown, ClipboardCheck, SlidersHorizontal } from "lucide-react";
import type {
  QCReviewField,
  QCReviewProps,
  QCReviewSubmission,
} from "./schema";

interface FieldState {
  raw: string;
  touched: boolean;
}

function initialFieldState(field: QCReviewField): FieldState {
  return { raw: String(field.value), touched: false };
}

function parseFieldValue(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed === "") return null;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}

function fieldError(field: QCReviewField, raw: string): string | null {
  const value = parseFieldValue(raw);
  if (value === null) {
    return "Enter a number.";
  }
  if (value < field.min || value > field.max) {
    return `Must be between ${field.min} and ${field.max}.`;
  }
  return null;
}

interface FieldRowProps {
  field: QCReviewField;
  fieldId: string;
  state: FieldState;
  onStateChange: (next: FieldState) => void;
}

function FieldRow({ field, fieldId, state, onStateChange }: FieldRowProps) {
  const error = state.touched ? fieldError(field, state.raw) : null;
  const step = field.step ?? 0.01;

  return (
    <div className="flex w-full flex-col gap-2 py-3" data-slot="qc-review-row">
      <label
        htmlFor={fieldId}
        className="flex flex-col gap-1 font-medium text-sm"
      >
        <span className="flex flex-wrap items-center gap-1.5">
          {field.label}
          <span className="font-normal text-muted-foreground text-xs">
            ({field.min} – {field.max})
          </span>
        </span>
        {field.description && (
          <span className="font-normal text-muted-foreground text-xs">
            {field.description}
          </span>
        )}
      </label>
      <Input
        id={fieldId}
        type="number"
        inputMode="decimal"
        value={state.raw}
        min={field.min}
        max={field.max}
        step={step}
        placeholder={`between ${field.min} and ${field.max}`}
        onChange={(e) => onStateChange({ ...state, raw: e.target.value })}
        onBlur={() => onStateChange({ ...state, touched: true })}
        aria-invalid={error !== null}
        aria-describedby={error ? `${fieldId}-error` : undefined}
        className="w-40"
      />
      {error && (
        <p id={`${fieldId}-error`} className="text-destructive text-xs">
          {error}
        </p>
      )}
    </div>
  );
}

interface QCReviewReceiptProps {
  id: string;
  title: string;
  fields: QCReviewField[];
  choice: QCReviewSubmission;
  className?: string;
}

function QCReviewReceipt({
  id,
  title,
  fields,
  choice,
  className,
}: QCReviewReceiptProps) {
  const [open, setOpen] = useState(false);
  const valuesByKey = new Map(
    choice.values.map((value) => [value.key, value.value]),
  );
  const adjustedCount = fields.filter(
    (field) => valuesByKey.get(field.key) !== field.value,
  ).length;

  return (
    <div
      className={cn(
        "flex w-full max-w-2xl flex-col",
        "text-foreground",
        "motion-safe:fade-in motion-safe:zoom-in-95 motion-safe:animate-in motion-safe:fill-mode-both motion-safe:blur-in-sm motion-safe:duration-300 motion-safe:ease-[cubic-bezier(0.16,1,0.3,1)]",
        className,
      )}
      data-slot="qc-review"
      data-tool-ui-id={id}
      data-receipt="true"
      role="status"
      aria-label="QC review submitted"
    >
      <Collapsible open={open} onOpenChange={setOpen} className="w-full">
        <div className="flex w-full flex-col overflow-hidden rounded-2xl border bg-card/60 shadow-xs">
          <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-2 px-4 py-3 text-left hover:bg-muted/40">
            <ClipboardCheck
              className="size-4 shrink-0 text-primary"
              aria-hidden
            />
            <span className="shrink-0 font-medium text-sm">
              QC parameters submitted
              {adjustedCount > 0 ? ` — ${adjustedCount} adjusted` : ""}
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
              {fields.map((field) => {
                const submitted = valuesByKey.get(field.key);
                const adjusted =
                  submitted !== undefined && submitted !== field.value;
                return (
                  <div
                    key={field.key}
                    className="flex flex-wrap items-center gap-x-2 gap-y-0.5 py-1 text-sm"
                  >
                    <span className="min-w-40 truncate" title={field.label}>
                      {field.label}
                    </span>
                    <span className="flex-1" />
                    <span className="font-medium font-mono text-primary">
                      {submitted ?? "—"}
                    </span>
                    {adjusted && (
                      <Badge
                        variant="outline"
                        className="border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
                      >
                        Adjusted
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

export function QCReview({
  id,
  title,
  description,
  fields,
  className,
  choice,
  onSubmit,
}: QCReviewProps) {
  const [fieldStates, setFieldStates] = useState<Record<string, FieldState>>(
    () => {
      const initial: Record<string, FieldState> = {};
      for (const field of fields) {
        initial[field.key] = initialFieldState(field);
      }
      return initial;
    },
  );

  const isReceipt = choice != null;
  const viewKey = isReceipt
    ? `receipt-${choice?.values.length}`
    : "interactive";

  const isValid = useMemo(
    () =>
      fields.every((field) => {
        const state = fieldStates[field.key];
        return state !== undefined && fieldError(field, state.raw) === null;
      }),
    [fields, fieldStates],
  );

  const adjustedCount = useMemo(
    () =>
      fields.filter((field) => {
        const state = fieldStates[field.key];
        if (state === undefined) return false;
        const value = parseFieldValue(state.raw);
        return value !== null && value !== field.value;
      }).length,
    [fields, fieldStates],
  );

  const handleStateChange = useCallback((key: string, next: FieldState) => {
    setFieldStates((prev) => ({ ...prev, [key]: next }));
  }, []);

  const handleSubmit = useCallback(() => {
    if (!onSubmit || !isValid) return;
    const submission: QCReviewSubmission = {
      action: "submit",
      values: fields.map((field) => {
        const state = fieldStates[field.key] ?? initialFieldState(field);
        const value = parseFieldValue(state.raw);
        return {
          key: field.key,
          value: value ?? field.value,
        };
      }),
    };
    onSubmit(submission);
  }, [fields, fieldStates, isValid, onSubmit]);

  const actions: Action[] = [
    {
      id: "submit",
      label:
        adjustedCount > 0
          ? `Submit QC parameters (${adjustedCount} adjusted)`
          : "Submit QC parameters",
      variant: "default",
      disabled: !isValid,
    },
  ];

  return (
    <div key={viewKey} className="contents">
      {isReceipt && choice ? (
        <QCReviewReceipt
          id={id}
          title={title}
          fields={fields}
          choice={choice}
          className={className}
        />
      ) : (
        <article
          className={cn(
            "flex w-full max-w-2xl flex-col gap-3",
            "text-foreground",
            className,
          )}
          data-slot="qc-review"
          data-tool-ui-id={id}
          role="group"
          aria-labelledby={`${id}-title`}
        >
          <div className="flex w-full flex-col gap-1 rounded-2xl border bg-card p-5 shadow-xs">
            <h2
              id={`${id}-title`}
              className="flex items-center gap-2 font-semibold text-base leading-tight"
            >
              <SlidersHorizontal
                className="size-4 shrink-0 text-primary"
                aria-hidden
              />
              {title}
            </h2>
            {description && (
              <p className="text-muted-foreground text-sm">{description}</p>
            )}
          </div>
          <div className="flex w-full flex-col overflow-hidden rounded-2xl border bg-card px-4 shadow-xs">
            {fields.map((field, index) => {
              const state = fieldStates[field.key] ?? initialFieldState(field);
              const fieldId = `${id}-${field.key}`.replace(
                /[^a-zA-Z0-9-]/g,
                "-",
              );
              return (
                <div key={field.key}>
                  {index > 0 && <Separator />}
                  <FieldRow
                    field={field}
                    fieldId={fieldId}
                    state={state}
                    onStateChange={(next) => handleStateChange(field.key, next)}
                  />
                </div>
              );
            })}
          </div>
          <div>
            <ActionButtons
              actions={actions}
              onAction={(actionId) => {
                if (actionId === "submit") {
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
