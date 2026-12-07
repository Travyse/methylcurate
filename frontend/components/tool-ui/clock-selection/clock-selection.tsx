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
  Separator,
} from "./_adapter";
import { Check, ChevronDown, ListChecks, Timer } from "lucide-react";
import type {
  ClockSelectionField,
  ClockSelectionProps,
  ClockSelectionSubmission,
} from "./schema";

function SelectionIndicator({
  isSelected,
  disabled,
}: {
  isSelected: boolean;
  disabled?: boolean;
}) {
  return (
    <div
      className={cn(
        "flex size-4 shrink-0 items-center justify-center rounded border-2 transition-colors",
        isSelected && "border-primary bg-primary text-primary-foreground",
        !isSelected && "border-muted-foreground/50",
        disabled && "opacity-50",
      )}
      aria-hidden
    >
      {isSelected && <Check className="size-3" />}
    </div>
  );
}

interface FieldRowProps {
  field: ClockSelectionField;
  fieldId: string;
  checked: boolean;
  onToggle: () => void;
}

function FieldRow({ field, fieldId, checked, onToggle }: FieldRowProps) {
  return (
    <Button
      id={fieldId}
      variant="ghost"
      role="checkbox"
      aria-checked={checked}
      onClick={onToggle}
      className={cn(
        "h-auto min-h-[50px] w-full justify-start rounded-none border-0 px-4 py-2.5 text-left shadow-none hover:bg-muted/40",
      )}
      data-clock-id={field.id}
    >
      <span className="flex w-full items-center gap-3">
        <SelectionIndicator isSelected={checked} />
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="truncate font-medium text-sm" title={field.label}>
            {field.label}
          </span>
          {field.description && (
            <span className="text-muted-foreground text-xs">
              {field.description}
            </span>
          )}
        </span>
        <span className="font-mono text-muted-foreground text-xs">
          {field.id}
        </span>
      </span>
    </Button>
  );
}

interface ClockSelectionReceiptProps {
  id: string;
  title: string;
  fields: ClockSelectionField[];
  choice: ClockSelectionSubmission;
  className?: string;
}

function ClockSelectionReceipt({
  id,
  title,
  fields,
  choice,
  className,
}: ClockSelectionReceiptProps) {
  const [open, setOpen] = useState(false);
  const labelById = new Map(fields.map((field) => [field.id, field.label]));
  const selectedLabels = choice.clocks.map(
    (clock) => labelById.get(clock) ?? clock,
  );
  const adjustedCount = choice.clocks.filter(
    (clock) => !fields.some((field) => field.id === clock && field.checked),
  ).length;

  return (
    <div
      className={cn(
        "flex w-full max-w-2xl flex-col",
        "text-foreground",
        "motion-safe:fade-in motion-safe:zoom-in-95 motion-safe:animate-in motion-safe:fill-mode-both motion-safe:blur-in-sm motion-safe:duration-300 motion-safe:ease-[cubic-bezier(0.16,1,0.3,1)]",
        className,
      )}
      data-slot="clock-selection"
      data-tool-ui-id={id}
      data-receipt="true"
      role="status"
      aria-label="Clock selection submitted"
    >
      <Collapsible open={open} onOpenChange={setOpen} className="w-full">
        <div className="flex w-full flex-col overflow-hidden rounded-2xl border bg-card/60 shadow-xs">
          <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-2 px-4 py-3 text-left hover:bg-muted/40">
            <ListChecks className="size-4 shrink-0 text-primary" aria-hidden />
            <span className="shrink-0 font-medium text-sm">
              {choice.clocks.length} clock
              {choice.clocks.length === 1 ? "" : "s"} selected
              {adjustedCount > 0 ? ` — ${adjustedCount} added` : ""}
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
              {selectedLabels.map((label, index) => (
                <div
                  key={choice.clocks[index]}
                  className="flex flex-wrap items-center gap-x-2 gap-y-0.5 py-1 text-sm"
                >
                  <span className="min-w-40 truncate" title={label}>
                    {label}
                  </span>
                  <span className="flex-1" />
                  <Badge variant="outline" className="font-mono text-xs">
                    {choice.clocks[index]}
                  </Badge>
                </div>
              ))}
            </div>
          </CollapsibleContent>
        </div>
      </Collapsible>
    </div>
  );
}

export function ClockSelection({
  id,
  title,
  description,
  fields,
  className,
  choice,
  onSubmit,
}: ClockSelectionProps) {
  const [checkedById, setCheckedById] = useState<Record<string, boolean>>(
    () => {
      const initial: Record<string, boolean> = {};
      for (const field of fields) {
        initial[field.id] = field.checked;
      }
      return initial;
    },
  );

  const isReceipt = choice != null;
  const viewKey = isReceipt
    ? `receipt-${choice?.clocks.length}`
    : "interactive";

  const selectedClocks = useMemo(
    () =>
      fields.filter((field) => checkedById[field.id]).map((field) => field.id),
    [fields, checkedById],
  );

  const isValid = selectedClocks.length > 0;

  const handleToggle = useCallback((fieldId: string) => {
    setCheckedById((prev) => ({ ...prev, [fieldId]: !prev[fieldId] }));
  }, []);

  const handleSelectAll = useCallback(() => {
    setCheckedById(() =>
      Object.fromEntries(fields.map((field) => [field.id, true])),
    );
  }, [fields]);

  const handleClearAll = useCallback(() => {
    setCheckedById(() =>
      Object.fromEntries(fields.map((field) => [field.id, false])),
    );
  }, [fields]);

  const handleSubmit = useCallback(() => {
    if (!onSubmit || !isValid) return;
    const submission: ClockSelectionSubmission = {
      action: "submit",
      clocks: selectedClocks,
    };
    onSubmit(submission);
  }, [isValid, onSubmit, selectedClocks]);

  const actions: Action[] = [
    {
      id: "submit",
      label: `Run selected clocks (${selectedClocks.length})`,
      variant: "default",
      disabled: !isValid,
    },
  ];

  return (
    <div key={viewKey} className="contents">
      {isReceipt && choice ? (
        <ClockSelectionReceipt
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
          data-slot="clock-selection"
          data-tool-ui-id={id}
          role="group"
          aria-labelledby={`${id}-title`}
        >
          <div className="flex w-full flex-col gap-1 rounded-2xl border bg-card p-5 shadow-xs">
            <h2
              id={`${id}-title`}
              className="flex items-center gap-2 font-semibold text-base leading-tight"
            >
              <Timer className="size-4 shrink-0 text-primary" aria-hidden />
              {title}
            </h2>
            {description && (
              <p className="text-muted-foreground text-sm">{description}</p>
            )}
          </div>
          <div className="flex w-full flex-col overflow-hidden rounded-2xl border bg-card shadow-xs">
            <div className="flex items-center gap-2 px-4 py-2">
              <span className="text-muted-foreground text-xs">
                {selectedClocks.length} of {fields.length} selected
              </span>
              <span className="flex-1" />
              <Button
                variant="ghost"
                size="sm"
                className="h-7 rounded-full px-3 text-xs"
                onClick={handleSelectAll}
              >
                Select all
              </Button>
              <Button
                variant="ghost"
                size="sm"
                className="h-7 rounded-full px-3 text-xs"
                onClick={handleClearAll}
                disabled={selectedClocks.length === 0}
              >
                Clear all
              </Button>
            </div>
            <Separator />
            {fields.map((field, index) => {
              const fieldId = `${id}-${field.id}`.replace(
                /[^a-zA-Z0-9-]/g,
                "-",
              );
              return (
                <div key={field.id}>
                  {index > 0 && <Separator />}
                  <FieldRow
                    field={field}
                    fieldId={fieldId}
                    checked={checkedById[field.id] ?? field.checked}
                    onToggle={() => handleToggle(field.id)}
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
