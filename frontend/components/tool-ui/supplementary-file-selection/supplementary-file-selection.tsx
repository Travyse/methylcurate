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
import {
  Check,
  ChevronDown,
  FileDown,
  FolderX,
  ListChecks,
} from "lucide-react";
import type {
  SupplementaryFileOption,
  SupplementaryFileSelectionProps,
  SupplementaryFileSelectionSubmission,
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

interface OptionRowProps {
  option: SupplementaryFileOption;
  optionId: string;
  selected: boolean;
  onToggle: () => void;
}

function OptionRow({ option, optionId, selected, onToggle }: OptionRowProps) {
  return (
    <Button
      id={optionId}
      variant="ghost"
      role="checkbox"
      aria-checked={selected}
      onClick={onToggle}
      className={cn(
        "h-auto min-h-[50px] w-full justify-start rounded-none border-0 px-4 py-2.5 text-left shadow-none hover:bg-muted/40",
      )}
      data-option-id={option.id}
    >
      <span className="flex w-full items-center gap-3">
        <SelectionIndicator isSelected={selected} />
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="truncate font-medium text-sm" title={option.label}>
            {option.label}
          </span>
          {option.description && (
            <span className="text-muted-foreground text-xs">
              {option.description}
            </span>
          )}
        </span>
      </span>
    </Button>
  );
}

interface SupplementaryFileSelectionReceiptProps {
  id: string;
  title: string;
  options: SupplementaryFileOption[];
  choice: SupplementaryFileSelectionSubmission;
  className?: string;
}

function SupplementaryFileSelectionReceipt({
  id,
  title,
  options,
  choice,
  className,
}: SupplementaryFileSelectionReceiptProps) {
  const [open, setOpen] = useState(false);
  const labelById = new Map(options.map((option) => [option.id, option.label]));

  return (
    <div
      className={cn(
        "flex w-full max-w-2xl flex-col",
        "text-foreground",
        "motion-safe:fade-in motion-safe:zoom-in-95 motion-safe:animate-in motion-safe:fill-mode-both motion-safe:blur-in-sm motion-safe:duration-300 motion-safe:ease-[cubic-bezier(0.16,1,0.3,1)]",
        className,
      )}
      data-slot="supplementary-file-selection"
      data-tool-ui-id={id}
      data-receipt="true"
      role="status"
      aria-label="Supplementary file selection submitted"
    >
      <Collapsible open={open} onOpenChange={setOpen} className="w-full">
        <div className="flex w-full flex-col overflow-hidden rounded-2xl border bg-card/60 shadow-xs">
          <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-2 px-4 py-3 text-left hover:bg-muted/40">
            {choice.action === "skip" ? (
              <FolderX
                className="size-4 shrink-0 text-muted-foreground"
                aria-hidden
              />
            ) : (
              <ListChecks
                className="size-4 shrink-0 text-primary"
                aria-hidden
              />
            )}
            <span className="shrink-0 font-medium text-sm">
              {choice.action === "skip"
                ? "Dataset skipped"
                : `${choice.selections.length} file${
                    choice.selections.length === 1 ? "" : "s"
                  } selected`}
            </span>
            <span className="min-w-0 flex-1 truncate text-muted-foreground text-xs">
              {title}
            </span>
            {choice.action === "confirm" && (
              <ChevronDown
                className={cn(
                  "size-4 shrink-0 text-muted-foreground transition-transform",
                  open && "rotate-180",
                )}
                aria-hidden
              />
            )}
          </CollapsibleTrigger>
          {choice.action === "confirm" && (
            <CollapsibleContent>
              <div className="flex flex-col px-4 pb-3">
                <Separator className="mb-2" />
                {choice.selections.map((selection) => (
                  <div
                    key={selection}
                    className="flex flex-wrap items-center gap-x-2 gap-y-0.5 py-1 text-sm"
                  >
                    <span
                      className="min-w-40 truncate"
                      title={labelById.get(selection) ?? selection}
                    >
                      {labelById.get(selection) ?? selection}
                    </span>
                    <span className="flex-1" />
                    <Badge variant="outline" className="font-mono text-xs">
                      {selection}
                    </Badge>
                  </div>
                ))}
              </div>
            </CollapsibleContent>
          )}
        </div>
      </Collapsible>
    </div>
  );
}

export function SupplementaryFileSelection({
  id,
  title,
  description,
  options,
  className,
  choice,
  onSubmit,
}: SupplementaryFileSelectionProps) {
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());

  const isReceipt = choice != null;
  const viewKey = isReceipt
    ? `receipt-${choice?.action}-${choice?.selections.length}`
    : "interactive";

  const selectedOptions = useMemo(
    () => options.filter((option) => selectedIds.has(option.id)),
    [options, selectedIds],
  );

  const isValid = selectedOptions.length > 0;

  const handleToggle = useCallback((optionId: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(optionId)) {
        next.delete(optionId);
      } else {
        next.add(optionId);
      }
      return next;
    });
  }, []);

  const handleClearAll = useCallback(() => {
    setSelectedIds(new Set());
  }, []);

  const handleConfirm = useCallback(() => {
    if (!onSubmit || !isValid) return;
    const submission: SupplementaryFileSelectionSubmission = {
      action: "confirm",
      selections: selectedOptions.map((option) => option.id),
    };
    onSubmit(submission);
  }, [isValid, onSubmit, selectedOptions]);

  const handleSkip = useCallback(() => {
    if (!onSubmit) return;
    const submission: SupplementaryFileSelectionSubmission = {
      action: "skip",
      selections: [],
    };
    onSubmit(submission);
  }, [onSubmit]);

  const actions: Action[] = [
    {
      id: "skip",
      label: "Skip this dataset",
      variant: "secondary",
    },
    {
      id: "confirm",
      label: `Confirm selection (${selectedOptions.length})`,
      variant: "default",
      disabled: !isValid,
    },
  ];

  return (
    <div key={viewKey} className="contents">
      {isReceipt && choice ? (
        <SupplementaryFileSelectionReceipt
          id={id}
          title={title}
          options={options}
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
          data-slot="supplementary-file-selection"
          data-tool-ui-id={id}
          role="group"
          aria-labelledby={`${id}-title`}
        >
          <div className="flex w-full flex-col gap-1 rounded-2xl border bg-card p-5 shadow-xs">
            <h2
              id={`${id}-title`}
              className="flex items-center gap-2 font-semibold text-base leading-tight"
            >
              <FileDown className="size-4 shrink-0 text-primary" aria-hidden />
              {title}
            </h2>
            {description && (
              <p className="text-muted-foreground text-sm">{description}</p>
            )}
          </div>
          <div className="flex w-full flex-col overflow-hidden rounded-2xl border bg-card shadow-xs">
            <div className="flex items-center gap-2 px-4 py-2">
              <span className="text-muted-foreground text-xs">
                {selectedOptions.length} of {options.length} selected
              </span>
              <span className="flex-1" />
              <Button
                variant="ghost"
                size="sm"
                className="h-7 rounded-full px-3 text-xs"
                onClick={handleClearAll}
                disabled={selectedOptions.length === 0}
              >
                Clear all
              </Button>
            </div>
            <Separator />
            {options.map((option, index) => {
              const optionId = `${id}-${option.id}`.replace(
                /[^a-zA-Z0-9-]/g,
                "-",
              );
              return (
                <div key={option.id}>
                  {index > 0 && <Separator />}
                  <OptionRow
                    option={option}
                    optionId={optionId}
                    selected={selectedIds.has(option.id)}
                    onToggle={() => handleToggle(option.id)}
                  />
                </div>
              );
            })}
          </div>
          <div>
            <ActionButtons
              actions={actions}
              onAction={(actionId) => {
                if (actionId === "confirm") {
                  handleConfirm();
                } else if (actionId === "skip") {
                  handleSkip();
                }
              }}
            />
          </div>
        </article>
      )}
    </div>
  );
}
