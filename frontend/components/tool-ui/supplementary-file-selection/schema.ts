import { z } from "zod";
import {
  SerializableActionSchema,
  ToolUIIdSchema,
  ToolUIRoleSchema,
} from "../shared/schema";
import { defineToolUiContract } from "../shared/contract";

export const SupplementaryFileOptionSchema = z.object({
  id: z.string().min(1),
  label: z.string().min(1),
  description: z.string().nullable().optional(),
});

export type SupplementaryFileOption = z.infer<
  typeof SupplementaryFileOptionSchema
>;

export const SupplementaryFileSelectionSubmissionSchema = z
  .object({
    action: z.enum(["confirm", "skip"]),
    selections: z.array(z.string().min(1)),
  })
  .superRefine((data, ctx) => {
    if (data.action === "confirm" && data.selections.length === 0) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["selections"],
        message: "Select at least one file to confirm the selection.",
      });
    }
    if (data.action === "skip" && data.selections.length > 0) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["selections"],
        message: "Skipping the dataset cannot include file selections.",
      });
    }
    if (new Set(data.selections).size !== data.selections.length) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["selections"],
        message: "File selections must not contain duplicates.",
      });
    }
  });

export type SupplementaryFileSelectionSubmission = z.infer<
  typeof SupplementaryFileSelectionSubmissionSchema
>;

export const safeParseSupplementaryFileSelectionSubmission = (
  input: unknown,
): SupplementaryFileSelectionSubmission | null => {
  const res = SupplementaryFileSelectionSubmissionSchema.safeParse(input);
  return res.success ? res.data : null;
};

export const SerializableSupplementaryFileSelectionSchema = z.object({
  id: ToolUIIdSchema,
  role: ToolUIRoleSchema.optional(),
  title: z.string().min(1),
  description: z.string().optional(),
  options: z.array(SupplementaryFileOptionSchema).min(1),
  actions: z.array(SerializableActionSchema).optional(),
});

export type SerializableSupplementaryFileSelection = z.infer<
  typeof SerializableSupplementaryFileSelectionSchema
>;

const SerializableSupplementaryFileSelectionSchemaContract =
  defineToolUiContract(
    "SupplementaryFileSelection",
    SerializableSupplementaryFileSelectionSchema,
  );

export const parseSerializableSupplementaryFileSelection: (
  input: unknown,
) => SerializableSupplementaryFileSelection =
  SerializableSupplementaryFileSelectionSchemaContract.parse;

export const safeParseSerializableSupplementaryFileSelection: (
  input: unknown,
) => SerializableSupplementaryFileSelection | null =
  SerializableSupplementaryFileSelectionSchemaContract.safeParse;

export interface SupplementaryFileSelectionProps
  extends SerializableSupplementaryFileSelection {
  className?: string;
  /**
   * When set, renders the component in receipt state showing the submitted
   * file selection. Use this with assistant-ui's `addResult` to show the
   * outcome of the review.
   */
  choice?: SupplementaryFileSelectionSubmission | null;
  onSubmit?: (submission: SupplementaryFileSelectionSubmission) => void;
}
