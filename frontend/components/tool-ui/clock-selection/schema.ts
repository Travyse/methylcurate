import { z } from "zod";
import {
  SerializableActionSchema,
  ToolUIIdSchema,
  ToolUIRoleSchema,
} from "../shared/schema";
import { defineToolUiContract } from "../shared/contract";

export const ClockSelectionFieldSchema = z.object({
  id: z.string().min(1),
  label: z.string().min(1),
  description: z.string().optional(),
  checked: z.boolean(),
});

export type ClockSelectionField = z.infer<typeof ClockSelectionFieldSchema>;

export const ClockSelectionSubmissionSchema = z.object({
  action: z.literal("submit"),
  clocks: z.array(z.string().min(1)).min(1),
});

export type ClockSelectionSubmission = z.infer<
  typeof ClockSelectionSubmissionSchema
>;

export const safeParseClockSelectionSubmission = (
  input: unknown,
): ClockSelectionSubmission | null => {
  const res = ClockSelectionSubmissionSchema.safeParse(input);
  return res.success ? res.data : null;
};

export const SerializableClockSelectionSchema = z.object({
  id: ToolUIIdSchema,
  role: ToolUIRoleSchema.optional(),
  title: z.string().min(1),
  description: z.string().optional(),
  fields: z.array(ClockSelectionFieldSchema).min(1),
  actions: z.array(SerializableActionSchema).optional(),
});

export type SerializableClockSelection = z.infer<
  typeof SerializableClockSelectionSchema
>;

const SerializableClockSelectionSchemaContract = defineToolUiContract(
  "ClockSelection",
  SerializableClockSelectionSchema,
);

export const parseSerializableClockSelection: (
  input: unknown,
) => SerializableClockSelection =
  SerializableClockSelectionSchemaContract.parse;

export const safeParseSerializableClockSelection: (
  input: unknown,
) => SerializableClockSelection | null =
  SerializableClockSelectionSchemaContract.safeParse;

export interface ClockSelectionProps extends SerializableClockSelection {
  className?: string;
  /**
   * When set, renders the component in receipt state showing the submitted
   * clock selection. Use this with assistant-ui's `addResult` to show the
   * outcome of the review.
   */
  choice?: ClockSelectionSubmission | null;
  onSubmit?: (submission: ClockSelectionSubmission) => void;
}
