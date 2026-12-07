import { z } from "zod";
import {
  SerializableActionSchema,
  ToolUIIdSchema,
  ToolUIRoleSchema,
} from "../shared/schema";
import { defineToolUiContract } from "../shared/contract";

export const QCReviewFieldKeySchema = z.enum([
  "dnam_cutoff",
  "sample_level_missing_cutoff",
  "cpg_level_missing_cutoff",
  "correlation_cutoff",
]);

export type QCReviewFieldKey = z.infer<typeof QCReviewFieldKeySchema>;

export const QCReviewFieldSchema = z.object({
  key: QCReviewFieldKeySchema,
  label: z.string().min(1),
  description: z.string().optional(),
  value: z.number(),
  min: z.number(),
  max: z.number(),
  step: z.number().optional(),
});

export type QCReviewField = z.infer<typeof QCReviewFieldSchema>;

export const QCReviewValueSchema = z.object({
  key: QCReviewFieldKeySchema,
  value: z.number(),
});

export type QCReviewValue = z.infer<typeof QCReviewValueSchema>;

export const QCReviewSubmissionSchema = z.object({
  action: z.literal("submit"),
  values: z.array(QCReviewValueSchema).min(1),
});

export type QCReviewSubmission = z.infer<typeof QCReviewSubmissionSchema>;

export const safeParseQCReviewSubmission = (
  input: unknown,
): QCReviewSubmission | null => {
  const res = QCReviewSubmissionSchema.safeParse(input);
  return res.success ? res.data : null;
};

export const SerializableQCReviewSchema = z.object({
  id: ToolUIIdSchema,
  role: ToolUIRoleSchema.optional(),
  title: z.string().min(1),
  description: z.string().optional(),
  fields: z.array(QCReviewFieldSchema).min(1),
  actions: z.array(SerializableActionSchema).optional(),
});

export type SerializableQCReview = z.infer<typeof SerializableQCReviewSchema>;

const SerializableQCReviewSchemaContract = defineToolUiContract(
  "QCReview",
  SerializableQCReviewSchema,
);

export const parseSerializableQCReview: (
  input: unknown,
) => SerializableQCReview = SerializableQCReviewSchemaContract.parse;

export const safeParseSerializableQCReview: (
  input: unknown,
) => SerializableQCReview | null = SerializableQCReviewSchemaContract.safeParse;

export interface QCReviewProps extends SerializableQCReview {
  className?: string;
  /**
   * When set, renders the component in receipt state showing the submitted
   * values. Use this with assistant-ui's `addResult` to show the outcome
   * of the review.
   */
  choice?: QCReviewSubmission | null;
  onSubmit?: (submission: QCReviewSubmission) => void;
}
