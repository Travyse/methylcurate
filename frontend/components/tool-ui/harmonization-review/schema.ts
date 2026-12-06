import { z } from "zod";
import {
  SerializableActionSchema,
  ToolUIIdSchema,
  ToolUIRoleSchema,
} from "../shared/schema";
import { defineToolUiContract } from "../shared/contract";

export const HarmonizationMatchTypeSchema = z.enum([
  "ontology_match",
  "llm_fallback",
  "missing",
]);

export type HarmonizationMatchType = z.infer<
  typeof HarmonizationMatchTypeSchema
>;

export const OntologyCandidateSchema = z.object({
  label: z.string().min(1),
  ontology_id: z.string().min(1).nullable().optional(),
});

export type OntologyCandidate = z.infer<typeof OntologyCandidateSchema>;

export const ReviewItemSchema = z.object({
  accession_code: z.string().min(1),
  field_name: z.string(),
  source_label: z.string().min(1),
  interpreted_concept: z.string().nullable().optional(),
  standardized_term: z.string(),
  ontology_id: z.string().min(1).nullable().optional(),
  ontology: z.string().min(1),
  match_type: HarmonizationMatchTypeSchema,
  reasoning: z.string().nullable().optional(),
  candidates: z.array(OntologyCandidateSchema),
});

export type ReviewItem = z.infer<typeof ReviewItemSchema>;

export const ReviewDecisionSchema = z.object({
  accession_code: z.string().min(1),
  source_label: z.string().min(1),
  decision: z.enum(["approve", "override"]),
  override_term: z.string().min(1).nullable().optional(),
  override_ontology_id: z.string().min(1).nullable().optional(),
  notes: z.string().nullable().optional(),
});

export type ReviewDecision = z.infer<typeof ReviewDecisionSchema>;

export const HarmonizationReviewSubmissionSchema = z.object({
  action: z.literal("submit"),
  decisions: z.array(ReviewDecisionSchema).min(1),
});

export type HarmonizationReviewSubmission = z.infer<
  typeof HarmonizationReviewSubmissionSchema
>;

export const safeParseHarmonizationReviewSubmission = (
  input: unknown,
): HarmonizationReviewSubmission | null => {
  const res = HarmonizationReviewSubmissionSchema.safeParse(input);
  return res.success ? res.data : null;
};

export const SerializableHarmonizationReviewSchema = z.object({
  id: ToolUIIdSchema,
  role: ToolUIRoleSchema.optional(),
  title: z.string().min(1),
  description: z.string().optional(),
  items: z.array(ReviewItemSchema).min(1),
  /**
   * Decisions pre-filled from a previous review of the same data with the
   * same model. Each row initializes its decision state from the matching
   * decision, if any.
   */
  decisions: z.array(ReviewDecisionSchema).optional(),
  actions: z.array(SerializableActionSchema).optional(),
});

export type SerializableHarmonizationReview = z.infer<
  typeof SerializableHarmonizationReviewSchema
>;

const SerializableHarmonizationReviewSchemaContract = defineToolUiContract(
  "HarmonizationReview",
  SerializableHarmonizationReviewSchema,
);

export const parseSerializableHarmonizationReview: (
  input: unknown,
) => SerializableHarmonizationReview =
  SerializableHarmonizationReviewSchemaContract.parse;

export const safeParseSerializableHarmonizationReview: (
  input: unknown,
) => SerializableHarmonizationReview | null =
  SerializableHarmonizationReviewSchemaContract.safeParse;

export interface HarmonizationReviewProps
  extends SerializableHarmonizationReview {
  className?: string;
  /**
   * When set, renders the component in receipt state showing the submitted
   * decisions. Use this with assistant-ui's `addResult` to show the outcome
   * of the review.
   */
  choice?: HarmonizationReviewSubmission | null;
  onSubmit?: (submission: HarmonizationReviewSubmission) => void;
}
