export type PublishedValuationRunAlignment =
  | { status: "MATCHES_CURRENT_DOSSIER"; dossierRunId: string; valuationRunId: string }
  | { status: "HISTORICAL_OTHER_RUN"; dossierRunId: string; valuationRunId: string }
  | { status: "DOSSIER_RUN_UNAVAILABLE"; valuationRunId: string }
  | { status: "BOTH_RUNS_UNAVAILABLE" }
  | { status: "VALUATION_RUN_UNAVAILABLE"; dossierRunId: string };

export function alignPublishedValuationRun(
  dossierRunId: string | null | undefined,
  valuationRunId: string | null | undefined,
): PublishedValuationRunAlignment {
  if (!dossierRunId && !valuationRunId) {
    return { status: "BOTH_RUNS_UNAVAILABLE" };
  }
  if (!dossierRunId) return { status: "DOSSIER_RUN_UNAVAILABLE", valuationRunId: valuationRunId! };
  if (!valuationRunId) return { status: "VALUATION_RUN_UNAVAILABLE", dossierRunId };
  return dossierRunId === valuationRunId
    ? { status: "MATCHES_CURRENT_DOSSIER", dossierRunId, valuationRunId }
    : { status: "HISTORICAL_OTHER_RUN", dossierRunId, valuationRunId };
}
