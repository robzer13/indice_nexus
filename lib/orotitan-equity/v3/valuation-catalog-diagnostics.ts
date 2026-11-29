export const VALUATION_CATALOG_DIAGNOSTIC_STAGES = [
  "ADMIN_AUTH",
  "VERCEL_GUARD",
  "SUPABASE_CONFIG",
  "REGISTRY_ARTIFACTS",
  "REGISTRY_RUNS",
  "REGISTRY_STAGES",
  "REGISTRY_ISSUERS",
  "REGISTRY_MANIFESTS",
  "GITHUB_MANIFEST_READ",
  "GITHUB_VALUATION_READ",
  "MANIFEST_INTEGRITY",
  "VALUATION_INTEGRITY",
  "ARTIFACT_JSON_PARSE",
  "VALUATION_PROJECTION",
  "CATALOG_BUILD",
] as const;

export type ValuationCatalogDiagnosticStage = typeof VALUATION_CATALOG_DIAGNOSTIC_STAGES[number];

export type ValuationCatalogDiagnosticCode =
  | "ADMIN_UNAUTHORIZED"
  | "ADMIN_CONFIGURATION_MISSING"
  | "ENVIRONMENT_NOT_AUTHORIZED"
  | "SUPABASE_URL_MISSING"
  | "SUPABASE_URL_INVALID"
  | "SUPABASE_HOST_MISMATCH"
  | "SUPABASE_SERVICE_KEY_MISSING"
  | "REGISTRY_QUERY_FAILED"
  | "REGISTRY_RESULT_LIMIT_EXCEEDED"
  | "MANIFEST_INTEGRITY_FAILED"
  | "GITHUB_ALLOWLIST_MISSING"
  | "GITHUB_ALLOWLIST_INVALID"
  | "GITHUB_TOKEN_MISSING"
  | "GITHUB_REPOSITORY_NOT_ALLOWED"
  | "GITHUB_LOCATION_INVALID"
  | "GITHUB_FETCH_FAILED"
  | "GITHUB_HTTP_ERROR"
  | "GITHUB_OBJECT_TOO_LARGE"
  | "ARTIFACT_INTEGRITY_FAILED"
  | "ARTIFACT_JSON_INVALID"
  | "ARTIFACT_PROJECTION_FAILED"
  | "UNEXPECTED_FAILURE";

const SAFE_ERROR_CODES: Readonly<Record<string, ValuationCatalogDiagnosticCode>> = {
  UNAUTHORIZED: "ADMIN_UNAUTHORIZED",
  REGISTRY_CATALOG_ENVIRONMENT_NOT_AUTHORIZED: "ENVIRONMENT_NOT_AUTHORIZED",
  SUPABASE_URL_MISSING: "SUPABASE_URL_MISSING",
  SUPABASE_URL_INVALID: "SUPABASE_URL_INVALID",
  SUPABASE_PRODUCTION_HOST_MISMATCH: "SUPABASE_HOST_MISMATCH",
  REGISTRY_CATALOG_ARTIFACT_QUERY_FAILED: "REGISTRY_QUERY_FAILED",
  REGISTRY_CATALOG_RUN_QUERY_FAILED: "REGISTRY_QUERY_FAILED",
  REGISTRY_CATALOG_STAGE_QUERY_FAILED: "REGISTRY_QUERY_FAILED",
  REGISTRY_CATALOG_ISSUER_QUERY_FAILED: "REGISTRY_QUERY_FAILED",
  REGISTRY_CATALOG_MANIFEST_QUERY_FAILED: "REGISTRY_QUERY_FAILED",
  REGISTRY_CATALOG_RESULT_LIMIT_EXCEEDED: "REGISTRY_RESULT_LIMIT_EXCEEDED",
  REGISTRY_CATALOG_MANIFEST_INTEGRITY_FAILED: "MANIFEST_INTEGRITY_FAILED",
  REGISTRY_CATALOG_ARTIFACT_INTEGRITY_FAILED: "ARTIFACT_PROJECTION_FAILED",
  IMMUTABLE_REPOSITORY_ALLOWLIST_MISSING: "GITHUB_ALLOWLIST_MISSING",
  IMMUTABLE_REPOSITORY_ALLOWLIST_INVALID: "GITHUB_ALLOWLIST_INVALID",
  IMMUTABLE_READ_TOKEN_MISSING: "GITHUB_TOKEN_MISSING",
  IMMUTABLE_REPOSITORY_NOT_ALLOWED: "GITHUB_REPOSITORY_NOT_ALLOWED",
  IMMUTABLE_PATH_INVALID: "GITHUB_LOCATION_INVALID",
  IMMUTABLE_COMMIT_INVALID: "GITHUB_LOCATION_INVALID",
  IMMUTABLE_OBJECT_FETCH_FAILED: "GITHUB_FETCH_FAILED",
  IMMUTABLE_OBJECT_HTTP_ERROR: "GITHUB_HTTP_ERROR",
  IMMUTABLE_OBJECT_TOO_LARGE: "GITHUB_OBJECT_TOO_LARGE",
  UNSUPPORTED_IMMUTABLE_STORAGE_BACKEND: "GITHUB_LOCATION_INVALID",
  CATALOG_ARTIFACT_JSON_INVALID: "ARTIFACT_JSON_INVALID",
  CATALOG_ARTIFACT_NOT_JSON_OBJECT: "ARTIFACT_JSON_INVALID",
  MANIFEST_BYTES_NOT_VALID_JSON: "ARTIFACT_JSON_INVALID",
  MANIFEST_NOT_JSON_OBJECT: "ARTIFACT_JSON_INVALID",
  IMMUTABLE_BACKEND_REQUIRED: "ARTIFACT_INTEGRITY_FAILED",
  IMMUTABLE_STORAGE_URI_INVALID: "ARTIFACT_INTEGRITY_FAILED",
  IMMUTABLE_COORDINATES_MISSING: "ARTIFACT_INTEGRITY_FAILED",
  ARTIFACT_HASH_FORMAT_INVALID: "ARTIFACT_INTEGRITY_FAILED",
  IMMUTABLE_URI_MISMATCH: "ARTIFACT_INTEGRITY_FAILED",
  ARTIFACT_INACTIVE: "ARTIFACT_INTEGRITY_FAILED",
  ARTIFACT_EXCEEDS_MAX_BYTES: "ARTIFACT_INTEGRITY_FAILED",
  ARTIFACT_SIZE_MISMATCH: "ARTIFACT_INTEGRITY_FAILED",
  ARTIFACT_SHA256_MISMATCH: "ARTIFACT_INTEGRITY_FAILED",
  ARTIFACT_GIT_BLOB_SHA_MISMATCH: "ARTIFACT_INTEGRITY_FAILED",
};

export class ValuationCatalogDiagnosticError extends Error {
  constructor(
    readonly stage: ValuationCatalogDiagnosticStage,
    readonly code: ValuationCatalogDiagnosticCode,
    readonly httpStatus?: number,
  ) {
    super(code);
    this.name = "ValuationCatalogDiagnosticError";
  }
}

export type ValuationCatalogRejection = {
  stage: ValuationCatalogDiagnosticStage;
  code: ValuationCatalogDiagnosticCode;
  count: number;
};

export type ValuationCatalogCollection<T> = {
  items: T[];
  candidateCount: number;
  rejectedCount: number;
  rejections: ValuationCatalogRejection[];
  rejectedCandidates: Array<{ candidateId: string; stage: ValuationCatalogDiagnosticStage; code: ValuationCatalogDiagnosticCode }>;
};

export type ValuationCatalogCompleteness = {
  state: "COMPLETE" | "PARTIAL" | "REJECTED_ALL";
  acceptedCount: number;
  candidateCount: number;
  rejectedCount: number;
  rejections: ValuationCatalogRejection[];
  rejectedCandidates: ValuationCatalogCollection<unknown>["rejectedCandidates"];
};

export function valuationCatalogCompleteness<T>(
  collection: ValuationCatalogCollection<T>,
): ValuationCatalogCompleteness {
  const acceptedCount = collection.items.length;
  return {
    state: acceptedCount === 0 && collection.candidateCount > 0 ? "REJECTED_ALL"
      : collection.rejectedCount > 0 ? "PARTIAL" : "COMPLETE",
    acceptedCount,
    candidateCount: collection.candidateCount,
    rejectedCount: collection.rejectedCount,
    rejections: collection.rejections,
    rejectedCandidates: collection.rejectedCandidates,
  };
}

const RECOVERABLE_CANDIDATE_DIAGNOSTICS: Readonly<
  Partial<Record<ValuationCatalogDiagnosticStage, ReadonlySet<ValuationCatalogDiagnosticCode>>>
> = {
  GITHUB_MANIFEST_READ: new Set(["GITHUB_LOCATION_INVALID", "GITHUB_OBJECT_TOO_LARGE"]),
  GITHUB_VALUATION_READ: new Set(["GITHUB_LOCATION_INVALID", "GITHUB_OBJECT_TOO_LARGE"]),
  MANIFEST_INTEGRITY: new Set(["MANIFEST_INTEGRITY_FAILED", "ARTIFACT_INTEGRITY_FAILED"]),
  VALUATION_INTEGRITY: new Set(["ARTIFACT_INTEGRITY_FAILED"]),
  ARTIFACT_JSON_PARSE: new Set(["ARTIFACT_JSON_INVALID"]),
  VALUATION_PROJECTION: new Set(["ARTIFACT_PROJECTION_FAILED"]),
};

function isRecoverableCandidateDiagnostic(error: ValuationCatalogDiagnosticError): boolean {
  // GitHub can return 404 for a private repository that the token cannot read,
  // so HTTP errors remain blocking alongside explicit auth and network errors.
  return RECOVERABLE_CANDIDATE_DIAGNOSTICS[error.stage]?.has(error.code) ?? false;
}

/**
 * Isolate a bad catalog candidate while keeping every accepted result fully
 * verified. Only allowlisted candidate-local diagnostics are recoverable;
 * auth, environment, Registry query, and unexpected failures still abort.
 */
export async function collectValuationCatalogCandidates<Candidate, Item>(
  candidates: readonly Candidate[],
  loadCandidate: (candidate: Candidate) => Promise<Item>,
  identifyCandidate: (candidate: Candidate) => string,
): Promise<ValuationCatalogCollection<Item>> {
  const items: Item[] = [];
  const counts = new Map<string, ValuationCatalogRejection>();
  const rejectedCandidates: ValuationCatalogCollection<unknown>["rejectedCandidates"] = [];
  for (const candidate of candidates) {
    try {
      items.push(await loadCandidate(candidate));
    } catch (error) {
      if (!(error instanceof ValuationCatalogDiagnosticError) || !isRecoverableCandidateDiagnostic(error)) throw error;
      rejectedCandidates.push({ candidateId: identifyCandidate(candidate), stage: error.stage, code: error.code });
      const key = `${error.stage}:${error.code}`;
      const existing = counts.get(key);
      if (existing) existing.count += 1;
      else counts.set(key, { stage: error.stage, code: error.code, count: 1 });
    }
  }
  const rejections = [...counts.values()].sort((left, right) =>
    left.stage.localeCompare(right.stage) || left.code.localeCompare(right.code));
  return {
    items,
    candidateCount: candidates.length,
    rejectedCount: rejections.reduce((sum, rejection) => sum + rejection.count, 0),
    rejections,
    rejectedCandidates,
  };
}

function statusOf(error: unknown): number | undefined {
  if (!error || typeof error !== "object" || !("status" in error)) return undefined;
  const status = (error as { status?: unknown }).status;
  return typeof status === "number" && Number.isInteger(status) && status >= 400 && status <= 599
    ? status : undefined;
}

function internalErrorCode(error: unknown): string | null {
  if (!error || typeof error !== "object") return null;
  const candidate = error as { code?: unknown; message?: unknown };
  if (typeof candidate.code === "string" && Object.hasOwn(SAFE_ERROR_CODES, candidate.code)) {
    return candidate.code;
  }
  if (typeof candidate.message === "string" && Object.hasOwn(SAFE_ERROR_CODES, candidate.message)) {
    return candidate.message;
  }
  if (candidate.code === "IMMUTABLE_OBJECT_HTTP_ERROR" && typeof candidate.message === "string" &&
      /^IMMUTABLE_OBJECT_HTTP_ERROR: [45]\d\d$/.test(candidate.message)) {
    return candidate.code;
  }
  if (candidate.message === "Missing required environment variable: ADMIN_PASSWORD") return "ADMIN_PASSWORD_MISSING";
  if (candidate.message === "Missing required environment variable: SUPABASE_SERVICE_ROLE_KEY") {
    return "SUPABASE_SERVICE_ROLE_KEY_MISSING";
  }
  return null;
}

export function createValuationCatalogDiagnostic(
  stage: ValuationCatalogDiagnosticStage,
  error: unknown,
  httpStatus?: number,
): ValuationCatalogDiagnosticError {
  const internalCode = internalErrorCode(error);
  const code = internalCode === "ADMIN_PASSWORD_MISSING" ? "ADMIN_CONFIGURATION_MISSING"
    : internalCode === "SUPABASE_SERVICE_ROLE_KEY_MISSING" ? "SUPABASE_SERVICE_KEY_MISSING"
      : internalCode ? SAFE_ERROR_CODES[internalCode] : "UNEXPECTED_FAILURE";
  const fromMessage = internalCode === "IMMUTABLE_OBJECT_HTTP_ERROR" && error instanceof Error
    ? Number(error.message.slice("IMMUTABLE_OBJECT_HTTP_ERROR: ".length)) : undefined;
  const status = httpStatus ?? fromMessage ?? statusOf(error);
  return new ValuationCatalogDiagnosticError(
    stage,
    code,
    typeof status === "number" && Number.isInteger(status) && status >= 400 && status <= 599 ? status : undefined,
  );
}

export function createValuationCatalogQueryDiagnostic(
  stage: Extract<ValuationCatalogDiagnosticStage,
    "REGISTRY_ARTIFACTS" | "REGISTRY_RUNS" | "REGISTRY_STAGES" | "REGISTRY_ISSUERS" | "REGISTRY_MANIFESTS">,
  error: unknown,
): ValuationCatalogDiagnosticError {
  const status = statusOf(error);
  return new ValuationCatalogDiagnosticError(stage, "REGISTRY_QUERY_FAILED", status);
}
