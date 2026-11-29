import test from "node:test";
import assert from "node:assert/strict";
import {
  collectValuationCatalogCandidates,
  createValuationCatalogDiagnostic,
  createValuationCatalogQueryDiagnostic,
  ValuationCatalogDiagnosticError,
  valuationCatalogCompleteness,
} from "../lib/orotitan-equity/v3/valuation-catalog-diagnostics";

test("catalog diagnostics normalize immutable GitHub HTTP failures to an allowlisted code and status", () => {
  const diagnostic = createValuationCatalogDiagnostic("GITHUB_VALUATION_READ", {
    code: "IMMUTABLE_OBJECT_HTTP_ERROR",
    message: "IMMUTABLE_OBJECT_HTTP_ERROR: 403 PRIVATE_TOKEN_MUST_NOT_BE_LOGGED",
    status: 403,
  });

  assert.deepEqual({
    stage: diagnostic.stage,
    code: diagnostic.code,
    httpStatus: diagnostic.httpStatus,
    message: diagnostic.message,
  }, {
    stage: "GITHUB_VALUATION_READ",
    code: "GITHUB_HTTP_ERROR",
    httpStatus: 403,
    message: "GITHUB_HTTP_ERROR",
  });
  assert.equal(JSON.stringify(diagnostic).includes("PRIVATE_TOKEN"), false);
});

test("unknown catalog errors discard raw messages and unrecognized codes", () => {
  const diagnostic = createValuationCatalogDiagnostic("REGISTRY_ARTIFACTS", {
    code: "PRIVATE_EXTERNAL_ERROR_BODY",
    message: "PRIVATE_SECRET_OR_RESPONSE_BODY",
    status: 700,
  });

  assert.deepEqual({
    stage: diagnostic.stage,
    code: diagnostic.code,
    httpStatus: diagnostic.httpStatus,
    message: diagnostic.message,
  }, {
    stage: "REGISTRY_ARTIFACTS",
    code: "UNEXPECTED_FAILURE",
    httpStatus: undefined,
    message: "UNEXPECTED_FAILURE",
  });
  assert.equal(JSON.stringify(diagnostic).includes("PRIVATE_"), false);
});

test("known admin authentication rejection remains distinguishable from technical failures", () => {
  const diagnostic = createValuationCatalogDiagnostic("ADMIN_AUTH", new Error("UNAUTHORIZED"));
  assert.equal(diagnostic.code, "ADMIN_UNAUTHORIZED");
});

test("predefined GitHub configuration codes and safe Registry HTTP statuses are retained", () => {
  const allowlist = createValuationCatalogDiagnostic("GITHUB_VALUATION_READ", {
    code: "IMMUTABLE_REPOSITORY_ALLOWLIST_MISSING",
    message: "IMMUTABLE_REPOSITORY_ALLOWLIST_MISSING",
  });
  const registry = createValuationCatalogQueryDiagnostic("REGISTRY_ARTIFACTS", {
    message: "opaque Registry failure",
    status: 503,
  });

  assert.deepEqual([allowlist.code, allowlist.stage], ["GITHUB_ALLOWLIST_MISSING", "GITHUB_VALUATION_READ"]);
  assert.deepEqual([registry.code, registry.stage, registry.httpStatus], [
    "REGISTRY_QUERY_FAILED", "REGISTRY_ARTIFACTS", 503,
  ]);
});

test("catalog keeps verified candidates and reports candidate-local failures as a partial result", async () => {
  const result = await collectValuationCatalogCandidates(["verified", "bad-projection", "bad-integrity"], async candidate => {
    if (candidate === "bad-projection") {
      throw new ValuationCatalogDiagnosticError("VALUATION_PROJECTION", "ARTIFACT_PROJECTION_FAILED");
    }
    if (candidate === "bad-integrity") {
      throw new ValuationCatalogDiagnosticError("VALUATION_INTEGRITY", "ARTIFACT_INTEGRITY_FAILED");
    }
    return { artifactId: "synthetic-verified-artifact" };
  }, candidate => `synthetic:${candidate}`);

  assert.deepEqual(result, {
    items: [{ artifactId: "synthetic-verified-artifact" }],
    candidateCount: 3,
    rejectedCount: 2,
    rejectedCandidates: [
      { candidateId: "synthetic:bad-projection", stage: "VALUATION_PROJECTION", code: "ARTIFACT_PROJECTION_FAILED" },
      { candidateId: "synthetic:bad-integrity", stage: "VALUATION_INTEGRITY", code: "ARTIFACT_INTEGRITY_FAILED" },
    ],
    rejections: [
      { stage: "VALUATION_INTEGRITY", code: "ARTIFACT_INTEGRITY_FAILED", count: 1 },
      { stage: "VALUATION_PROJECTION", code: "ARTIFACT_PROJECTION_FAILED", count: 1 },
    ],
  });
});

test("catalog reports a rejected-only result as non-empty coverage", async () => {
  const result = await collectValuationCatalogCandidates(["bad"], async () => {
    throw new ValuationCatalogDiagnosticError("VALUATION_PROJECTION", "ARTIFACT_PROJECTION_FAILED");
  }, candidate => `synthetic:${candidate}`);

  assert.deepEqual(result, {
    items: [],
    candidateCount: 1,
    rejectedCount: 1,
    rejectedCandidates: [
      { candidateId: "synthetic:bad", stage: "VALUATION_PROJECTION", code: "ARTIFACT_PROJECTION_FAILED" },
    ],
    rejections: [{ stage: "VALUATION_PROJECTION", code: "ARTIFACT_PROJECTION_FAILED", count: 1 }],
  });
  assert.deepEqual(valuationCatalogCompleteness(result), {
    state: "REJECTED_ALL", acceptedCount: 0, candidateCount: 1, rejectedCount: 1,
    rejectedCandidates: [
      { candidateId: "synthetic:bad", stage: "VALUATION_PROJECTION", code: "ARTIFACT_PROJECTION_FAILED" },
    ],
    rejections: [{ stage: "VALUATION_PROJECTION", code: "ARTIFACT_PROJECTION_FAILED", count: 1 }],
  });
});

test("catalog completeness expresses the accepted coverage, including the 2 of 34 replay", () => {
  assert.deepEqual(valuationCatalogCompleteness({
    items: [{ id: "asm" }, { id: "adyen" }], candidateCount: 34, rejectedCount: 32,
    rejectedCandidates: Array.from({ length: 32 }, (_, index) => ({
      candidateId: `synthetic:rejected-${index}`, stage: "VALUATION_PROJECTION" as const,
      code: "ARTIFACT_PROJECTION_FAILED" as const,
    })),
    rejections: [
      { stage: "VALUATION_INTEGRITY", code: "ARTIFACT_INTEGRITY_FAILED", count: 11 },
      { stage: "VALUATION_PROJECTION", code: "ARTIFACT_PROJECTION_FAILED", count: 21 },
    ],
  }), {
    state: "PARTIAL", acceptedCount: 2, candidateCount: 34, rejectedCount: 32,
    rejectedCandidates: Array.from({ length: 32 }, (_, index) => ({
      candidateId: `synthetic:rejected-${index}`, stage: "VALUATION_PROJECTION" as const,
      code: "ARTIFACT_PROJECTION_FAILED" as const,
    })),
    rejections: [
      { stage: "VALUATION_INTEGRITY", code: "ARTIFACT_INTEGRITY_FAILED", count: 11 },
      { stage: "VALUATION_PROJECTION", code: "ARTIFACT_PROJECTION_FAILED", count: 21 },
    ],
  });
});

test("catalog collection does not recover from Registry, auth, or unknown failures", async () => {
  await assert.rejects(
    collectValuationCatalogCandidates(["invalid"], async () => {
      throw new ValuationCatalogDiagnosticError("REGISTRY_ARTIFACTS", "REGISTRY_QUERY_FAILED");
    }, candidate => candidate),
    { stage: "REGISTRY_ARTIFACTS", code: "REGISTRY_QUERY_FAILED" },
  );
  await assert.rejects(
    collectValuationCatalogCandidates(["unauthorized"], async () => {
      throw new ValuationCatalogDiagnosticError("ADMIN_AUTH", "ADMIN_UNAUTHORIZED");
    }, candidate => candidate),
    { stage: "ADMIN_AUTH", code: "ADMIN_UNAUTHORIZED" },
  );
  await assert.rejects(
    collectValuationCatalogCandidates(["wrong-environment"], async () => {
      throw new ValuationCatalogDiagnosticError("VERCEL_GUARD", "ENVIRONMENT_NOT_AUTHORIZED");
    }, candidate => candidate),
    { stage: "VERCEL_GUARD", code: "ENVIRONMENT_NOT_AUTHORIZED" },
  );
  await assert.rejects(
    collectValuationCatalogCandidates(["unknown"], async () => { throw new Error("unexpected"); }, candidate => candidate),
    /unexpected/,
  );
});

test("catalog collection requires a candidate-local stage and code pair to recover", async () => {
  const recoverable = [
    ["GITHUB_MANIFEST_READ", "GITHUB_LOCATION_INVALID", undefined],
    ["GITHUB_VALUATION_READ", "GITHUB_OBJECT_TOO_LARGE", undefined],
    ["MANIFEST_INTEGRITY", "MANIFEST_INTEGRITY_FAILED", undefined],
    ["VALUATION_INTEGRITY", "ARTIFACT_INTEGRITY_FAILED", undefined],
    ["ARTIFACT_JSON_PARSE", "ARTIFACT_JSON_INVALID", undefined],
    ["VALUATION_PROJECTION", "ARTIFACT_PROJECTION_FAILED", undefined],
  ] as const;

  for (const [stage, code, httpStatus] of recoverable) {
    const result = await collectValuationCatalogCandidates([`${stage}:${code}`], async () => {
      throw new ValuationCatalogDiagnosticError(stage, code, httpStatus);
    }, candidate => candidate);
    assert.equal(result.rejectedCount, 1, `${stage}/${code} should reject only its candidate`);
  }

  const blocking = [
    ["GITHUB_MANIFEST_READ", "GITHUB_ALLOWLIST_MISSING", undefined],
    ["GITHUB_VALUATION_READ", "GITHUB_ALLOWLIST_INVALID", undefined],
    ["GITHUB_MANIFEST_READ", "GITHUB_TOKEN_MISSING", undefined],
    ["GITHUB_VALUATION_READ", "GITHUB_REPOSITORY_NOT_ALLOWED", undefined],
    ["GITHUB_MANIFEST_READ", "GITHUB_FETCH_FAILED", undefined],
    // GitHub may mask private-repository permissions as a 404.
    ["GITHUB_VALUATION_READ", "GITHUB_HTTP_ERROR", 404],
    ["GITHUB_VALUATION_READ", "GITHUB_HTTP_ERROR", 401],
    ["GITHUB_MANIFEST_READ", "GITHUB_HTTP_ERROR", 403],
    ["GITHUB_VALUATION_READ", "GITHUB_HTTP_ERROR", 500],
    ["GITHUB_VALUATION_READ", "UNEXPECTED_FAILURE", undefined],
    // A candidate-local code at the wrong stage is still a blocking failure.
    ["VALUATION_INTEGRITY", "ARTIFACT_JSON_INVALID", undefined],
    ["ARTIFACT_JSON_PARSE", "ARTIFACT_PROJECTION_FAILED", undefined],
  ] as const;

  for (const [stage, code, httpStatus] of blocking) {
    await assert.rejects(
      collectValuationCatalogCandidates([`${stage}:${code}`], async () => {
        throw new ValuationCatalogDiagnosticError(stage, code, httpStatus);
      }, candidate => candidate),
      { stage, code, httpStatus },
      `${stage}/${code} should abort collection`,
    );
  }
});
