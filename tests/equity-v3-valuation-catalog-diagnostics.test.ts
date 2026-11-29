import test from "node:test";
import assert from "node:assert/strict";
import {
  createValuationCatalogDiagnostic,
  createValuationCatalogQueryDiagnostic,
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
