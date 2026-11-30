import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { LatestImportGuard } from "../lib/orotitan-equity/v3/operational-import";
import {
  assertManifestInputs,
  assertManifestOutputs,
  PublishedDossierError,
  publishedDossierCompany,
} from "../lib/orotitan-equity/v3/published-investment-dossier-v2";
import { privateInvestmentDossierResponse } from "../lib/orotitan-equity/v3/published-investment-dossier-response";
import { verifyRegisteredArtifactBytes, type ArtifactRow } from "../lib/orotitan-equity/v3/pilotage-trusted-loader-v3-1";

const runId = "11111111-1111-4111-8111-111111111111";
const artifactId = "22222222-2222-4222-8222-222222222222";
const bytes = new TextEncoder().encode("synthetic dossier source; no financial data");
const sha256 = createHash("sha256").update(bytes).digest("hex");
const gitBlobSha = createHash("sha1").update(Buffer.from(`blob ${bytes.byteLength}\0`)).update(bytes).digest("hex");

function artifact(overrides: Partial<ArtifactRow> = {}): ArtifactRow {
  return {
    artifact_id: artifactId,
    version: 2,
    run_id: runId,
    stage_code: "DEEP_DIVE",
    artifact_type: "VALUATION_ARTIFACT",
    authority_class: "AUTHORITATIVE_STAGE_OUTPUT",
    authority_state: "AUTHORITATIVE",
    artifact_status: "SEALED",
    availability_state: "AVAILABLE",
    media_type: "application/json",
    size_bytes: bytes.byteLength,
    hash_algorithm: "SHA-256",
    content_sha256: sha256,
    storage_backend: "PRIVATE_GITHUB",
    storage_uri: "github://private/repo@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/path.json",
    github_repository: "private/repo",
    github_path: "path.json",
    github_commit_sha: "a".repeat(40),
    github_blob_sha: gitBlobSha,
    manifest_artifact_id: "33333333-3333-4333-8333-333333333333",
    manifest_version: 1,
    ...overrides,
  };
}

function manifestOutput(row: ArtifactRow) {
  return {
    artifact_id: row.artifact_id,
    version: row.version,
    artifact_type: row.artifact_type,
    content_sha256: row.content_sha256,
    authority_class: row.authority_class,
    media_type: row.media_type,
    size_bytes: row.size_bytes,
  };
}

test("P2 published dossier selection only accepts ASM International and Adyen", () => {
  assert.equal(publishedDossierCompany("asm-international"), "asm-international");
  assert.equal(publishedDossierCompany("adyen"), "adyen");
  for (const invalid of ["schneider-electric", "../adyen", "", "ASM International"]) {
    assert.equal(publishedDossierCompany(invalid), null);
  }
});

test("P2 manifest inputs resolve by same run, exact version and hash; only the recorded V2 alias is allowed", () => {
  const row = artifact({ artifact_type: "FULL_PRECISION_VALUATION_INPUTS" });
  const manifest = { input_artifacts: [{
    artifact_id: row.artifact_id,
    version: row.version,
    artifact_type: "VALUATION_FULL_PRECISION_INPUTS",
    content_sha256: row.content_sha256,
  }] };
  assert.doesNotThrow(() => assertManifestInputs(manifest, { run_id: runId }, [row]));

  assert.throws(() => assertManifestInputs(manifest, { run_id: "44444444-4444-4444-8444-444444444444" }, [row]),
    (error: unknown) => error instanceof PublishedDossierError && error.code === "DOSSIER_MANIFEST_INPUT_NOT_REGISTERED_IN_RUN");
  assert.throws(() => assertManifestInputs({ input_artifacts: [{ ...manifest.input_artifacts[0], content_sha256: "0".repeat(64) }] },
    { run_id: runId }, [row]), (error: unknown) => error instanceof PublishedDossierError && error.code === "DOSSIER_MANIFEST_INPUT_NOT_REGISTERED_IN_RUN");
  assert.throws(() => assertManifestInputs({ input_artifacts: [{ ...manifest.input_artifacts[0], artifact_type: "UNRELATED_TYPE" }] },
    { run_id: runId }, [row]), (error: unknown) => error instanceof PublishedDossierError && error.code === "DOSSIER_MANIFEST_INPUT_TYPE_MISMATCH");
});

test("P2 active manifest output set must match registered output identity and hash", () => {
  const row = artifact();
  const manifest = {
    manifest_id: "33333333-3333-4333-8333-333333333333",
    manifest_kind: "FINAL",
    run_id: runId,
    stage: "DEEP_DIVE",
    stage_status: "COMPLETE",
    output_artifacts: [manifestOutput(row)],
  };
  assert.doesNotThrow(() => assertManifestOutputs(manifest, artifact({
    artifact_id: manifest.manifest_id,
    artifact_type: "DEEP_DIVE_STAGE_MANIFEST",
  }), [row]));
  assert.throws(() => assertManifestOutputs({ ...manifest, output_artifacts: [manifestOutput({ ...row, content_sha256: "0".repeat(64) })] },
    artifact({ artifact_id: manifest.manifest_id, artifact_type: "DEEP_DIVE_STAGE_MANIFEST" }), [row]),
  (error: unknown) => error instanceof PublishedDossierError && error.code === "DOSSIER_MANIFEST_OUTPUT_REFERENCE_MISMATCH");
});

test("P2 reuses exact size, SHA-256 and Git blob verification before source bytes are used", () => {
  const row = artifact();
  assert.doesNotThrow(() => verifyRegisteredArtifactBytes(row, bytes));
  const altered = bytes.slice();
  altered[0] ^= 1;
  assert.throws(() => verifyRegisteredArtifactBytes(row, altered));
  assert.throws(() => verifyRegisteredArtifactBytes(row, bytes.slice(1)));
});

test("P2 stale dossier responses cannot become current after a company selection changes", async () => {
  const guard = new LatestImportGuard();
  const oldSelection = guard.begin();
  let release!: (company: string) => void;
  const delayed = new Promise<string>(resolve => { release = resolve; });
  const oldResponse = delayed.then(company => guard.isCurrent(oldSelection) ? company : null);
  guard.begin(); // Selecting another company invalidates the pending response.
  release("ASM International");
  assert.equal(await oldResponse, null);
});

test("P2 dossier endpoint authenticates before loading and always sends private no-store headers", async () => {
  let reads = 0;
  const unauthorized = await privateInvestmentDossierResponse({
    company: "adyen",
    isAuthenticated: async () => false,
    load: async () => { reads += 1; return { private: true }; },
  });
  assert.equal(unauthorized.status, 401);
  assert.equal(unauthorized.headers.get("cache-control"), "private, no-store, max-age=0");
  assert.equal(unauthorized.headers.get("vary"), "Cookie");
  assert.equal(reads, 0);

  const privateError = new PublishedDossierError("PRIVATE_SOURCE_READ_FAILED");
  privateError.message += ": secret token and provider response";
  const originalError = console.error;
  console.error = () => undefined;
  try {
    const unavailable = await privateInvestmentDossierResponse({
      company: "adyen",
      isAuthenticated: async () => true,
      load: async () => { throw privateError; },
    });
    assert.equal(unavailable.status, 503);
    assert.equal(unavailable.headers.get("cache-control"), "private, no-store, max-age=0");
    const errorBody = await unavailable.text();
    assert.deepEqual(JSON.parse(errorBody), { error: "PRIVATE_SOURCE_READ_FAILED" });
    assert.doesNotMatch(errorBody, /secret token|provider response/);
  } finally {
    console.error = originalError;
  }

  const invalidCompany = await privateInvestmentDossierResponse({
    company: "../arbitrary-company",
    isAuthenticated: async () => true,
    load: async () => { throw new PublishedDossierError("COMPANY_NOT_ALLOWED"); },
  });
  assert.equal(invalidCompany.status, 404);
  assert.equal(invalidCompany.headers.get("cache-control"), "private, no-store, max-age=0");
});
