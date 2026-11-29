import test from "node:test";
import assert from "node:assert/strict";
import type { ArtifactRow, StageRow } from "../lib/orotitan-equity/v3/pilotage-trusted-loader-v3-1";
import {
  projectValuationCatalogEntry,
  requireValuationCatalogEntry,
  isProductionRegistryReadAllowed,
  type CatalogRunRow,
  type CatalogStageRow,
} from "../lib/orotitan-equity/v3/valuation-artifact-catalog-v1";

test("Production Registry catalog reads require Screener project identity and production environment", () => {
  const screenerProjectId = "prj_QcAsJTaDFVFVgrF2kMeC2vVftmhp";
  const vnextProjectId = "prj_Lu6abXtf1EPpkOKAtHTmzVcjbImW";

  assert.equal(isProductionRegistryReadAllowed("production", screenerProjectId), true);
  assert.equal(isProductionRegistryReadAllowed("production", vnextProjectId), false, "VNext Production is denied");
  assert.equal(isProductionRegistryReadAllowed("preview", vnextProjectId), false, "VNext Preview is denied");
  assert.equal(isProductionRegistryReadAllowed("preview", screenerProjectId), false);
  assert.equal(isProductionRegistryReadAllowed("production", undefined), false, "missing project identity is denied");
  assert.equal(isProductionRegistryReadAllowed("production", ""), false);
  assert.equal(isProductionRegistryReadAllowed("development", screenerProjectId), false);
  assert.equal(isProductionRegistryReadAllowed(undefined, screenerProjectId), false);
});

const runId = "20000000-0000-4000-8000-000000000001";
const artifactId = "20000000-0000-4000-8000-000000000002";
const manifestId = "20000000-0000-4000-8000-000000000003";
const sha = "a".repeat(64);
const commit = "b".repeat(40);
const blob = "c".repeat(40);
const path = "artifacts/test/valuation.json";

function artifact(id: string, type: string, manifest: string | null, manifestVersion: number | null, version = 2): ArtifactRow {
  return {
    artifact_id: id, version, run_id: runId, stage_code: "DEEP_DIVE", artifact_type: type,
    authority_class: "AUTHORITATIVE_STAGE_OUTPUT", artifact_status: "SEALED", authority_state: "AUTHORITATIVE",
    availability_state: "AVAILABLE", media_type: "application/json", size_bytes: 12,
    hash_algorithm: "SHA-256", content_sha256: sha, storage_backend: "PRIVATE_GITHUB",
    storage_uri: `github://robzer13/real-orotitan@${commit}/${path}`, github_repository: "robzer13/real-orotitan",
    github_path: path, github_commit_sha: commit, github_blob_sha: blob,
    manifest_artifact_id: manifest, manifest_version: manifestVersion,
  };
}

function fixture(payload?: Record<string, unknown>) {
  const valuation = artifact(artifactId, "VALUATION_ARTIFACT", manifestId, 1);
  const manifestArtifact = artifact(manifestId, "DEEP_DIVE_STAGE_MANIFEST", null, null, 1);
  const run: CatalogRunRow = {
    run_id: runId, issuer_id: "issuer", security_id: null, dossier_id: null, baseline_snapshot_id: null,
    canonical_mode: "ANALYZE", run_type: "INITIAL", run_status: "PUBLISHED", current_stage: "INTEGRATION",
    data_cutoff: "2026-11-01", process_version: "2.0", pilotage_contract_version: "2.0",
    contract_pins: {}, contract_set_sha256: sha, state_version: 9, published_at: "2026-11-02T10:00:00Z",
    issuer_name: "Synthetic Issuer",
  };
  const stage: CatalogStageRow = {
    run_id: runId, stage_code: "DEEP_DIVE", stage_revision: 3, stage_contract_name: "DEEP_DIVE_V2",
    stage_contract_version: "2", stage_contract_sha256: sha, lifecycle_status: "COMPLETE",
    handoff_gate_name: "READY_FOR_INTEGRATION", handoff_gate_state: "YES",
    active_manifest_artifact_id: manifestId, active_manifest_version: 1, active_manifest_kind: "FINAL",
    blocker_summary: [], state_version: 3,
  } as StageRow & CatalogStageRow;
  const manifest = {
    manifest_id: manifestId, manifest_kind: "FINAL", run_id: runId, stage: "DEEP_DIVE",
    stage_revision: 3, stage_status: "COMPLETE",
    handoff_gate: { name: "READY_FOR_INTEGRATION", state: "YES" },
    output_artifacts: [{
      artifact_id: artifactId, version: 2, artifact_type: "VALUATION_ARTIFACT",
      content_sha256: sha, authority_class: "AUTHORITATIVE_STAGE_OUTPUT", media_type: "application/json", size_bytes: 12,
      storage_ref: { backend: "PRIVATE_GITHUB", repository: "robzer13/real-orotitan", path,
        commit_sha: commit, blob_sha: blob, storage_uri: valuation.storage_uri },
    }],
  };
  return {
    run, stage, artifact: valuation, manifestArtifact, manifest,
    artifactJson: payload ?? {
      artifact_type: "VALUATION_ARTIFACT", version: 2, run_id: runId, stage: "DEEP_DIVE",
      data_cutoff: run.data_cutoff,
      intrinsic_value_per_share_eur: {
        bear: { min: 80.125, max: 91.5 }, base: { min: 110.25, max: 125.75 }, bull: { min: 140, max: 165 },
      },
      primary_expected_return_pct_pa: { min: 8.125, max: 12.25 },
      mature_normalization_return_pct_pa: { min: 6.1, max: 9.75 },
      same_multiple_diagnostic_pct_pa: { min: 3.01, max: 5.4 },
      price_ladder: { required_return_h: 12.5, strong: 15, exceptional: 20,
        price_h_eur: { min: 71.125, max: 75.5 }, price_strong_eur: { min: 66, max: 70.2 } },
      reference_price_eur: 100.125, reference_price_date: "2026-11-01",
      valuation_reliability: "MEDIUM", horizon_years: 7.5,
      artifact: { artifact_id: artifactId, version: 2 },
    },
  };
}

test("catalog projects only a published run with an active final manifest and exact output reference", () => {
  const entry = projectValuationCatalogEntry(fixture());
  assert.ok(entry);
  assert.deepEqual(entry.scenarios.map(row => row.value), ["80,13 € – 91,50 €", "110,25 € – 125,75 €", "140,00 € – 165,00 €"]);
  assert.equal(entry.ranges.find(row => row.label.startsWith("Rendement attendu principal"))?.value, "8,125 % – 12,25 %");
  assert.equal(entry.referencePrice, "100,13 € · 2026-11-01");
  assert.deepEqual(entry.entryPrices, [
    { label: "Prix d’entrée · H (12,5 %)", value: "71,13 € – 75,50 €" },
    { label: "Prix d’entrée · Fort (15 %)", value: "66,00 € – 70,20 €" },
  ]);
  assert.equal(entry.reliability, "MEDIUM");
  assert.equal(entry.horizon, "7,5 ans");
  assert.equal(entry.limitations, null);
  assert.equal(entry.artifactVersion, 2);
});

test("reference prices use the declared EUR, USD, or CHF currency without conversion", () => {
  const cases = [
    { currency: "EUR", expected: "100,13 € · 2026-11-01" },
    { currency: "USD", expected: "100,13 $US · 2026-11-01" },
    { currency: "CHF", expected: "100,13 CHF · 2026-11-01" },
  ];

  for (const { currency, expected } of cases) {
    const input = fixture();
    input.artifactJson.reference_price = { value: 100.125, currency, date: "2026-11-01" };
    const entry = projectValuationCatalogEntry(input);
    assert.ok(entry);
    assert.equal(entry.referencePrice, expected, `${currency} reference price`);
  }
});

test("structured reference prices without a supported declared currency are omitted with their date", () => {
  for (const reference_price of [
    { value: 100.125, date: "2026-11-01" },
    { value: 100.125, currency: "GBP", date: "2026-11-01" },
  ]) {
    const input = fixture();
    input.artifactJson.reference_price = reference_price;
    const entry = projectValuationCatalogEntry(input);
    assert.ok(entry);
    assert.equal(entry.referencePrice, null);
  }
});

test("catalog rejects a non-published run, non-authoritative artifact and inactive manifest", () => {
  const notPublished = fixture();
  notPublished.run.run_status = "ACTIVE";
  assert.equal(projectValuationCatalogEntry(notPublished), null);

  const nonAuthoritative = fixture();
  nonAuthoritative.artifact.authority_state = "NON_AUTHORITATIVE";
  assert.equal(projectValuationCatalogEntry(nonAuthoritative), null);

  const inactive = fixture();
  inactive.stage.active_manifest_version = 2;
  assert.equal(projectValuationCatalogEntry(inactive), null);
});

test("catalog rejects mismatched manifest bytes, valuation identity, or handoff", () => {
  const wrongManifest = fixture();
  (wrongManifest.manifest.output_artifacts[0].storage_ref as { commit_sha: string }).commit_sha = "d".repeat(40);
  assert.equal(projectValuationCatalogEntry(wrongManifest), null);

  const wrongCutoff = fixture({ artifact_type: "VALUATION_ARTIFACT", version: 2, run_id: runId,
    stage: "DEEP_DIVE", data_cutoff: "2026-10-31", intrinsic_value_per_share_eur: {
      bear: { min: 1, max: 2 }, base: { min: 3, max: 4 }, bull: { min: 5, max: 6 },
    } });
  assert.equal(projectValuationCatalogEntry(wrongCutoff), null);

  const noHandoff = fixture();
  (noHandoff.manifest.handoff_gate as { state: string }).state = "NO";
  assert.equal(projectValuationCatalogEntry(noHandoff), null);
});

test("an invalid active artifact raises an integrity error instead of becoming an empty catalog result", () => {
  const source = fixture();
  source.artifactJson.data_cutoff = "different-cutoff";
  assert.throws(() => requireValuationCatalogEntry(source), { message: "REGISTRY_CATALOG_ARTIFACT_INTEGRITY_FAILED" });
});

test("legacy manifest identity tuples remain bound to independently verified Registry locators", () => {
  const legacy = fixture();
  Reflect.deleteProperty(legacy.manifest.output_artifacts[0], "storage_ref");
  assert.ok(projectValuationCatalogEntry(legacy));

  const mismatchedLegacy = fixture();
  Reflect.deleteProperty(mismatchedLegacy.manifest.output_artifacts[0], "storage_ref");
  mismatchedLegacy.manifest.output_artifacts[0].content_sha256 = "e".repeat(64);
  assert.equal(projectValuationCatalogEntry(mismatchedLegacy), null);
});

test("catalog supports the legacy V2 point scenario shape without coercing source strings", () => {
  const source = fixture({
    artifact_type: "VALUATION_ARTIFACT", version: 2, run_id: runId, stage: "DEEP_DIVE",
    data_cutoff: "2026-11-01", intrinsic_value_eur: {
      bear: "EUR 80", base: "EUR 100", bull: "EUR 120",
    }, required_return_h_pct: "15.125", valuation_reliability: "HIGH",
    limitations: ["Synthetic limitation"],
    price_ladder_eur: { required_return_h: "EUR 75", strong_return: "EUR 70", exceptional_return: "EUR 65" },
  });
  const entry = projectValuationCatalogEntry(source);
  assert.ok(entry);
  assert.deepEqual(entry.scenarios.map(row => row.value), ["80,00 €", "100,00 €", "120,00 €"]);
  assert.deepEqual(entry.entryPrices, [
    { label: "Prix d’entrée · H (15,125 %)", value: "75,00 €" },
    { label: "Prix d’entrée · Fort", value: "70,00 €" },
    { label: "Prix d’entrée · Exceptionnel", value: "65,00 €" },
  ]);
  assert.equal(entry.reliability, "HIGH");
  assert.deepEqual(entry.limitations, ["Synthetic limitation"]);
});

test("source percentage point strings keep their precision and render as percentages", () => {
  const source = fixture({
    artifact_type: "VALUATION_ARTIFACT", version: 2, run_id: runId, stage: "DEEP_DIVE",
    data_cutoff: "2026-11-01", intrinsic_value_eur: {
      bear: "80.125", base: "100.125", bull: "120.125",
    }, primary_expected_return_pct: "10.12500000000001",
  });
  const entry = projectValuationCatalogEntry(source);
  assert.ok(entry);
  assert.deepEqual(entry.scenarios.map(row => row.value), ["80,13 €", "100,13 €", "120,13 €"]);
  assert.equal(entry.ranges[0].value, "10,12500000000001 %");
});

test("catalog displays limitations supplied as code and summary objects", () => {
  const source = fixture({
    artifact_type: "VALUATION_ARTIFACT", version: 2, run_id: runId, stage: "DEEP_DIVE",
    data_cutoff: "2026-11-01", intrinsic_value_eur: {
      bear: "80", base: "100", bull: "120",
    }, limitations: [{ code: "HISTORICAL_SCOPE", summary: "Synthetic limitation summary" }],
  });
  const entry = projectValuationCatalogEntry(source);
  assert.ok(entry);
  assert.deepEqual(entry.limitations, ["HISTORICAL_SCOPE — Synthetic limitation summary"]);
});

test("catalog distinguishes unreported limitations from an explicit empty list", () => {
  const source = fixture();
  delete source.artifactJson.limitations;
  assert.equal(projectValuationCatalogEntry(source)?.limitations, null);

  source.artifactJson.limitations = [];
  assert.deepEqual(projectValuationCatalogEntry(source)?.limitations, []);
});
