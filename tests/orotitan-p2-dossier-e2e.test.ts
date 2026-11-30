import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import {
  computeContractSetSha256,
  type StageCode,
} from "../lib/orotitan-equity/v1/stage-manifest";
import { RESEARCH_V2_FINAL_OUTPUTS } from "../lib/orotitan-equity/v1/research-required-outputs";
import { loadAndVerifyPublishedInvestmentDossier } from "../lib/orotitan-equity/v3/published-investment-dossier-loader";
import { readPublishedDossierRegistryState } from "../lib/orotitan-equity/v3/published-investment-dossier-registry";
import { PublishedDossierError, publishedDossierCompany } from "../lib/orotitan-equity/v3/published-investment-dossier-v2";
import { privateInvestmentDossierResponse } from "../lib/orotitan-equity/v3/published-investment-dossier-response";
import { alignPublishedValuationRun } from "../lib/orotitan-equity/v3/published-valuation-alignment";
import type { ArtifactRow } from "../lib/orotitan-equity/v3/pilotage-trusted-loader-v3-1";

const ids = {
  run: "10000000-0000-4000-8000-000000000001",
  issuer: "10000000-0000-4000-8000-000000000002",
  security: "10000000-0000-4000-8000-000000000003",
  dossier: "10000000-0000-4000-8000-000000000004",
  snapshot: "10000000-0000-4000-8000-000000000005",
  researchManifest: "10000000-0000-4000-8000-000000000006",
  deepDiveManifest: "10000000-0000-4000-8000-000000000007",
  integrationManifest: "10000000-0000-4000-8000-000000000008",
};
const repo = "robzer13/real-orotitan";
const commit = "c".repeat(40);
const cutoff = "2026-09-15";
const dateStamp = "2026-09-15T12:00:00Z";
const gateName: Record<StageCode, string> = {
  RESEARCH: "READY_FOR_DEEP_DIVE",
  DEEP_DIVE: "READY_FOR_INTEGRATION",
  INTEGRATION: "READY_TO_PUBLISH",
};
const stageContractKey: Record<StageCode, string> = {
  RESEARCH: "research_stage",
  DEEP_DIVE: "deep_dive_stage",
  INTEGRATION: "integration_stage",
};
const finalOutputs: Record<StageCode, readonly string[]> = {
  RESEARCH: RESEARCH_V2_FINAL_OUTPUTS,
  DEEP_DIVE: [
    "DEEP_DIVE_REPORT", "EVIDENCE_LEDGER", "CONFLICT_LEDGER", "CALCULATION_LEDGER",
    "MATERIAL_ASSUMPTION_REGISTER", "ANALYTICAL_BLOCK_OUTPUTS", "CROSS_BLOCK_RECONCILIATION_RECORD",
    "RED_TEAM_PREMORTEM_RECORD", "VALUATION_ARTIFACT", "CERTIFICATION_ARTIFACT",
    "OROTITAN_TERMINAL_GATE_ARTIFACT", "READINESS_NEXT_ACTION_ARTIFACT",
  ],
  INTEGRATION: [
    "CANONICAL_SNAPSHOT_CANDIDATE", "INTEGRATION_MAPPING_RECORD", "SCHEMA_VALIDATION_REPORT",
    "I2_RECONCILIATION_REPORT", "HISTORY_TRANSITION_VALIDATION_REPORT", "I3B_ADMISSION_REPORT",
    "PRE_PUBLICATION_CONTROL_CARD",
  ],
};

function sha256(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}
function gitBlobSha(bytes: Uint8Array): string {
  return createHash("sha1").update(Buffer.from(`blob ${bytes.byteLength}\0`)).update(bytes).digest("hex");
}

function syntheticCanonicalSnapshot(): Record<string, unknown> {
  return {
    snapshot_id: ids.snapshot,
    report_id: "synthetic-v2-report",
    issuer_id: ids.issuer,
    security_id: ids.security,
    execution_mode: "DISCOVER",
    data_lock: {
      data_cutoff: cutoff,
      reference_price: 10,
      reference_price_currency: "EUR",
      reference_price_date: cutoff,
      calculation_date: cutoff,
      last_full_research_date: "NOT_AVAILABLE",
      score_date: "NOT_AVAILABLE",
    },
    versions: {
      report_version: "r2",
      method_version: "m1",
      calculation_version: "c1",
      evidence_ledger_version: "e2",
      method_versions: {
        discovery_version: "d1", moat_version: "m1", runway_version: "r1", roic_version: "roic1",
        fcf_version: "fcf1", valuation_version: "v1", certification_version: "cert1",
      },
    },
    l2_research_fundamentals: {
      discovery_record: {
        discovery_status: "DEEP_DIVE_CANDIDATE",
        discovery_methods: ["S1"],
        archetype_hints: ["A1"],
        attention_state: "HIGH",
        evidence_grade: "E1 OBSERVABLE_ISSUER_EVIDENCE",
        data_sufficiency: "SUFFICIENT",
        hard_kill_status: { "HK-A": "NOT_FOUND", "HK-B": "NOT_FOUND", "HK-C": "NOT_FOUND", "HK-D": "NOT_FOUND", "HK-E": "NOT_FOUND" },
        valuation_sanity: "NOT_ASSESSABLE",
        research_priority: "HIGH",
        watch_type: "NOT_APPLICABLE",
        reactivation_trigger: "NOT_APPLICABLE",
        rejection_reason: "NOT_APPLICABLE",
      },
    },
    traceability: { report_id: "synthetic-v2-report", evidence_ids: ["synthetic-evidence"], calculation_ids: ["synthetic-calculation"] },
    v2_product: {
      classification: {
        issuer_country_code: "US",
        primary_listing_country_code: "US",
        sector: "INFORMATION_TECHNOLOGY",
        industry_group: "CYBERSECURITY",
        business_model_primary: "RECURRING_SUBSCRIPTION",
        business_model_secondary: null,
        economic_exposure_regions: ["GLOBAL"],
        taxonomy_version: "OROTITAN_TAXONOMY_V2.0",
      },
      business_summary: { business_description_short: "Cloud security software sold to enterprises through recurring subscriptions." },
      investment_thesis: {
        quality_case: "Recurring subscription economics support durable cash generation.",
        valuation_case: "Expected return remains sensitive to the entry price.",
        key_risk: "Competitive platform bundling can pressure growth and pricing.",
      },
      portfolio_filters: { pea_eligibility: "NO", pea_eligibility_as_of: cutoff, pea_eligibility_source_ref: "synthetic test" },
    },
  };
}

type Fixture = {
  client: { from: (table: string) => unknown };
  state: {
    reference: Record<string, unknown>;
    identity: { issuer_id: string; display_name: string; legal_name: null };
    run: Record<string, unknown>;
    dossier: Record<string, unknown>;
    snapshot: Record<string, unknown>;
    events: Array<Record<string, unknown>>;
    stages: Array<Record<string, unknown>>;
    artifacts: ArtifactRow[];
  };
  rawRun: Record<string, unknown>;
  bytes: Map<string, Uint8Array>;
  getRunSelect: () => string;
  enablePointerChange: () => void;
};

function makeFixture(): Fixture {
  const snapshotPayload = syntheticCanonicalSnapshot();
  const contractPins: Record<string, Record<string, unknown>> = {};
  for (const [index, key] of ["process", "pilotage", "research_stage", "deep_dive_stage", "integration_stage"].entries()) {
    const name = key === "process" ? "OROTITAN_EXECUTION_PROCESS_V2_FREEZE_V2.0"
      : key === "pilotage" ? "OROTITAN_PILOTAGE_ORCHESTRATION_CONTRACT_V2_FREEZE_V2.0"
        : `OROTITAN_${key.replace("_stage", "").toUpperCase()}_STAGE_CONTRACT_V2_FREEZE_V2.0`;
    contractPins[key] = {
      name,
      version: "2.0",
      content_sha256: String(index + 1).repeat(64),
      locator: {
        backend: "GITHUB_IMMUTABLE",
        repository: "robzer13/indice_nexus",
        path: `contracts/synthetic/${key}.md`,
        commit_sha: commit,
        blob_sha: String(index + 1).repeat(40),
      },
    };
  }
  const contractSetSha256 = computeContractSetSha256(contractPins);
  const rawRun = {
    run_id: ids.run,
    issuer_id: ids.issuer,
    security_id: ids.security,
    dossier_id: ids.dossier,
    baseline_snapshot_id: null,
    canonical_mode: "DISCOVER",
    run_type: "INITIAL" as const,
    run_status: "PUBLISHED",
    current_stage: "INTEGRATION" as const,
    data_cutoff: cutoff,
    process_version: "2.0",
    pilotage_contract_version: "2.0",
    contract_pins: contractPins,
    contract_set_sha256: contractSetSha256,
    state_version: 14,
    published_at: dateStamp,
  };
  const state = {
    reference: {
      issuer_id: ids.issuer,
      issuer_name: "ASM International",
      dossier_id: ids.dossier,
      current_snapshot_id: ids.snapshot,
      run_id: ids.run,
      run_status: "PUBLISHED",
      current_stage: "INTEGRATION",
      canonical_mode: "DISCOVER",
      data_cutoff: cutoff,
      state_version: 14,
      process_version: "2.0",
      pilotage_contract_version: "2.0",
    },
    identity: { issuer_id: ids.issuer, display_name: "ASM International", legal_name: null },
    run: { ...rawRun, issuer_name: "ASM International" },
    dossier: { dossier_id: ids.dossier, issuer_id: ids.issuer, current_snapshot_id: ids.snapshot, active: true },
    snapshot: {
      snapshot_id: ids.snapshot,
      dossier_id: ids.dossier,
      issuer_id: ids.issuer,
      security_id: ids.security,
      report_id: "synthetic-v2-report",
      execution_mode: "DISCOVER",
      data_cutoff: cutoff,
      calculation_date: cutoff,
      report_version: "r2",
      method_version: "m1",
      calculation_version: "c1",
      evidence_ledger_version: "e2",
      contract_version: "04_SCREENER_SCHEMA_V2",
      schema_version: "2.0.0",
      canonical_payload: snapshotPayload,
    },
    events: [{ event_id: "10000000-0000-4000-8000-000000000009", run_id: ids.run, event_type: "PUBLISH_SUCCEEDED", payload: { snapshot_id: ids.snapshot } }],
    stages: [] as Array<Record<string, unknown>>,
    artifacts: [] as ArtifactRow[],
  };
  const bytes = new Map<string, Uint8Array>();
  const manifestIdentity: Record<StageCode, { artifact_id: string; version: number; content_sha256?: string }> = {
    RESEARCH: { artifact_id: ids.researchManifest, version: 1 },
    DEEP_DIVE: { artifact_id: ids.deepDiveManifest, version: 1 },
    INTEGRATION: { artifact_id: ids.integrationManifest, version: 1 },
  };
  let artifactSequence = 20;
  const createRow = (input: {
    artifactId: string;
    type: string;
    stage: StageCode;
    bytes: Uint8Array;
    parentManifestId: string | null;
    manifestId?: string;
    manifestVersion?: number;
  }): ArtifactRow => {
    const path = `runs/${ids.run}/${input.stage.toLowerCase()}/${input.artifactId}.json`;
    const row: ArtifactRow = {
      artifact_id: input.artifactId,
      version: 1,
      run_id: ids.run,
      stage_code: input.stage,
      artifact_type: input.type,
      authority_class: "AUTHORITATIVE_STAGE_OUTPUT",
      authority_state: "AUTHORITATIVE",
      artifact_status: "SEALED",
      availability_state: "AVAILABLE",
      media_type: input.type === "DEEP_DIVE_REPORT" ? "text/markdown" : "application/json",
      size_bytes: input.bytes.byteLength,
      hash_algorithm: "SHA-256",
      content_sha256: sha256(input.bytes),
      storage_backend: "PRIVATE_GITHUB",
      storage_uri: `github://${repo}@${commit}/${path}`,
      github_repository: repo,
      github_path: path,
      github_commit_sha: commit,
      github_blob_sha: gitBlobSha(input.bytes),
      manifest_artifact_id: input.parentManifestId,
      manifest_version: input.parentManifestId ? input.manifestVersion ?? 1 : null,
    };
    bytes.set(row.artifact_id, input.bytes);
    return row;
  };

  for (const [index, stage] of (["RESEARCH", "DEEP_DIVE", "INTEGRATION"] as const).entries()) {
    const contractPin = contractPins[stageContractKey[stage]] as { name: string; version: string; content_sha256: string };
    const manifestId = manifestIdentity[stage].artifact_id;
    state.stages.push({
      run_id: ids.run,
      stage_code: stage,
      stage_revision: 1,
      stage_contract_name: contractPin.name,
      stage_contract_version: "2.0",
      stage_contract_sha256: contractPin.content_sha256,
      lifecycle_status: "COMPLETE",
      handoff_gate_name: gateName[stage],
      handoff_gate_state: "YES",
      active_manifest_artifact_id: manifestId,
      active_manifest_version: 1,
      active_manifest_kind: "FINAL",
      blocker_summary: [],
      state_version: 10 + index,
    });
    const outputRows: ArtifactRow[] = [];
    for (const type of finalOutputs[stage]) {
      const artifactId = `20000000-0000-4000-8000-${String(artifactSequence++).padStart(12, "0")}`;
      const content = type === "CANONICAL_SNAPSHOT_CANDIDATE"
        ? JSON.stringify(snapshotPayload)
        : type === "DEEP_DIVE_REPORT" ? "# Synthetic Deep Dive report\nNo financial data."
          : JSON.stringify({
            artifact_type: type,
            version: 1,
            run_id: ids.run,
            stage,
            stage_revision: 1,
            data_cutoff: cutoff,
            issuer_id: ids.issuer,
            security_id: ids.security,
            dossier_id: ids.dossier,
          });
      outputRows.push(createRow({
        artifactId,
        type,
        stage,
        bytes: new TextEncoder().encode(content),
        parentManifestId: manifestId,
      }));
    }
    const previousStage = index > 0 ? (index === 1 ? "RESEARCH" : "DEEP_DIVE") : null;
    const parentManifests = previousStage ? [{
      manifest_id: manifestIdentity[previousStage].artifact_id,
      version: 1,
      content_sha256: manifestIdentity[previousStage].content_sha256,
    }] : [];
    const rawManifest = {
      manifest_schema_version: "1.0.0",
      manifest_id: manifestId,
      manifest_kind: "FINAL",
      run_id: ids.run,
      stage,
      stage_revision: 1,
      issuer_id: ids.issuer,
      security_id: ids.security,
      dossier_id: ids.dossier,
      canonical_mode: "DISCOVER",
      run_type: "INITIAL",
      data_cutoff: cutoff,
      baseline_snapshot_id: null,
      process_version: "2.0",
      pilotage_contract_version: "2.0",
      contract_pins: contractPins,
      stage_contract: contractPin,
      contract_set_sha256: contractSetSha256,
      input_artifacts: [],
      output_artifacts: outputRows.map(row => ({
        artifact_id: row.artifact_id,
        version: row.version,
        artifact_type: row.artifact_type,
        content_sha256: row.content_sha256,
        authority_class: row.authority_class,
        media_type: row.media_type,
        size_bytes: row.size_bytes,
        storage_ref: {
          backend: row.storage_backend,
          repository: row.github_repository,
          path: row.github_path,
          commit_sha: row.github_commit_sha,
          blob_sha: row.github_blob_sha,
          storage_uri: row.storage_uri,
        },
      })),
      stage_status: "COMPLETE",
      contract_status_code: "COMPLETE",
      handoff_gate: { name: gateName[stage], state: "YES" },
      critical_blockers: [],
      open_material_limitations: [],
      parent_manifests: parentManifests,
      started_at: dateStamp,
      completed_at: dateStamp,
    };
    const manifestBytes = new TextEncoder().encode(JSON.stringify(rawManifest));
    const manifestRow = createRow({
      artifactId: manifestId,
      type: stage === "RESEARCH" ? "RESEARCH_STAGE_MANIFEST" : `${stage}_STAGE_MANIFEST`,
      stage,
      bytes: manifestBytes,
      parentManifestId: null,
    });
    manifestIdentity[stage].content_sha256 = manifestRow.content_sha256;
    state.artifacts.push(manifestRow, ...outputRows);
  }

  let referenceReads = 0;
  let pointerChangeEnabled = false;
  let runSelect = "";
  const client = {
    from(table: string) {
      const filters: Array<[string, string | number]> = [];
      const builder = {
        select(columns: string) { if (table === "orotitan_runs") runSelect = columns; return builder; },
        eq(column: string, value: string | number) { filters.push([column, value]); return builder; },
        order() { return builder; },
        limit() { return builder; },
        range() { return builder; },
        maybeSingle() { return Promise.resolve({ data: rows()[0] ?? null, error: null }); },
        then(resolve?: (value: { data: unknown; error: null }) => unknown, reject?: (reason: unknown) => unknown) {
          return Promise.resolve({ data: rows(), error: null }).then(resolve, reject);
        },
      };
      function rows(): unknown[] {
        let values: unknown[];
        if (table === "orotitan_current_reference_run_v1") {
          referenceReads += 1;
          const reference = pointerChangeEnabled && referenceReads >= 2
            ? { ...state.reference, state_version: state.reference.state_version + 1 }
            : state.reference;
          values = [reference];
        } else if (table === "issuers") values = [state.identity];
        else if (table === "orotitan_runs") values = [Object.fromEntries(Object.entries(state.run).filter(([key]) => key !== "issuer_name"))];
        else if (table === "research_dossiers") values = [state.dossier];
        else if (table === "research_snapshots") values = [state.snapshot];
        else if (table === "orotitan_run_events") values = state.events;
        else if (table === "orotitan_run_stages") values = state.stages;
        else if (table === "orotitan_artifacts") values = state.artifacts;
        else values = [];
        return values.filter(value => filters.every(([key, expected]) =>
          (value as Record<string, unknown>)[key] === expected));
      }
      return builder;
    },
  };
  return {
    client,
    state,
    rawRun,
    bytes,
    getRunSelect: () => runSelect,
    enablePointerChange: () => { pointerChangeEnabled = true; },
  };
}

function rewriteManifestBytes(fixture: Fixture, artifactId: string, transform: (manifest: Record<string, unknown>) => void): void {
  const row = fixture.state.artifacts.find(item => item.artifact_id === artifactId);
  assert.ok(row);
  const existing = fixture.bytes.get(artifactId);
  assert.ok(existing);
  const manifest = JSON.parse(new TextDecoder().decode(existing)) as Record<string, unknown>;
  transform(manifest);
  const bytes = new TextEncoder().encode(JSON.stringify(manifest));
  row.size_bytes = bytes.byteLength;
  row.content_sha256 = sha256(bytes);
  row.github_blob_sha = gitBlobSha(bytes);
  fixture.bytes.set(artifactId, bytes);
}

function setHistoricalManifestShapes(fixture: Fixture): void {
  for (const stage of fixture.state.stages) {
    const manifestId = String(stage.active_manifest_artifact_id);
    for (const row of fixture.state.artifacts.filter(item => item.manifest_artifact_id === manifestId)) {
      row.storage_uri = `github://${repo}@main/${row.github_path}`;
    }
    rewriteManifestBytes(fixture, manifestId, manifest => {
      manifest.manifest_schema_version = stage.stage_code === "DEEP_DIVE" ? "2.0.0" : "1.0.0";
      delete manifest.parent_manifests;
      manifest.open_material_limitations = ["Historical limitation shape"];
      if (manifest.stage_contract && typeof manifest.stage_contract === "object") {
        delete (manifest.stage_contract as Record<string, unknown>).locator;
      }
      if (Array.isArray(manifest.output_artifacts)) {
        for (const output of manifest.output_artifacts) {
          if (output && typeof output === "object") delete (output as Record<string, unknown>).storage_ref;
        }
      }
    });
  }
}

function responseFor(fixture: Fixture, options: { changedBytes?: boolean } = {}) {
  return privateInvestmentDossierResponse({
    company: "asm-international",
    isAuthenticated: async () => true,
    load: async company => {
      const companySlug = publishedDossierCompany(company);
      if (!companySlug) throw new PublishedDossierError("COMPANY_NOT_ALLOWED");
      let reads = 0;
      return loadAndVerifyPublishedInvestmentDossier({
        companySlug,
        readRegistryState: () => readPublishedDossierRegistryState(fixture.client, "ASM International"),
        readBytes: async row => {
          reads += 1;
          const source = fixture.bytes.get(row.artifact_id);
          if (!source) throw new Error("synthetic source is absent");
          if (options.changedBytes && reads === 1) {
            const altered = source.slice();
            altered[0] ^= 1;
            return altered;
          }
          return source;
        },
      });
    },
  });
}

test("P2 full Registry-to-HTTP path returns a verified dossier and enriches the raw run from issuers", async () => {
  const fixture = makeFixture();
  assert.equal(Object.hasOwn(fixture.rawRun, "issuer_name"), false, "Supabase run row has no issuer_name property");
  const state = await readPublishedDossierRegistryState(fixture.client, "ASM International");
  assert.equal(state.run.issuer_name, state.identity.display_name);
  assert.doesNotMatch(fixture.getRunSelect(), /issuer_name/);

  const response = await responseFor(fixture);
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("cache-control"), "private, no-store, max-age=0");
  const body = await response.json() as { companySlug: string; publication: { runId: string; parentManifestLineage: string }; canonicalPayload: Record<string, unknown> };
  assert.equal(body.companySlug, "asm-international");
  assert.equal(body.publication.runId, ids.run);
  assert.equal(body.publication.parentManifestLineage, "COMPLETE");
  assert.equal(body.canonicalPayload.snapshot_id, ids.snapshot);
});

test("P2 historical V1/V2 published manifests remain readable with explicit incomplete lineage", async () => {
  const fixture = makeFixture();
  setHistoricalManifestShapes(fixture);
  const response = await responseFor(fixture);
  assert.equal(response.status, 200);
  const body = await response.json() as { publication: { parentManifestLineage: string } };
  assert.equal(body.publication.parentManifestLineage, "INCOMPLETE");
});

test("P2 historical manifest compatibility remains closed to unknown schema extensions", async () => {
  const fixture = makeFixture();
  setHistoricalManifestShapes(fixture);
  const researchManifestId = String(fixture.state.stages.find(stage => stage.stage_code === "RESEARCH")?.active_manifest_artifact_id);
  rewriteManifestBytes(fixture, researchManifestId, manifest => { manifest.unrecognized_extension = true; });
  const response = await responseFor(fixture);
  assert.equal(response.status, 503);
  assert.deepEqual(await response.json(), { error: "DOSSIER_MANIFEST_CONTRACT_INVALID" });
});

test("P2 historical manifest compatibility rejects a blocked contract status", async () => {
  const fixture = makeFixture();
  setHistoricalManifestShapes(fixture);
  const researchManifestId = String(fixture.state.stages.find(stage => stage.stage_code === "RESEARCH")?.active_manifest_artifact_id);
  rewriteManifestBytes(fixture, researchManifestId, manifest => { manifest.contract_status_code = "BLOCKED"; });
  const response = await responseFor(fixture);
  assert.equal(response.status, 503);
  assert.deepEqual(await response.json(), { error: "DOSSIER_MANIFEST_CONTRACT_INVALID" });
});

test("P2 full path rejects an inconsistent issuer identity", async () => {
  const fixture = makeFixture();
  fixture.state.identity.display_name = "Different issuer";
  const response = await responseFor(fixture);
  assert.equal(response.status, 503);
  assert.deepEqual(await response.json(), { error: "DOSSIER_PROVENANCE_MISMATCH" });
});

test("P2 full path rejects a snapshot linked to another security", async () => {
  const fixture = makeFixture();
  fixture.state.snapshot.security_id = "10000000-0000-4000-8000-000000000099";
  const response = await responseFor(fixture);
  assert.equal(response.status, 503);
  assert.deepEqual(await response.json(), { error: "DOSSIER_PROVENANCE_MISMATCH" });
});

test("P2 full path rejects altered private source bytes before returning any dossier", async () => {
  const fixture = makeFixture();
  const response = await responseFor(fixture, { changedBytes: true });
  assert.equal(response.status, 503);
  assert.deepEqual(await response.json(), { error: "ARTIFACT_BYTES_INTEGRITY_FAILED" });
});

test("P2 full path rejects a Registry pointer state change during source verification", async () => {
  const fixture = makeFixture();
  fixture.enablePointerChange();
  const response = await responseFor(fixture);
  assert.equal(response.status, 503);
  assert.deepEqual(await response.json(), { error: "DOSSIER_REGISTRY_CHANGED_DURING_READ" });
});

test("P2 valuation is classified as current only for the dossier's exact run", () => {
  assert.deepEqual(alignPublishedValuationRun("run-a", "run-a"), {
    status: "MATCHES_CURRENT_DOSSIER", dossierRunId: "run-a", valuationRunId: "run-a",
  });
  assert.deepEqual(alignPublishedValuationRun("run-current", "run-history"), {
    status: "HISTORICAL_OTHER_RUN", dossierRunId: "run-current", valuationRunId: "run-history",
  });
  assert.equal(alignPublishedValuationRun(null, "run-history").status, "DOSSIER_RUN_UNAVAILABLE");
});
