import "server-only";

import { isDeepStrictEqual } from "node:util";
import { requireAdminSession } from "../../auth/admin-session";
import { createServerSupabaseClient } from "../../supabase/server";
import { isProductionRegistryReadAllowed } from "./valuation-artifact-catalog-v1";
import { assertProductionUrl, readServerImmutableArtifactBytes } from "./pilotage-trusted-loader-server";
import {
  publishedDossierCompany,
  PublishedDossierError,
  verifyAndProjectPublishedInvestmentDossier,
  type PublishedDossierEvent,
  type PublishedDossierIdentity,
  type PublishedDossierRecord,
  type PublishedDossierReference,
  type PublishedDossierRun,
  type PublishedDossierSnapshot,
  type PublishedDossierStage,
} from "./published-investment-dossier-v2";
import type { ArtifactRow } from "./pilotage-trusted-loader-v3-1";

const MAX_ARTIFACT_ROWS = 3000;
const ARTIFACT_SELECT = "artifact_id,version,run_id,stage_code,artifact_type,authority_class,artifact_status,authority_state,availability_state,media_type,size_bytes,hash_algorithm,content_sha256,storage_backend,storage_uri,github_repository,github_path,github_commit_sha,github_blob_sha,manifest_artifact_id,manifest_version";

function requireQuery<T>(data: T | null | undefined, error: unknown, code: string): T {
  if (error || data === null || data === undefined) throw new PublishedDossierError(code);
  return data;
}

async function readRegistryState(
  client: ReturnType<typeof createServerSupabaseClient>,
  expectedName: string,
) {
  const refResult = await client.from("orotitan_current_reference_run_v1")
    .select("issuer_id,issuer_name,dossier_id,current_snapshot_id,run_id,run_status,current_stage,canonical_mode,data_cutoff,state_version,process_version,pilotage_contract_version")
    .eq("issuer_name", expectedName).maybeSingle();
  const reference = requireQuery(refResult.data as PublishedDossierReference | null, refResult.error,
    refResult.error ? "REGISTRY_READ_FAILED" : "PUBLISHED_DOSSIER_NOT_AVAILABLE");
  if (!reference.run_id || !reference.dossier_id || !reference.current_snapshot_id) {
    throw new PublishedDossierError("PUBLISHED_DOSSIER_NOT_AVAILABLE");
  }

  const [identityResult, runResult, dossierResult, snapshotResult, eventResult, stageResult, artifactResult] = await Promise.all([
    client.from("issuers").select("issuer_id,display_name,legal_name")
      .eq("issuer_id", reference.issuer_id).maybeSingle(),
    client.from("orotitan_runs")
      .select("run_id,issuer_id,security_id,dossier_id,baseline_snapshot_id,canonical_mode,run_type,run_status,current_stage,data_cutoff,process_version,pilotage_contract_version,contract_pins,contract_set_sha256,state_version,published_at")
      .eq("run_id", reference.run_id).maybeSingle(),
    client.from("research_dossiers").select("dossier_id,issuer_id,current_snapshot_id,active")
      .eq("dossier_id", reference.dossier_id).maybeSingle(),
    client.from("research_snapshots")
      .select("snapshot_id,dossier_id,issuer_id,security_id,report_id,execution_mode,data_cutoff,calculation_date,report_version,method_version,calculation_version,evidence_ledger_version,contract_version,schema_version,canonical_payload")
      .eq("snapshot_id", reference.current_snapshot_id).maybeSingle(),
    client.from("orotitan_run_events").select("event_id,event_type,payload")
      .eq("run_id", reference.run_id).eq("event_type", "PUBLISH_SUCCEEDED").limit(50),
    client.from("orotitan_run_stages")
      .select("run_id,stage_code,stage_revision,stage_contract_name,stage_contract_version,stage_contract_sha256,lifecycle_status,handoff_gate_name,handoff_gate_state,active_manifest_artifact_id,active_manifest_version,active_manifest_kind,blocker_summary,state_version")
      .eq("run_id", reference.run_id).order("stage_code").limit(20),
    client.from("orotitan_artifacts").select(ARTIFACT_SELECT)
      .eq("run_id", reference.run_id).order("artifact_id").order("version").range(0, MAX_ARTIFACT_ROWS),
  ]);

  const identity = requireQuery(identityResult.data as PublishedDossierIdentity | null, identityResult.error, "REGISTRY_READ_FAILED");
  const run = requireQuery(runResult.data as PublishedDossierRun | null, runResult.error, "REGISTRY_READ_FAILED");
  const dossier = requireQuery(dossierResult.data as PublishedDossierRecord | null, dossierResult.error, "REGISTRY_READ_FAILED");
  const snapshot = requireQuery(snapshotResult.data as PublishedDossierSnapshot | null, snapshotResult.error, "REGISTRY_READ_FAILED");
  const events = requireQuery(eventResult.data as PublishedDossierEvent[] | null, eventResult.error, "REGISTRY_READ_FAILED");
  const stages = requireQuery(stageResult.data as PublishedDossierStage[] | null, stageResult.error, "REGISTRY_READ_FAILED");
  const artifacts = requireQuery(artifactResult.data as ArtifactRow[] | null, artifactResult.error, "REGISTRY_READ_FAILED");
  if (artifacts.length >= MAX_ARTIFACT_ROWS) throw new PublishedDossierError("DOSSIER_ARTIFACT_SET_TOO_LARGE");
  return { reference, identity, run, dossier, snapshot, events, stages, artifacts };
}

/** Server-only, Production-only reader. Browser input resolves to a company slug; all Registry and Git coordinates come from the active published pointer. */
export async function loadPublishedInvestmentDossier(companyInput: string) {
  try { await requireAdminSession(); }
  catch { throw new PublishedDossierError("ADMIN_UNAUTHORIZED"); }

  const companySlug = publishedDossierCompany(companyInput);
  if (!companySlug) throw new PublishedDossierError("COMPANY_NOT_ALLOWED");
  if (!isProductionRegistryReadAllowed(process.env.VERCEL_ENV, process.env.VERCEL_PROJECT_ID)) {
    throw new PublishedDossierError("PRODUCTION_REGISTRY_READ_NOT_ALLOWED");
  }

  let client: ReturnType<typeof createServerSupabaseClient>;
  try {
    assertProductionUrl();
    client = createServerSupabaseClient();
  } catch {
    throw new PublishedDossierError("PRODUCTION_REGISTRY_READ_NOT_ALLOWED");
  }

  const expectedName = companySlug === "adyen" ? "Adyen" : "ASM International";
  const state = await readRegistryState(client, expectedName);

  try {
    const dossier = await verifyAndProjectPublishedInvestmentDossier({
      companySlug,
      ...state,
      readBytes: readServerImmutableArtifactBytes,
    });
    const latestState = await readRegistryState(client, expectedName);
    if (!isDeepStrictEqual(state, latestState)) {
      throw new PublishedDossierError("DOSSIER_REGISTRY_CHANGED_DURING_READ");
    }
    return dossier;
  } catch (error) {
    if (error instanceof PublishedDossierError) throw error;
    throw new PublishedDossierError("DOSSIER_INTEGRITY_VERIFICATION_FAILED");
  }
}
