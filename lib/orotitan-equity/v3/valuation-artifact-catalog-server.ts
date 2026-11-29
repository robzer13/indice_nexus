import "server-only";

import { requireAdminSession } from "../../auth/admin-session";
import { createServerSupabaseClient } from "../../supabase/server";
import {
  assertProductionUrl,
  readServerImmutableArtifactBytes,
} from "./pilotage-trusted-loader-server";
import {
  verifyRegisteredArtifactBytes,
  type ArtifactRow,
} from "./pilotage-trusted-loader-v3-1";
import {
  requireValuationCatalogEntry,
  type CatalogRunRow,
  type CatalogStageRow,
  isProductionRegistryReadAllowed,
} from "./valuation-artifact-catalog-v1";
import {
  createValuationCatalogDiagnostic,
  createValuationCatalogQueryDiagnostic,
  collectValuationCatalogCandidates,
  ValuationCatalogDiagnosticError,
  type ValuationCatalogDiagnosticStage,
} from "./valuation-catalog-diagnostics";

const PAGE_SIZE = 200;
const MAX_CANDIDATES = 3000;
const BATCH_SIZE = 50;

type CatalogArtifact = ArtifactRow & {
  manifest_artifact_id: string | null;
  manifest_version: number | null;
};

function batches<T>(items: readonly T[], size: number): T[][] {
  const result: T[][] = [];
  for (let index = 0; index < items.length; index += size) result.push(items.slice(index, index + size));
  return result;
}

async function withCatalogDiagnostic<T>(
  stage: ValuationCatalogDiagnosticStage,
  action: () => Promise<T> | T,
): Promise<T> {
  try { return await action(); }
  catch (error) {
    if (error instanceof ValuationCatalogDiagnosticError) throw error;
    throw createValuationCatalogDiagnostic(stage, error);
  }
}

async function readJson(
  row: CatalogArtifact,
  readStage: "GITHUB_MANIFEST_READ" | "GITHUB_VALUATION_READ",
  integrityStage: "MANIFEST_INTEGRITY" | "VALUATION_INTEGRITY",
): Promise<Record<string, unknown>> {
  const bytes = await withCatalogDiagnostic(readStage, () => readServerImmutableArtifactBytes(row));
  await withCatalogDiagnostic(integrityStage, () => verifyRegisteredArtifactBytes(row, bytes));
  let parsed: unknown;
  try { parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)); }
  catch { throw createValuationCatalogDiagnostic("ARTIFACT_JSON_PARSE", new Error("CATALOG_ARTIFACT_JSON_INVALID")); }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw createValuationCatalogDiagnostic("ARTIFACT_JSON_PARSE", new Error("CATALOG_ARTIFACT_NOT_JSON_OBJECT"));
  }
  return parsed as Record<string, unknown>;
}

function isEligibleRegistryArtifact(row: CatalogArtifact): boolean {
  return row.stage_code === "DEEP_DIVE" && row.artifact_type === "VALUATION_ARTIFACT" &&
    row.authority_class === "AUTHORITATIVE_STAGE_OUTPUT" && row.authority_state === "AUTHORITATIVE" &&
    row.artifact_status === "SEALED" && row.availability_state === "AVAILABLE" &&
    row.storage_backend === "PRIVATE_GITHUB" && row.manifest_artifact_id !== null &&
    Number.isSafeInteger(row.manifest_version) && (row.manifest_version ?? 0) > 0;
}

/** Dynamic, read-only discovery of published and currently active valuation artifacts. */
export async function loadValuationArtifactCatalog() {
  await withCatalogDiagnostic("ADMIN_AUTH", () => requireAdminSession());
  if (!isProductionRegistryReadAllowed(process.env.VERCEL_ENV, process.env.VERCEL_PROJECT_ID)) {
    throw createValuationCatalogDiagnostic("VERCEL_GUARD", new Error("REGISTRY_CATALOG_ENVIRONMENT_NOT_AUTHORIZED"));
  }
  const client = await withCatalogDiagnostic("SUPABASE_CONFIG", () => {
    assertProductionUrl();
    return createServerSupabaseClient();
  });

  const candidates: CatalogArtifact[] = [];
  for (let from = 0; ; from += PAGE_SIZE) {
    const { data, error } = await withCatalogDiagnostic("REGISTRY_ARTIFACTS", () => client.from("orotitan_artifacts")
      .select("artifact_id,version,run_id,stage_code,artifact_type,authority_class,artifact_status,authority_state,availability_state,media_type,size_bytes,hash_algorithm,content_sha256,storage_backend,storage_uri,github_repository,github_path,github_commit_sha,github_blob_sha,manifest_artifact_id,manifest_version")
      .eq("stage_code", "DEEP_DIVE")
      .eq("artifact_type", "VALUATION_ARTIFACT")
      .eq("authority_class", "AUTHORITATIVE_STAGE_OUTPUT")
      .eq("authority_state", "AUTHORITATIVE")
      .eq("artifact_status", "SEALED")
      .eq("availability_state", "AVAILABLE")
      .eq("storage_backend", "PRIVATE_GITHUB")
      .order("run_id", { ascending: true }).order("artifact_id", { ascending: true })
      .order("version", { ascending: true }).range(from, from + PAGE_SIZE - 1));
    if (error) throw createValuationCatalogQueryDiagnostic("REGISTRY_ARTIFACTS", error);
    const rows = (data ?? []) as CatalogArtifact[];
    candidates.push(...rows.filter(isEligibleRegistryArtifact));
    if (candidates.length > MAX_CANDIDATES) {
      throw createValuationCatalogDiagnostic("REGISTRY_ARTIFACTS", new Error("REGISTRY_CATALOG_RESULT_LIMIT_EXCEEDED"));
    }
    if (rows.length < PAGE_SIZE) break;
  }
  if (candidates.length === 0) return {
    items: [], candidateCount: 0, rejectedCount: 0, rejections: [], rejectedCandidates: [],
  };

  const runIds = [...new Set(candidates.map(row => row.run_id))];
  const runs: CatalogRunRow[] = [];
  const stages: CatalogStageRow[] = [];
  const issuerNames = new Map<string, string>();
  for (const batch of batches(runIds, BATCH_SIZE)) {
    const { data: runData, error: runError } = await withCatalogDiagnostic("REGISTRY_RUNS", () => client.from("orotitan_runs")
      .select("run_id,issuer_id,security_id,dossier_id,baseline_snapshot_id,canonical_mode,run_type,run_status,current_stage,data_cutoff,process_version,pilotage_contract_version,contract_pins,contract_set_sha256,state_version,published_at")
      .in("run_id", batch).eq("run_status", "PUBLISHED"));
    if (runError) throw createValuationCatalogQueryDiagnostic("REGISTRY_RUNS", runError);
    runs.push(...((runData ?? []) as CatalogRunRow[]));

    const { data: stageData, error: stageError } = await withCatalogDiagnostic("REGISTRY_STAGES", () => client.from("orotitan_run_stages")
      .select("run_id,stage_code,stage_revision,stage_contract_name,stage_contract_version,stage_contract_sha256,lifecycle_status,handoff_gate_name,handoff_gate_state,active_manifest_artifact_id,active_manifest_version,active_manifest_kind,blocker_summary,state_version")
      .in("run_id", batch).eq("stage_code", "DEEP_DIVE"));
    if (stageError) throw createValuationCatalogQueryDiagnostic("REGISTRY_STAGES", stageError);
    stages.push(...((stageData ?? []) as CatalogStageRow[]));

    const issuerIds = [...new Set(((runData ?? []) as CatalogRunRow[])
      .map(run => run.issuer_id).filter((id): id is string => typeof id === "string"))];
    if (issuerIds.length) {
      const { data: issuers, error: issuerError } = await withCatalogDiagnostic("REGISTRY_ISSUERS", () => client.from("issuers")
        .select("issuer_id,display_name").in("issuer_id", issuerIds));
      if (issuerError) throw createValuationCatalogQueryDiagnostic("REGISTRY_ISSUERS", issuerError);
      for (const issuer of issuers ?? []) {
        if (typeof issuer.issuer_id === "string" && typeof issuer.display_name === "string") {
          issuerNames.set(issuer.issuer_id, issuer.display_name);
        }
      }
    }
  }

  const runMap = new Map(runs.map(run => [run.run_id, {
    ...run, issuer_name: run.issuer_id ? issuerNames.get(run.issuer_id) ?? null : null,
  }]));
  const stageMap = new Map(stages.map(stage => [stage.run_id, stage]));
  const manifestIds = [...new Set(candidates.map(row => row.manifest_artifact_id!).filter(Boolean))];
  const manifestRows: CatalogArtifact[] = [];
  for (const batch of batches(manifestIds, BATCH_SIZE)) {
    const { data, error } = await withCatalogDiagnostic("REGISTRY_MANIFESTS", () => client.from("orotitan_artifacts")
      .select("artifact_id,version,run_id,stage_code,artifact_type,authority_class,artifact_status,authority_state,availability_state,media_type,size_bytes,hash_algorithm,content_sha256,storage_backend,storage_uri,github_repository,github_path,github_commit_sha,github_blob_sha,manifest_artifact_id,manifest_version")
      .in("artifact_id", batch).eq("artifact_type", "DEEP_DIVE_STAGE_MANIFEST"));
    if (error) throw createValuationCatalogQueryDiagnostic("REGISTRY_MANIFESTS", error);
    manifestRows.push(...((data ?? []) as CatalogArtifact[]));
  }
  const manifestIndex = new Map<string, CatalogArtifact[]>();
  for (const row of manifestRows) {
    const key = `${row.artifact_id}:${row.version}`;
    const matches = manifestIndex.get(key) ?? [];
    matches.push(row);
    manifestIndex.set(key, matches);
  }

  const collection = await collectValuationCatalogCandidates(candidates, async artifact => {
    const run = runMap.get(artifact.run_id);
    const stage = stageMap.get(artifact.run_id);
    if (!run?.published_at || !stage || stage.active_manifest_artifact_id !== artifact.manifest_artifact_id ||
        stage.active_manifest_version !== artifact.manifest_version) {
      throw createValuationCatalogDiagnostic("VALUATION_PROJECTION", new Error("REGISTRY_CATALOG_ARTIFACT_INTEGRITY_FAILED"));
    }
    if (manifestIndex.get(`${artifact.manifest_artifact_id}:${artifact.manifest_version}`)?.length !== 1) {
      throw createValuationCatalogDiagnostic("MANIFEST_INTEGRITY", new Error("REGISTRY_CATALOG_MANIFEST_INTEGRITY_FAILED"));
    }
    const matches = manifestIndex.get(`${artifact.manifest_artifact_id}:${artifact.manifest_version}`) ?? [];
    const manifestArtifact = matches[0];
    const [manifest, artifactJson] = await Promise.all([
      readJson(manifestArtifact, "GITHUB_MANIFEST_READ", "MANIFEST_INTEGRITY"),
      readJson(artifact, "GITHUB_VALUATION_READ", "VALUATION_INTEGRITY"),
    ]);
    const entry = await withCatalogDiagnostic("VALUATION_PROJECTION", () => requireValuationCatalogEntry({
      run, stage, artifact, manifestArtifact, manifest, artifactJson,
    }));
    return entry;
  }, artifact => `${artifact.run_id}:${artifact.artifact_id}:v${artifact.version}`);
  collection.items.sort((left, right) =>
    (right.publishedAt ?? "").localeCompare(left.publishedAt ?? "") || left.company.localeCompare(right.company));
  return collection;
}
