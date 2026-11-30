import { isDeepStrictEqual } from "node:util";
import {
  computeContractSetSha256,
  validateStageManifest,
  type StageCode,
  type StageManifestValidationContext,
} from "../v1/stage-manifest";
import { RESEARCH_V2_FINAL_OUTPUTS } from "../v1/research-required-outputs";
import {
  manifestOutputReferencesArtifact,
  verifyRegisteredArtifactBytes,
  type ArtifactRow,
  type RunRow,
  type StageRow,
} from "./pilotage-trusted-loader-v3-1";
import { validateV2ResearchSnapshotForPersistence } from "./pilotage-v2-bundled-validator";

export const PUBLISHED_DOSSIER_COMPANIES = {
  "asm-international": { issuerName: "ASM International" },
  adyen: { issuerName: "Adyen" },
} as const;

export type PublishedDossierCompanySlug = keyof typeof PUBLISHED_DOSSIER_COMPANIES;
export type PublishedDossierStage = StageRow & {
  active_manifest_artifact_id: string | null;
  active_manifest_version: number | null;
  active_manifest_kind: "CHECKPOINT" | "FINAL" | null;
};
export type PublishedDossierRun = RunRow & {
  run_type: "INITIAL" | "REFRESH" | null;
  published_at: string | null;
  issuer_name: string;
};
export type PublishedDossierSnapshot = {
  snapshot_id: string;
  dossier_id: string;
  issuer_id: string;
  security_id: string;
  report_id: string;
  execution_mode: string;
  data_cutoff: string;
  calculation_date: string;
  report_version: string;
  method_version: string;
  calculation_version: string;
  evidence_ledger_version: string;
  contract_version: string;
  schema_version: string;
  canonical_payload: unknown;
};
export type PublishedDossierReference = {
  issuer_id: string;
  issuer_name: string;
  dossier_id: string;
  current_snapshot_id: string;
  run_id: string;
  run_status: string;
  current_stage: string | null;
  canonical_mode: string;
  data_cutoff: string;
  state_version: number;
  process_version: string;
  pilotage_contract_version: string;
};
export type PublishedDossierIdentity = {
  issuer_id: string;
  display_name: string;
  legal_name: string | null;
};
export type PublishedDossierRecord = {
  dossier_id: string;
  issuer_id: string;
  current_snapshot_id: string | null;
  active: boolean;
};
export type PublishedDossierEvent = {
  event_id: string;
  event_type: string;
  payload: unknown;
};

export type DossierArtifactReference = {
  stage: StageCode;
  artifactType: string;
  artifactId: string;
  version: number;
  mediaType: string;
  sizeBytes: number;
  sha256: string;
  gitBlobSha: string;
  gitCommitSha: string;
  path: string;
  authority: string;
};
export type DossierDocument = DossierArtifactReference & { content: unknown };

export type PublishedInvestmentDossier = {
  company: string;
  companySlug: PublishedDossierCompanySlug;
  publication: {
    runId: string;
    runStateVersion: number;
    currentStage: string | null;
    publishedAt: string;
    currentSnapshotId: string;
    reportId: string;
    cutoff: string;
    calculationDate: string;
    executionMode: string;
    processVersion: string;
    pilotageContractVersion: string;
    schemaVersion: string;
    contractVersion: string;
    authority: "AUTHORITATIVE_PUBLISHED_SNAPSHOT";
    certificationGeneration: "V2_HISTORICAL";
    v3_1Certification: "NOT_REESTABLISHED";
    parentManifestLineage: "COMPLETE" | "INCOMPLETE";
  };
  canonicalPayload: Record<string, unknown>;
  stages: Array<{
    stage: StageCode;
    revision: number;
    contractName: string;
    contractVersion: string;
    lifecycle: string;
    handoffGate: string;
    manifest: DossierArtifactReference;
    artifacts: DossierArtifactReference[];
  }>;
  documents: DossierDocument[];
};

export class PublishedDossierError extends Error {
  constructor(readonly code: string) { super(code); }
}

const STAGE_ORDER: readonly StageCode[] = ["RESEARCH", "DEEP_DIVE", "INTEGRATION"];
const STAGE_MANIFEST_TYPES: Record<StageCode, string> = {
  RESEARCH: "RESEARCH_STAGE_MANIFEST",
  DEEP_DIVE: "DEEP_DIVE_STAGE_MANIFEST",
  INTEGRATION: "INTEGRATION_STAGE_MANIFEST",
};
const STAGE_GATE: Record<StageCode, string> = {
  RESEARCH: "READY_FOR_DEEP_DIVE",
  DEEP_DIVE: "READY_FOR_INTEGRATION",
  INTEGRATION: "READY_TO_PUBLISH",
};
const HISTORICAL_FINAL_OUTPUTS: Record<StageCode, readonly string[]> = {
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
const HISTORICAL_V1_MANIFEST_KEYS = new Set([
  "manifest_schema_version", "manifest_id", "manifest_kind", "run_id", "stage", "stage_revision",
  "issuer_id", "security_id", "dossier_id", "canonical_mode", "run_type", "data_cutoff",
  "baseline_snapshot_id", "process_version", "pilotage_contract_version", "contract_pins",
  "stage_contract", "contract_set_sha256", "input_artifacts", "output_artifacts", "stage_status",
  "contract_status_code", "handoff_gate", "critical_blockers", "open_material_limitations",
  "parent_manifests", "started_at", "completed_at", "entry_path", "fundamentals_route",
  "self_audit", "certification_summary", "created_at", "formal_self_audit", "research_sufficiency",
  "candidate_snapshot_id", "production_current_snapshot_changed", "production_snapshot_persisted",
]);
const HISTORICAL_V2_DEEP_DIVE_MANIFEST_KEYS = new Set([
  ...HISTORICAL_V1_MANIFEST_KEYS,
  "certification", "deterministic_outputs", "execution_phase", "fundamentals_lock",
  "lifecycle_status", "readiness", "ready_for_integration", "valuation_lock",
]);
const HISTORICAL_INPUT_KEYS = new Set(["artifact_id", "artifact_type", "content_sha256", "role", "version"]);
const HISTORICAL_INPUT_ROLES = new Set([
  "ANALYTICAL_LOCK", "AUTHORITATIVE_LEDGER", "CHECKPOINT_INPUT", "RESEARCH_ADMISSION_INPUT",
  "ROUTING_INPUT", "SCORING_INPUT", "VALUATION_INPUT",
]);
const HISTORICAL_OUTPUT_KEYS = new Set([
  "artifact_id", "artifact_type", "authority_class", "content_sha256", "logical_name", "media_type",
  "path", "size_bytes", "storage_ref", "version",
]);
const HISTORICAL_STORAGE_REF_KEYS = new Set(["backend", "path", "repository"]);
const HISTORICAL_PARENT_KEYS = new Set(["artifact_id", "artifact_type", "content_sha256", "manifest_id", "version"]);
const HISTORICAL_STATUS_CODES: Record<StageCode, ReadonlySet<string>> = {
  RESEARCH: new Set(["COMPLETE"]),
  DEEP_DIVE: new Set(["COMPLETE", "COMPLETE_READY_FOR_INTEGRATION", "CERTIFICATION_RECONCILIATION_COMPLETE"]),
  INTEGRATION: new Set(["COMPLETE", "COMPLETE_READY_TO_PUBLISH"]),
};
const DISPLAY_ARTIFACT_TYPES: ReadonlySet<string> = new Set([
  "RESEARCH_SOURCE_MANIFEST",
  "CLASSIFICATION_INPUT_RECORD",
  "CONFLICT_LEDGER",
  "EVIDENCE_LEDGER",
  "INPUT_SUFFICIENCY_ASSESSMENT",
  "MATERIAL_RESEARCH_HYPOTHESIS_REGISTER",
  "RESEARCH_GAP_REGISTER",
  "DEEP_DIVE_REPORT",
  "STRUCTURED_INVESTMENT_THESIS_ARTIFACT",
  "ANALYTICAL_BLOCK_OUTPUTS",
  "MATERIAL_ASSUMPTION_REGISTER",
  "RED_TEAM_PREMORTEM_RECORD",
  "CERTIFICATION_ARTIFACT",
  "OROTITAN_TERMINAL_GATE_ARTIFACT",
  "READINESS_NEXT_ACTION_ARTIFACT",
  "CALCULATION_LEDGER",
  "SCORING_ARTIFACT",
  "SCORING_OUTPUTS",
  "VALUATION_ARTIFACT",
]);
const MAX_ARTIFACTS = 3000;
const MAX_ARTIFACT_BYTES = 35 * 1024 * 1024;
const MAX_DOCUMENT_BYTES = 2 * 1024 * 1024;
const MAX_DOCUMENT_TOTAL_BYTES = 4 * 1024 * 1024;

function object(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function publishedDossierCompany(slug: string): PublishedDossierCompanySlug | null {
  return Object.prototype.hasOwnProperty.call(PUBLISHED_DOSSIER_COMPANIES, slug)
    ? slug as PublishedDossierCompanySlug : null;
}

function requireValue(value: unknown, code: string): asserts value {
  if (!value) throw new PublishedDossierError(code);
}

function same(a: unknown, b: unknown): boolean {
  return isDeepStrictEqual(a, b);
}

function assertPrivateArtifact(row: ArtifactRow, stage: StageCode): void {
  requireValue(row.stage_code === stage && row.authority_class === "AUTHORITATIVE_STAGE_OUTPUT" &&
    row.authority_state === "AUTHORITATIVE" && row.artifact_status === "SEALED" &&
    row.availability_state === "AVAILABLE" && row.storage_backend === "PRIVATE_GITHUB" &&
    row.hash_algorithm === "SHA-256" && row.size_bytes <= MAX_ARTIFACT_BYTES &&
    row.github_repository && row.github_path && row.github_commit_sha && row.github_blob_sha &&
    (row.storage_uri === `github://${row.github_repository}@${row.github_commit_sha}/${row.github_path}` ||
      // Some immutable historical rows retain @main in the display URI. The
      // server reader never follows that URI: it fetches github_commit_sha and
      // verifies the Git blob SHA and registered SHA-256 before use.
      row.storage_uri === `github://${row.github_repository}@main/${row.github_path}` ||
      row.storage_uri === `github://${row.github_repository}/${row.github_path}`),
  "ARTIFACT_REGISTRY_INTEGRITY_FAILED");
}

function verifyPublishedArtifactBytes(row: ArtifactRow, bytes: Uint8Array): void {
  // Legacy Registry rows may carry an @main display URI while also pinning an
  // immutable commit SHA. Verify against that exact commit coordinate; never
  // follow the branch URI, and still require the registered size, SHA-256 and
  // Git blob SHA to match the original bytes.
  const historicalMainUri = `github://${row.github_repository}@main/${row.github_path}`;
  const immutableRow = row.storage_uri === historicalMainUri
    ? { ...row, storage_uri: `github://${row.github_repository}@${row.github_commit_sha}/${row.github_path}` }
    : row;
  verifyRegisteredArtifactBytes(immutableRow, bytes);
}

function parseJsonBytes(bytes: Uint8Array, code: string): unknown {
  let decoded: string;
  try { decoded = new TextDecoder("utf-8", { fatal: true }).decode(bytes); }
  catch { throw new PublishedDossierError(code); }
  try { return JSON.parse(decoded) as unknown; }
  catch { throw new PublishedDossierError(code); }
}

function artifactReference(row: ArtifactRow): DossierArtifactReference {
  return {
    stage: row.stage_code,
    artifactType: row.artifact_type,
    artifactId: row.artifact_id,
    version: row.version,
    mediaType: row.media_type,
    sizeBytes: row.size_bytes,
    sha256: row.content_sha256,
    gitBlobSha: row.github_blob_sha!,
    gitCommitSha: row.github_commit_sha!,
    path: row.github_path!,
    authority: row.authority_state,
  };
}

function validateIdentity(input: {
  companySlug: PublishedDossierCompanySlug;
  reference: PublishedDossierReference;
  identity: PublishedDossierIdentity;
  run: PublishedDossierRun;
  dossier: PublishedDossierRecord;
  snapshot: PublishedDossierSnapshot;
  events: PublishedDossierEvent[];
}): Record<string, unknown> {
  const expectedCompany = PUBLISHED_DOSSIER_COMPANIES[input.companySlug].issuerName;
  const { reference: ref, identity, run, dossier, snapshot, events } = input;
  requireValue(ref.issuer_name === expectedCompany && identity.display_name === expectedCompany &&
    ref.issuer_id === identity.issuer_id && ref.run_id === run.run_id && ref.run_status === "PUBLISHED" &&
    ref.state_version === run.state_version && run.run_status === "PUBLISHED" &&
    run.issuer_name === expectedCompany && run.issuer_id === identity.issuer_id &&
    run.dossier_id === dossier.dossier_id && run.dossier_id === ref.dossier_id &&
    run.security_id !== null && run.data_cutoff === ref.data_cutoff && run.published_at !== null &&
    run.current_stage === ref.current_stage && run.canonical_mode === ref.canonical_mode &&
    dossier.active && dossier.dossier_id === ref.dossier_id && dossier.issuer_id === identity.issuer_id &&
    dossier.current_snapshot_id === ref.current_snapshot_id && snapshot.snapshot_id === ref.current_snapshot_id &&
    snapshot.dossier_id === dossier.dossier_id && snapshot.issuer_id === identity.issuer_id &&
    snapshot.security_id === run.security_id && snapshot.data_cutoff === run.data_cutoff &&
    snapshot.schema_version === "2.0.0" && snapshot.contract_version === "04_SCREENER_SCHEMA_V2" &&
    run.process_version === "2.0" && run.pilotage_contract_version === "2.0" &&
    ref.process_version === run.process_version && ref.pilotage_contract_version === run.pilotage_contract_version,
  "DOSSIER_PROVENANCE_MISMATCH");
  const publicationEvents = events.filter(event => event.event_type === "PUBLISH_SUCCEEDED" &&
    object(event.payload) && event.payload.snapshot_id === snapshot.snapshot_id);
  requireValue(publicationEvents.length === 1, "DOSSIER_PUBLICATION_EVENT_MISMATCH");

  const validation = validateV2ResearchSnapshotForPersistence(snapshot.canonical_payload, dossier.dossier_id);
  requireValue(validation.ok, "DOSSIER_CANONICAL_SNAPSHOT_INVALID");
  const payload = snapshot.canonical_payload;
  requireValue(object(payload) && payload.snapshot_id === snapshot.snapshot_id &&
    payload.issuer_id === identity.issuer_id && payload.security_id === run.security_id &&
    payload.report_id === snapshot.report_id && object(payload.data_lock) &&
    payload.data_lock.data_cutoff === snapshot.data_cutoff,
  "DOSSIER_CANONICAL_SNAPSHOT_IDENTITY_MISMATCH");
  return payload;
}

function validateStageRows(run: PublishedDossierRun, rows: PublishedDossierStage[]): Map<StageCode, PublishedDossierStage> {
  requireValue(rows.length === STAGE_ORDER.length, "DOSSIER_ACTIVE_STAGE_SET_INVALID");
  const index = new Map(rows.map(row => [row.stage_code, row]));
  for (const stageCode of STAGE_ORDER) {
    const row = index.get(stageCode);
    requireValue(row && row.run_id === run.run_id && row.lifecycle_status === "COMPLETE" &&
      row.handoff_gate_state === "YES" && row.handoff_gate_name === STAGE_GATE[stageCode] &&
      row.active_manifest_kind === "FINAL" && row.active_manifest_artifact_id &&
      Number.isSafeInteger(row.active_manifest_version) && (row.active_manifest_version ?? 0) > 0 &&
      row.stage_contract_name === `OROTITAN_${stageCode}_STAGE_CONTRACT_V2_FREEZE_V2.0` &&
      row.stage_contract_version === "2.0",
    "DOSSIER_ACTIVE_STAGE_INVALID");
  }
  return index;
}

function manifestValidationContext(run: PublishedDossierRun, stage: PublishedDossierStage): StageManifestValidationContext {
  return {
    runId: run.run_id,
    stage: stage.stage_code,
    stageRevision: stage.stage_revision,
    issuerId: run.issuer_id,
    securityId: run.security_id,
    dossierId: run.dossier_id,
    canonicalMode: run.canonical_mode,
    runType: run.run_type,
    dataCutoff: run.data_cutoff,
    baselineSnapshotId: run.baseline_snapshot_id,
    processVersion: run.process_version,
    pilotageContractVersion: run.pilotage_contract_version,
    contractSetSha256: run.contract_set_sha256,
    stageContractName: stage.stage_contract_name,
    stageContractVersion: stage.stage_contract_version,
    stageContractSha256: stage.stage_contract_sha256,
  };
}

/**
 * Historical published manifests predate the current strict V1 manifest JSON
 * schema and are not writer inputs. This read-only compatibility check admits
 * only the exact V1/V2 published envelopes needed for this projection; it
 * rechecks run identity, contract pins, FINAL status, handoff and the complete
 * registered output set. It never creates a certification or writer verdict.
 */
function isHistoricalPublishedManifest(
  value: Record<string, unknown>,
  run: PublishedDossierRun,
  stage: PublishedDossierStage,
  manifestRow: ArtifactRow,
  outputRows: ArtifactRow[],
): boolean {
  const context = manifestValidationContext(run, stage);
  const contract = object(value.stage_contract) ? value.stage_contract : {};
  const handoff = object(value.handoff_gate) ? value.handoff_gate : {};
  const inputs = Array.isArray(value.input_artifacts) ? value.input_artifacts : null;
  const outputs = Array.isArray(value.output_artifacts) ? value.output_artifacts : null;
  const schemaVersion = value.manifest_schema_version;
  const allowedManifestKeys = schemaVersion === "2.0.0" && stage.stage_code === "DEEP_DIVE"
    ? HISTORICAL_V2_DEEP_DIVE_MANIFEST_KEYS
    : HISTORICAL_V1_MANIFEST_KEYS;
  if (Object.keys(value).some(key => !allowedManifestKeys.has(key)) ||
      (schemaVersion === "2.0.0" && stage.stage_code !== "DEEP_DIVE")) return false;
  let contractHash: string | null = null;
  try { contractHash = computeContractSetSha256(value.contract_pins); } catch { return false; }
  const identityMatches = value.run_id === context.runId && value.stage === context.stage &&
    value.stage_revision === context.stageRevision && value.issuer_id === context.issuerId &&
    value.security_id === context.securityId && value.dossier_id === context.dossierId &&
    value.canonical_mode === context.canonicalMode && value.run_type === context.runType &&
    value.data_cutoff === context.dataCutoff && value.baseline_snapshot_id === context.baselineSnapshotId &&
    value.process_version === context.processVersion &&
    value.pilotage_contract_version === context.pilotageContractVersion &&
    value.contract_set_sha256 === context.contractSetSha256 &&
    (schemaVersion === "1.0.0" || schemaVersion === "2.0.0") &&
    value.manifest_id === manifestRow.artifact_id && value.manifest_kind === "FINAL" &&
    value.stage_status === "COMPLETE" && typeof value.completed_at === "string" &&
    Number.isFinite(Date.parse(value.completed_at)) &&
    (!Object.prototype.hasOwnProperty.call(value, "contract_status_code") ||
      (typeof value.contract_status_code === "string" && HISTORICAL_STATUS_CODES[context.stage].has(value.contract_status_code))) &&
    contract.name === context.stageContractName && contract.version === context.stageContractVersion &&
    contract.content_sha256 === context.stageContractSha256 &&
    isDeepStrictEqual(value.contract_pins, run.contract_pins) && contractHash === context.contractSetSha256 &&
    handoff.name === STAGE_GATE[context.stage] && handoff.state === "YES" &&
    Array.isArray(value.critical_blockers) && value.critical_blockers.length === 0 &&
    inputs !== null && outputs !== null;
  if (!identityMatches || !inputs || !outputs) return false;

  const stagePin = object(run.contract_pins)
    ? Object.values(run.contract_pins).find(pin => object(pin) && pin.name === context.stageContractName)
    : undefined;
  if (!object(stagePin) || (Object.prototype.hasOwnProperty.call(contract, "locator") &&
      !same(contract.locator, object(stagePin.locator) ? stagePin.locator : null))) return false;

  const inputKeys = inputs.map(item => object(item) && Object.keys(item).every(key => HISTORICAL_INPUT_KEYS.has(key)) &&
    typeof item.artifact_id === "string" && typeof item.artifact_type === "string" &&
    typeof item.content_sha256 === "string" &&
    (item.role === undefined || (typeof item.role === "string" && HISTORICAL_INPUT_ROLES.has(item.role))) &&
    Number.isSafeInteger(item.version)
      ? `${item.artifact_id}:${item.version}` : null);
  if (inputKeys.some(key => key === null) || new Set(inputKeys).size !== inputKeys.length) return false;

  const outputKeys = outputs.map(item => object(item) && Object.keys(item).every(key => HISTORICAL_OUTPUT_KEYS.has(key)) &&
    typeof item.artifact_id === "string" && typeof item.artifact_type === "string" &&
    typeof item.authority_class === "string" && typeof item.content_sha256 === "string" &&
    typeof item.media_type === "string" && Number.isSafeInteger(item.size_bytes) && Number.isSafeInteger(item.version) &&
    (!Object.prototype.hasOwnProperty.call(item, "storage_ref") ||
      (object(item.storage_ref) && Object.keys(item.storage_ref).every(key => HISTORICAL_STORAGE_REF_KEYS.has(key))))
      ? `${item.artifact_id}:${item.version}` : null);
  if (outputKeys.some(key => key === null) || new Set(outputKeys).size !== outputKeys.length ||
      outputs.length !== outputRows.length || outputRows.some(row =>
        outputs.filter(ref => object(ref) && manifestOutputReferencesArtifact(ref, row)).length !== 1)) return false;

  const outputTypes = new Set(outputs.filter(object)
    .filter(ref => ref.authority_class === "AUTHORITATIVE_STAGE_OUTPUT")
    .map(ref => ref.artifact_type).filter((type): type is string => typeof type === "string"));
  const parentsValid = value.parent_manifests === undefined || (Array.isArray(value.parent_manifests) &&
    value.parent_manifests.every(parent => object(parent) && Object.keys(parent).every(key => HISTORICAL_PARENT_KEYS.has(key)) &&
      (typeof parent.artifact_id === "string" || typeof parent.manifest_id === "string") &&
      Number.isSafeInteger(parent.version) && typeof parent.content_sha256 === "string" &&
      (parent.artifact_type === undefined || typeof parent.artifact_type === "string")));
  const limitationsValid = Array.isArray(value.open_material_limitations) && value.open_material_limitations.every(item =>
    typeof item === "string" || (object(item) &&
      (Object.keys(item).every(key => ["blocking", "id", "state"].includes(key)) &&
       typeof item.id === "string" && typeof item.blocking === "boolean" &&
       (item.state === undefined || typeof item.state === "string")) ||
      (object(item) && Object.keys(item).every(key => ["code", "summary"].includes(key)) &&
       typeof item.code === "string" && typeof item.summary === "string")));
  return parentsValid && limitationsValid && HISTORICAL_FINAL_OUTPUTS[context.stage].every(type => outputTypes.has(type));
}

async function verifiedJson(row: ArtifactRow, readBytes: (row: ArtifactRow) => Promise<Uint8Array>): Promise<unknown> {
  assertPrivateArtifact(row, row.stage_code);
  let bytes: Uint8Array;
  try { bytes = await readBytes(row); }
  catch { throw new PublishedDossierError("PRIVATE_SOURCE_READ_FAILED"); }
  try { verifyPublishedArtifactBytes(row, bytes); }
  catch { throw new PublishedDossierError("ARTIFACT_BYTES_INTEGRITY_FAILED"); }
  if (bytes.byteLength > MAX_ARTIFACT_BYTES) throw new PublishedDossierError("ARTIFACT_BYTES_TOO_LARGE");
  return parseJsonBytes(bytes, "ARTIFACT_JSON_INVALID");
}

export function assertManifestOutputs(
  manifest: Record<string, unknown>,
  manifestRow: ArtifactRow,
  outputRows: ArtifactRow[],
): void {
  requireValue(manifest.manifest_id === manifestRow.artifact_id &&
    manifest.manifest_kind === "FINAL" && manifest.run_id === manifestRow.run_id &&
    manifest.stage === manifestRow.stage_code && manifest.stage_status === "COMPLETE" &&
    Array.isArray(manifest.output_artifacts) && manifest.output_artifacts.length === outputRows.length,
  "DOSSIER_MANIFEST_OUTPUT_SET_MISMATCH");
  const references = manifest.output_artifacts as unknown[];
  for (const row of outputRows) {
    const matching = references.filter(ref => object(ref) && ref.artifact_id === row.artifact_id && ref.version === row.version);
    requireValue(matching.length === 1 && manifestOutputReferencesArtifact(matching[0], row),
      "DOSSIER_MANIFEST_OUTPUT_REFERENCE_MISMATCH");
  }
  for (const ref of references) {
    requireValue(object(ref) && outputRows.some(row => row.artifact_id === ref.artifact_id && row.version === ref.version),
      "DOSSIER_UNREGISTERED_MANIFEST_OUTPUT");
  }
}

export function assertManifestInputs(manifest: Record<string, unknown>, run: Pick<PublishedDossierRun, "run_id">, rows: ArtifactRow[]): void {
  requireValue(Array.isArray(manifest.input_artifacts), "DOSSIER_MANIFEST_INPUTS_INVALID");
  for (const input of manifest.input_artifacts) {
    requireValue(object(input) && typeof input.artifact_id === "string" &&
      Number.isSafeInteger(input.version) && typeof input.artifact_type === "string" &&
      typeof input.content_sha256 === "string",
    "DOSSIER_MANIFEST_INPUT_REFERENCE_INVALID");
    const matches = rows.filter(row => row.run_id === run.run_id && row.artifact_id === input.artifact_id &&
      row.version === input.version && row.content_sha256 === input.content_sha256);
    requireValue(matches.length === 1, "DOSSIER_MANIFEST_INPUT_NOT_REGISTERED_IN_RUN");
    const row = matches[0];
    const exactType = row.artifact_type === input.artifact_type;
    // One historical V2 manifest alias is retained as written; its immutable ID, version and hash
    // still resolve to the same-run Registry checkpoint row.
    const knownV2Alias = input.artifact_type === "VALUATION_FULL_PRECISION_INPUTS" &&
      row.artifact_type === "FULL_PRECISION_VALUATION_INPUTS";
    requireValue(exactType || knownV2Alias, "DOSSIER_MANIFEST_INPUT_TYPE_MISMATCH");
  }
}

function parseDocument(bytes: Uint8Array, mediaType: string): unknown {
  let text: string;
  try { text = new TextDecoder("utf-8", { fatal: true }).decode(bytes); }
  catch { throw new PublishedDossierError("ARTIFACT_TEXT_INVALID"); }
  if (mediaType === "application/json") {
    try { return JSON.parse(text) as unknown; }
    catch { throw new PublishedDossierError("ARTIFACT_JSON_INVALID"); }
  }
  if (mediaType === "text/markdown" || mediaType === "text/plain") return text;
  throw new PublishedDossierError("ARTIFACT_MEDIA_TYPE_UNSUPPORTED");
}

function assertDocumentIdentity(
  row: ArtifactRow,
  content: unknown,
  run: PublishedDossierRun,
  stageRevision: number,
): void {
  if (!object(content)) return;
  const identityFields: Array<[string, unknown, unknown]> = [
    ["artifact_type", content.artifact_type, row.artifact_type],
    ["version", content.version, row.version],
    ["run_id", content.run_id, run.run_id],
    ["stage", content.stage, row.stage_code],
    ["stage_revision", content.stage_revision, stageRevision],
    ["data_cutoff", content.data_cutoff, run.data_cutoff],
    ["issuer_id", content.issuer_id, run.issuer_id],
    ["security_id", content.security_id, run.security_id],
    ["dossier_id", content.dossier_id, run.dossier_id],
  ];
  for (const [key, actual, expected] of identityFields) {
    if (actual !== undefined && actual !== expected) {
      throw new PublishedDossierError("DOSSIER_DOCUMENT_IDENTITY_MISMATCH_" + key.toUpperCase());
    }
  }
  if (row.artifact_type === "DEEP_DIVE_REPORT" ||
      row.artifact_type === "STRUCTURED_INVESTMENT_THESIS_ARTIFACT" ||
      row.artifact_type === "VALUATION_ARTIFACT") {
    requireValue(content.artifact_type === row.artifact_type && content.version === row.version &&
      content.run_id === run.run_id && content.stage === row.stage_code &&
      content.data_cutoff === run.data_cutoff,
    "DOSSIER_DOCUMENT_IDENTITY_REQUIRED");
  }
  if (object(content.artifact) && content.artifact.artifact_id !== undefined) {
    requireValue(content.artifact.artifact_id === row.artifact_id &&
      (content.artifact.version === undefined || content.artifact.version === row.version),
    "DOSSIER_DOCUMENT_ARTIFACT_REFERENCE_MISMATCH");
  }
}

export async function verifyAndProjectPublishedInvestmentDossier(input: {
  companySlug: PublishedDossierCompanySlug;
  reference: PublishedDossierReference;
  identity: PublishedDossierIdentity;
  run: PublishedDossierRun;
  dossier: PublishedDossierRecord;
  snapshot: PublishedDossierSnapshot;
  events: PublishedDossierEvent[];
  stages: PublishedDossierStage[];
  artifacts: ArtifactRow[];
  readBytes: (row: ArtifactRow) => Promise<Uint8Array>;
}): Promise<PublishedInvestmentDossier> {
  if (input.artifacts.length >= MAX_ARTIFACTS) throw new PublishedDossierError("DOSSIER_ARTIFACT_SET_TOO_LARGE");
  const canonicalPayload = validateIdentity(input);
  const stageIndex = validateStageRows(input.run, input.stages);
  const stageResults: PublishedInvestmentDossier["stages"] = [];
  const documents: DossierDocument[] = [];
  let totalDocumentBytes = 0;
  let snapshotCandidate: unknown;
  let priorManifestRow: ArtifactRow | null = null;
  let parentManifestLineageComplete = true;

  for (const stageCode of STAGE_ORDER) {
    const stage = stageIndex.get(stageCode)!;
    const currentManifests = input.artifacts.filter(row => row.run_id === input.run.run_id &&
      row.stage_code === stageCode && row.artifact_id === stage.active_manifest_artifact_id &&
      row.version === stage.active_manifest_version && row.artifact_type === STAGE_MANIFEST_TYPES[stageCode]);
    requireValue(currentManifests.length === 1, "DOSSIER_ACTIVE_MANIFEST_NOT_UNIQUE");
    const manifestRow = currentManifests[0];
    assertPrivateArtifact(manifestRow, stageCode);
    const stageOutputs = input.artifacts.filter(row => row.run_id === input.run.run_id &&
      row.stage_code === stageCode && row.manifest_artifact_id === manifestRow.artifact_id &&
      row.manifest_version === manifestRow.version && row.artifact_type !== STAGE_MANIFEST_TYPES[stageCode]);
    requireValue(stageOutputs.length > 0, "DOSSIER_ACTIVE_OUTPUTS_MISSING");
    requireValue(new Set(stageOutputs.map(row => `${row.artifact_id}:${row.version}`)).size === stageOutputs.length,
      "DOSSIER_ACTIVE_OUTPUT_DUPLICATE");
    for (const output of stageOutputs) assertPrivateArtifact(output, stageCode);

    const manifestJson = await verifiedJson(manifestRow, input.readBytes);
    requireValue(object(manifestJson), "DOSSIER_MANIFEST_INVALID");
    const validation = validateStageManifest(manifestJson, manifestValidationContext(input.run, stage));
    const historicalPublished = !validation.ok && object(manifestJson) &&
      isHistoricalPublishedManifest(manifestJson, input.run, stage, manifestRow, stageOutputs);
    requireValue((validation.ok && validation.downstreamAdmission) || historicalPublished,
      "DOSSIER_MANIFEST_CONTRACT_INVALID");
    assertManifestInputs(manifestJson, input.run, input.artifacts);
    assertManifestOutputs(manifestJson, manifestRow, stageOutputs);
    if (priorManifestRow) {
      const parents = Array.isArray(manifestJson.parent_manifests) ? manifestJson.parent_manifests : [];
      const exactParent = parents.some(parent => object(parent) &&
        parent.manifest_id === priorManifestRow!.artifact_id &&
        parent.version === priorManifestRow!.version &&
        parent.content_sha256 === priorManifestRow!.content_sha256);
      if (!exactParent) parentManifestLineageComplete = false;
    }
    priorManifestRow = manifestRow;

    const artifactReferences = stageOutputs.map(artifactReference);
    stageResults.push({
      stage: stageCode,
      revision: stage.stage_revision,
      contractName: stage.stage_contract_name,
      contractVersion: stage.stage_contract_version,
      lifecycle: stage.lifecycle_status,
      handoffGate: stage.handoff_gate_state,
      manifest: artifactReference(manifestRow),
      artifacts: artifactReferences,
    });

    const readRows = stageOutputs.filter(row => DISPLAY_ARTIFACT_TYPES.has(row.artifact_type) ||
      (stageCode === "INTEGRATION" && row.artifact_type === "CANONICAL_SNAPSHOT_CANDIDATE"));
    for (const row of readRows) {
      if (row.size_bytes > MAX_DOCUMENT_BYTES || totalDocumentBytes + row.size_bytes > MAX_DOCUMENT_TOTAL_BYTES) {
        throw new PublishedDossierError("DOSSIER_DOCUMENT_SET_TOO_LARGE");
      }
      let bytes: Uint8Array;
      try { bytes = await input.readBytes(row); }
      catch { throw new PublishedDossierError("PRIVATE_SOURCE_READ_FAILED"); }
      try { verifyPublishedArtifactBytes(row, bytes); }
      catch { throw new PublishedDossierError("ARTIFACT_BYTES_INTEGRITY_FAILED"); }
      if (bytes.byteLength !== row.size_bytes || bytes.byteLength > MAX_DOCUMENT_BYTES) {
        throw new PublishedDossierError("ARTIFACT_SIZE_MISMATCH");
      }
      totalDocumentBytes += bytes.byteLength;
      const reference = artifactReference(row);
      if (stageCode === "INTEGRATION" && row.artifact_type === "CANONICAL_SNAPSHOT_CANDIDATE") {
        snapshotCandidate = parseJsonBytes(bytes, "CANONICAL_SNAPSHOT_CANDIDATE_INVALID");
      }
      if (stageCode !== "INTEGRATION" && DISPLAY_ARTIFACT_TYPES.has(row.artifact_type)) {
        const content = parseDocument(bytes, row.media_type);
        assertDocumentIdentity(row, content, input.run, stage.stage_revision);
        documents.push({ ...reference, content });
      }
    }
  }

  requireValue(snapshotCandidate !== undefined && same(snapshotCandidate, canonicalPayload),
    "DOSSIER_PUBLISHED_SNAPSHOT_CANDIDATE_MISMATCH");
  requireValue(input.run.published_at, "DOSSIER_PUBLICATION_TIMESTAMP_MISSING");

  return {
    company: input.identity.display_name,
    companySlug: input.companySlug,
    publication: {
      runId: input.run.run_id,
      runStateVersion: input.run.state_version,
      currentStage: input.run.current_stage,
      publishedAt: input.run.published_at,
      currentSnapshotId: input.snapshot.snapshot_id,
      reportId: input.snapshot.report_id,
      cutoff: input.snapshot.data_cutoff,
      calculationDate: input.snapshot.calculation_date,
      executionMode: input.snapshot.execution_mode,
      processVersion: input.run.process_version,
      pilotageContractVersion: input.run.pilotage_contract_version,
      schemaVersion: input.snapshot.schema_version,
      contractVersion: input.snapshot.contract_version,
      authority: "AUTHORITATIVE_PUBLISHED_SNAPSHOT",
      certificationGeneration: "V2_HISTORICAL",
      v3_1Certification: "NOT_REESTABLISHED",
      parentManifestLineage: parentManifestLineageComplete ? "COMPLETE" : "INCOMPLETE",
    },
    canonicalPayload,
    stages: stageResults,
    documents,
  };
}
