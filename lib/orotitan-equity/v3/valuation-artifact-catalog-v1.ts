import {
  manifestOutputReferencesArtifact,
  type ArtifactRow,
  type RunRow,
  type StageRow,
} from "./pilotage-trusted-loader-v3-1";

export type ValuationCatalogEntry = {
  artifactId: string;
  artifactVersion: number;
  artifactSha256: string;
  manifestId: string;
  manifestVersion: number;
  runId: string;
  company: string;
  cutoff: string;
  publishedAt: string | null;
  referencePrice: string | null;
  scenarios: Array<{ name: string; value: string }>;
  ranges: Array<{ label: string; value: string }>;
};

export type CatalogStageRow = StageRow & {
  active_manifest_artifact_id: string | null;
  active_manifest_version: number | null;
  active_manifest_kind: "CHECKPOINT" | "FINAL" | null;
};

export type CatalogRunRow = Omit<RunRow, "run_status"> & {
  run_status: string;
  published_at: string | null;
  issuer_name: string | null;
};

/** Production Registry reads are denied from Preview, development and unset environments. */
export function isProductionRegistryReadAllowed(deploymentEnvironment: string | undefined): boolean {
  return deploymentEnvironment === "production";
}

function object(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown> : null;
}

function nonEmpty(value: unknown): string | null {
  return typeof value === "string" && value.trim().length > 0
    ? value.trim().slice(0, 500) : null;
}

function displayValue(value: unknown): string | null {
  if (typeof value === "string") return nonEmpty(value);
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  const band = object(value);
  if (!band || !("min" in band) || !("max" in band)) return null;
  const low = displayValue(band.min);
  const high = displayValue(band.max);
  return low !== null && high !== null ? `${low} – ${high}` : null;
}

function metric(root: Record<string, unknown>, keys: readonly string[]): string | null {
  for (const key of keys) {
    if (root[key] !== undefined) return displayValue(root[key]);
  }
  return null;
}

/**
 * Projects only an active, published, byte-verified Registry valuation.
 * This does not grant V3.1 admission, certification, scoring or publication.
 */
export function projectValuationCatalogEntry(input: {
  run: CatalogRunRow;
  stage: CatalogStageRow;
  artifact: ArtifactRow;
  manifestArtifact: ArtifactRow;
  manifest: unknown;
  artifactJson: unknown;
}): ValuationCatalogEntry | null {
  const { run, stage, artifact, manifestArtifact } = input;
  const manifest = object(input.manifest);
  const value = object(input.artifactJson);
  if (!manifest || !value) return null;

  if (run.run_status !== "PUBLISHED" || run.run_id !== artifact.run_id ||
      artifact.stage_code !== "DEEP_DIVE" || artifact.artifact_type !== "VALUATION_ARTIFACT" ||
      artifact.authority_class !== "AUTHORITATIVE_STAGE_OUTPUT" || artifact.authority_state !== "AUTHORITATIVE" ||
      artifact.artifact_status !== "SEALED" || artifact.availability_state !== "AVAILABLE" ||
      artifact.storage_backend !== "PRIVATE_GITHUB" || !Number.isSafeInteger(artifact.version) || artifact.version < 1 ||
      !artifact.manifest_artifact_id || !artifact.manifest_version ||
      manifestArtifact.run_id !== artifact.run_id || manifestArtifact.stage_code !== "DEEP_DIVE" ||
      manifestArtifact.artifact_id !== artifact.manifest_artifact_id ||
      manifestArtifact.version !== artifact.manifest_version ||
      manifestArtifact.artifact_type !== "DEEP_DIVE_STAGE_MANIFEST" ||
      manifestArtifact.authority_class !== "AUTHORITATIVE_STAGE_OUTPUT" ||
      manifestArtifact.authority_state !== "AUTHORITATIVE" || manifestArtifact.artifact_status !== "SEALED" ||
      manifestArtifact.availability_state !== "AVAILABLE" || manifestArtifact.storage_backend !== "PRIVATE_GITHUB" ||
      stage.run_id !== run.run_id || stage.stage_code !== "DEEP_DIVE" ||
      stage.lifecycle_status !== "COMPLETE" || stage.active_manifest_kind !== "FINAL" ||
      stage.handoff_gate_state !== "YES" ||
      stage.active_manifest_artifact_id !== manifestArtifact.artifact_id ||
      stage.active_manifest_version !== manifestArtifact.version ||
      manifest.manifest_id !== manifestArtifact.artifact_id || manifest.manifest_kind !== "FINAL" ||
      manifest.run_id !== run.run_id || manifest.stage !== "DEEP_DIVE" ||
      manifest.stage_status !== "COMPLETE" || manifest.stage_revision !== stage.stage_revision ||
      value.artifact_type !== "VALUATION_ARTIFACT" || value.version !== artifact.version ||
      value.run_id !== run.run_id || value.stage !== "DEEP_DIVE" || value.data_cutoff !== run.data_cutoff) {
    return null;
  }

  const handoff = object(manifest.handoff_gate);
  if (!handoff || handoff.name !== "READY_FOR_INTEGRATION" || handoff.state !== "YES") return null;

  const outputArtifacts = manifest.output_artifacts;
  if (!Array.isArray(outputArtifacts)) return null;
  const references = outputArtifacts.filter(ref => object(ref)?.artifact_id === artifact.artifact_id &&
    object(ref)?.version === artifact.version);
  if (references.length !== 1 || !manifestOutputReferencesArtifact(references[0], artifact)) return null;

  const nestedArtifact = object(value.artifact);
  if (nestedArtifact && (nestedArtifact.artifact_id !== artifact.artifact_id ||
      nestedArtifact.version !== artifact.version)) return null;

  const scenarioSource = object(value.intrinsic_value_eur) ?? object(value.intrinsic_value_per_share_eur);
  if (!scenarioSource) return null;
  const scenarios = (["bear", "base", "bull"] as const).map(name => ({
    name: name.toUpperCase(), value: displayValue(scenarioSource[name]) ?? "",
  }));
  if (scenarios.some(item => !item.value)) return null;

  const ranges: Array<{ label: string; value: string }> = [];
  const rangeFields: Array<[string, readonly string[]]> = [
    ["Rendement attendu principal · valeur source", ["primary_expected_return_pct_pa", "primary_expected_return_pct"]],
    ["Rendement de normalisation · valeur source", ["mature_normalization_return_pct_pa", "mature_normalization_return_pct"]],
    ["Diagnostic à multiple constant · valeur source", ["same_multiple_diagnostic_pct_pa", "same_multiple_diagnostic_pct"]],
  ];
  for (const [label, keys] of rangeFields) {
    const shown = metric(value, keys);
    if (shown !== null) ranges.push({ label, value: shown });
  }
  const priceLadder = object(value.price_ladder_eur) ?? object(value.price_ladder);
  if (priceLadder) {
    for (const [key, item] of Object.entries(priceLadder)) {
      const isLegacyEuroLadder = object(value.price_ladder_eur) !== null &&
        ["exceptional_return", "required_return_h", "strong_return"].includes(key);
      const isExplicitEuroPrice = object(value.price_ladder) !== null && /^price_.+_eur$/.test(key);
      const isReturnThreshold = object(value.price_ladder) !== null &&
        ["required_return_h", "strong", "exceptional"].includes(key);
      const isPriceZone = object(value.price_ladder) !== null && key === "potential_orotitan_price_zone";
      if (isLegacyEuroLadder || isExplicitEuroPrice || isReturnThreshold || isPriceZone) {
        const shown = displayValue(item);
        if (shown !== null) ranges.push({
          label: isReturnThreshold ? `Seuil de rendement · ${key.replaceAll("_", " ")} · valeur source` :
            isPriceZone ? "Zone de prix OroTitan · source" : `Prix cible · ${key.replaceAll("_", " ")}`,
          value: shown,
        });
      }
    }
  }

  const referencePrice = object(value.reference_price);
  const price = referencePrice
    ? [displayValue(referencePrice.value), nonEmpty(referencePrice.currency), nonEmpty(referencePrice.date)]
      .filter((part): part is string => part !== null).join(" ") || null
    : [displayValue(value.reference_price_eur), nonEmpty(value.reference_price_date)]
      .filter((part): part is string => part !== null).join(" ") || null;

  return {
    artifactId: artifact.artifact_id,
    artifactVersion: artifact.version,
    artifactSha256: artifact.content_sha256,
    manifestId: manifestArtifact.artifact_id,
    manifestVersion: manifestArtifact.version,
    runId: run.run_id,
    company: nonEmpty(run.issuer_name) ?? "Société sans nom Registry",
    cutoff: run.data_cutoff,
    publishedAt: run.published_at,
    referencePrice: price,
    scenarios,
    ranges,
  };
}
