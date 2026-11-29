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
  entryPrices: Array<{ label: string; value: string }>;
  reliability: string | null;
  horizon: string | null;
  limitations: string[] | null;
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

/** Only the production Screener deployment may read the Production Registry catalog. */
export const SCREENER_PRODUCTION_VERCEL_PROJECT_ID = "prj_QcAsJTaDFVFVgrF2kMeC2vVftmhp";

export function isProductionRegistryReadAllowed(
  deploymentEnvironment: string | undefined,
  vercelProjectId: string | undefined,
): boolean {
  return deploymentEnvironment === "production" &&
    vercelProjectId === SCREENER_PRODUCTION_VERCEL_PROJECT_ID;
}

function object(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown> : null;
}

function nonEmpty(value: unknown): string | null {
  return typeof value === "string" && value.trim().length > 0
    ? value.trim().slice(0, 500) : null;
}

function numeric(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && /^\s*-?\d+(?:\.\d+)?\s*$/.test(value)) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function decimalPlaces(value: unknown): number {
  if (typeof value === "number") return (String(value).split(".")[1] ?? "").length;
  if (typeof value === "string") return (value.trim().split(".")[1] ?? "").length;
  return 0;
}

function formatNumber(value: number, places: number): string {
  return value.toLocaleString("fr-FR", { minimumFractionDigits: places, maximumFractionDigits: places });
}

function euroValue(value: unknown): string | null {
  const parsed = numeric(value);
  if (parsed !== null) return `${formatNumber(parsed, 2)} €`;
  if (typeof value === "string") {
    const match = value.match(/^\s*(?:EUR\s*|€\s*)?(-?\d+(?:\.\d+)?)(?:\s*€)?\s*$/i);
    if (match) {
      const amount = Number(match[1]);
      return Number.isFinite(amount) ? `${formatNumber(amount, 2)} €` : null;
    }
    return nonEmpty(value);
  }
  const band = object(value);
  if (!band || !("min" in band) || !("max" in band)) return null;
  const low = euroValue(band.min);
  const high = euroValue(band.max);
  return low !== null && high !== null ? `${low} – ${high}` : null;
}

const SUPPORTED_REFERENCE_PRICE_CURRENCIES = new Set(["EUR", "USD", "CHF"]);

function referencePriceValue(value: unknown, currency: string): string | null {
  const code = currency.trim().toUpperCase();
  if (!SUPPORTED_REFERENCE_PRICE_CURRENCIES.has(code)) return null;
  const parsed = numeric(value);
  if (parsed === null) return null;
  try {
    return new Intl.NumberFormat("fr-FR", {
      style: "currency", currency: code, minimumFractionDigits: 2, maximumFractionDigits: 2,
    }).format(parsed);
  } catch {
    return null;
  }
}

/** Source fields in these V2 artifacts are percentage points, not fractional ratios. */
function percentValue(value: unknown): string | null {
  if (typeof value === "string" && !/^\s*-?\d+(?:\.\d+)?\s*%?\s*$/.test(value)) return nonEmpty(value);
  const parsed = numeric(typeof value === "string" ? value.replace(/%\s*$/, "") : value);
  if (parsed !== null) {
    const places = Math.min(20, decimalPlaces(typeof value === "string" ? value.replace(/%\s*$/, "").trim() : value));
    return `${formatNumber(parsed, places)} %`;
  }
  const band = object(value);
  if (!band || !("min" in band) || !("max" in band)) return null;
  const low = percentValue(band.min);
  const high = percentValue(band.max);
  return low !== null && high !== null ? `${low} – ${high}` : null;
}

function sourceText(value: unknown): string | null {
  if (typeof value === "string") return nonEmpty(value);
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return null;
}

function limitationText(value: unknown): string | null {
  if (typeof value === "string") return nonEmpty(value);
  const limitation = object(value);
  if (!limitation) return null;
  const code = nonEmpty(limitation.code);
  const summary = nonEmpty(limitation.summary);
  if (code && summary) return `${code} — ${summary}`;
  return summary ?? code;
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
    name: name.toUpperCase(), value: euroValue(scenarioSource[name]) ?? "",
  }));
  if (scenarios.some(item => !item.value)) return null;

  const ranges: Array<{ label: string; value: string }> = [];
  const rangeFields: Array<[string, readonly string[]]> = [
    ["Rendement attendu principal", ["primary_expected_return_pct_pa", "primary_expected_return_pct"]],
    ["Rendement de normalisation", ["mature_normalization_return_pct_pa", "mature_normalization_return_pct"]],
    ["Diagnostic à multiple constant", ["same_multiple_diagnostic_pct_pa", "same_multiple_diagnostic_pct"]],
  ];
  for (const [label, keys] of rangeFields) {
    let shown: string | null = null;
    for (const key of keys) {
      if (value[key] !== undefined) { shown = percentValue(value[key]); break; }
    }
    if (shown !== null) ranges.push({ label, value: shown });
  }
  const priceLadder = object(value.price_ladder_eur) ?? object(value.price_ladder);
  const entryPrices: Array<{ label: string; value: string }> = [];
  if (priceLadder) {
    const legacy = object(value.price_ladder_eur) !== null;
    if (legacy) {
      const threshold = value.required_return_h_pct;
      const thresholdText = threshold === undefined ? null : percentValue(threshold);
      for (const [key, label] of [["required_return_h", "H"], ["strong_return", "Fort"], ["exceptional_return", "Exceptionnel"]] as const) {
        const shown = euroValue(priceLadder[key]);
        if (shown !== null) entryPrices.push({
          label: `Prix d’entrée · ${label}${key === "required_return_h" && thresholdText ? ` (${thresholdText})` : ""}`,
          value: shown,
        });
      }
    } else {
      const mappings = [
        ["required_return_h", "price_h_eur", "H"],
        ["strong", "price_strong_eur", "Fort"],
        ["exceptional", "price_exceptional_eur", "Exceptionnel"],
      ] as const;
      for (const [thresholdKey, priceKey, label] of mappings) {
        const threshold = percentValue(priceLadder[thresholdKey]);
        const price = euroValue(priceLadder[priceKey]);
        if (price !== null) entryPrices.push({
          label: `Prix d’entrée · ${label}${threshold ? ` (${threshold})` : ""}`,
          value: price,
        });
      }
      const zone = sourceText(priceLadder.potential_orotitan_price_zone);
      if (zone) ranges.push({ label: "Zone de prix OroTitan", value: zone });
    }
  }

  const referencePrice = object(value.reference_price);
  const referenceCurrency = referencePrice ? nonEmpty(referencePrice.currency) : null;
  const referenceAmount = referencePrice
    ? referenceCurrency ? referencePriceValue(referencePrice.value, referenceCurrency) : null
    : euroValue(value.reference_price_eur);
  const referenceDate = referencePrice ? nonEmpty(referencePrice.date) : nonEmpty(value.reference_price_date);
  const price = referenceAmount
    ? [referenceAmount, referenceDate ? `· ${referenceDate}` : null]
      .filter((part): part is string => part !== null).join(" ")
    : null;
  const limitations = Array.isArray(value.limitations)
    ? value.limitations.map(limitationText).filter((item): item is string => item !== null) : null;
  const horizonValue = value.horizon_years;
  const horizon = typeof horizonValue === "number" && Number.isFinite(horizonValue)
    ? `${formatNumber(horizonValue, decimalPlaces(horizonValue))} ans` : nonEmpty(horizonValue);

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
    entryPrices,
    reliability: nonEmpty(value.valuation_reliability),
    horizon,
    limitations,
  };
}

/** A discovered active Registry candidate that cannot be projected is an integrity failure, not an empty result. */
export function requireValuationCatalogEntry(input: Parameters<typeof projectValuationCatalogEntry>[0]): ValuationCatalogEntry {
  const entry = projectValuationCatalogEntry(input);
  if (!entry) throw new Error("REGISTRY_CATALOG_ARTIFACT_INTEGRITY_FAILED");
  return entry;
}
