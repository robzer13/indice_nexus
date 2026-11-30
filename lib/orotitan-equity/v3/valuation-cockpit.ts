import type { ValuationCatalogEntry } from "./valuation-artifact-catalog-v1";

export const VALUATION_COCKPIT_COMPANIES = [
  "ASM International",
  "Adyen",
  "Schneider Electric",
] as const;

export type ValuationCockpitCompany = typeof VALUATION_COCKPIT_COMPANIES[number];

function normalizedCompanyName(value: string): string {
  return value.normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
    .toLocaleLowerCase("en").replace(/[^a-z0-9]+/g, " ").trim();
}

export function valuationCockpitCompany(value: string): ValuationCockpitCompany | null {
  const name = normalizedCompanyName(value);
  if (name.includes("schneider electric")) return "Schneider Electric";
  if (name === "adyen" || name.startsWith("adyen ")) return "Adyen";
  if (name.includes("asm international")) return "ASM International";
  return null;
}

function valuationDate(entry: ValuationCatalogEntry): number {
  const published = entry.publishedAt ? Date.parse(entry.publishedAt) : Number.NaN;
  if (Number.isFinite(published)) return published;
  const cutoff = Date.parse(entry.cutoff);
  return Number.isFinite(cutoff) ? cutoff : 0;
}

/** Picks the newest verified Registry valuation for a direct company selection. */
export function latestCompanyValuation(
  entries: readonly ValuationCatalogEntry[],
  company: ValuationCockpitCompany,
): ValuationCatalogEntry | null {
  return entries.filter(entry => valuationCockpitCompany(entry.company) === company)
    .slice().sort((left, right) => valuationDate(right) - valuationDate(left) ||
      right.artifactVersion - left.artifactVersion || left.artifactId.localeCompare(right.artifactId))[0] ?? null;
}
