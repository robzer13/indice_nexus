import test from "node:test";
import assert from "node:assert/strict";
import {
  latestCompanyValuation,
  valuationCockpitCompany,
  type ValuationCockpitCompany,
} from "../lib/orotitan-equity/v3/valuation-cockpit";
import type { ValuationCatalogEntry } from "../lib/orotitan-equity/v3/valuation-artifact-catalog-v1";

test("direct company selection recognizes only the initial cockpit companies", () => {
  assert.equal(valuationCockpitCompany("ASM International N.V."), "ASM International");
  assert.equal(valuationCockpitCompany("Adyen N.V."), "Adyen");
  assert.equal(valuationCockpitCompany("Schneider Électric"), "Schneider Electric");
  assert.equal(valuationCockpitCompany("Unlisted Synthetic Company"), null);
});

function entry(input: Partial<ValuationCatalogEntry> & Pick<ValuationCatalogEntry, "company" | "cutoff" | "publishedAt" | "artifactId" | "artifactVersion">): ValuationCatalogEntry {
  return {
    artifactSha256: "a".repeat(64), manifestId: "manifest", manifestVersion: 1,
    runId: "run", referencePrice: null, scenarios: [], ranges: [], entryPrices: [],
    reliability: null, horizon: null, limitations: null, ...input,
  };
}

test("direct company selection resolves to its newest published Registry entry", () => {
  const older = entry({ company: "ASM International N.V.", cutoff: "2026-09-30", publishedAt: "2026-10-01T00:00:00Z", artifactId: "older", artifactVersion: 2 });
  const newer = entry({ company: "ASM International", cutoff: "2026-10-31", publishedAt: "2026-11-01T00:00:00Z", artifactId: "newer", artifactVersion: 1 });
  const adyen = entry({ company: "Adyen N.V.", cutoff: "2026-10-31", publishedAt: "2026-11-02T00:00:00Z", artifactId: "adyen", artifactVersion: 1 });
  const company: ValuationCockpitCompany = "ASM International";

  assert.equal(latestCompanyValuation([older, adyen, newer], company)?.artifactId, "newer");
  assert.equal(latestCompanyValuation([older, newer], "Schneider Electric"), null);
});
