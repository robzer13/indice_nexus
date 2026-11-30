import "server-only";

import { requireAdminSession } from "../../auth/admin-session";
import { createServerSupabaseClient } from "../../supabase/server";
import { isProductionRegistryReadAllowed } from "./valuation-artifact-catalog-v1";
import { assertProductionUrl, readServerImmutableArtifactBytes } from "./pilotage-trusted-loader-server";
import {
  publishedDossierCompany,
  PublishedDossierError,
} from "./published-investment-dossier-v2";
import { loadAndVerifyPublishedInvestmentDossier } from "./published-investment-dossier-loader";
import { readPublishedDossierRegistryState } from "./published-investment-dossier-registry";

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
  return loadAndVerifyPublishedInvestmentDossier({
    companySlug,
    readRegistryState: () => readPublishedDossierRegistryState(client, expectedName),
    readBytes: readServerImmutableArtifactBytes,
  });
}
