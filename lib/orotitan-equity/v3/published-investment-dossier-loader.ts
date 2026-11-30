import { isDeepStrictEqual } from "node:util";
import {
  PublishedDossierError,
  verifyAndProjectPublishedInvestmentDossier,
  type PublishedDossierCompanySlug,
  type PublishedInvestmentDossier,
} from "./published-investment-dossier-v2";
import type { ArtifactRow } from "./pilotage-trusted-loader-v3-1";
import type { PublishedDossierRegistryState } from "./published-investment-dossier-registry";

/** Shared read/verify/re-read sequence, injectable for exact Registry contract tests. */
export async function loadAndVerifyPublishedInvestmentDossier(input: {
  companySlug: PublishedDossierCompanySlug;
  readRegistryState: () => Promise<PublishedDossierRegistryState>;
  readBytes: (row: ArtifactRow) => Promise<Uint8Array>;
}): Promise<PublishedInvestmentDossier> {
  const state = await input.readRegistryState();
  try {
    const dossier = await verifyAndProjectPublishedInvestmentDossier({
      companySlug: input.companySlug,
      ...state,
      readBytes: input.readBytes,
    });
    const latestState = await input.readRegistryState();
    if (!isDeepStrictEqual(state, latestState)) {
      throw new PublishedDossierError("DOSSIER_REGISTRY_CHANGED_DURING_READ");
    }
    return dossier;
  } catch (error) {
    if (error instanceof PublishedDossierError) throw error;
    throw new PublishedDossierError("DOSSIER_INTEGRITY_VERIFICATION_FAILED");
  }
}
