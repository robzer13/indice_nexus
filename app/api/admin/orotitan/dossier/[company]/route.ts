import { isAdminAuthenticated } from "@/lib/auth/admin-session";
import { loadPublishedInvestmentDossier } from "@/lib/orotitan-equity/v3/published-investment-dossier-server";
import { privateInvestmentDossierResponse } from "@/lib/orotitan-equity/v3/published-investment-dossier-response";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function GET(_request: Request, { params }: { params: Promise<{ company: string }> }) {
  const { company } = await params;
  return privateInvestmentDossierResponse({
    company,
    isAuthenticated: isAdminAuthenticated,
    load: loadPublishedInvestmentDossier,
  });
}
