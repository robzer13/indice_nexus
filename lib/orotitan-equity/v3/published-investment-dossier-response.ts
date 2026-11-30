import { PublishedDossierError } from "./published-investment-dossier-v2";

export const PRIVATE_DOSSIER_RESPONSE_HEADERS = {
  "Cache-Control": "private, no-store, max-age=0",
  Pragma: "no-cache",
  Vary: "Cookie",
} as const;

/** Authentication is checked before invoking the private Registry/Git reader. */
export async function privateInvestmentDossierResponse(input: {
  company: string;
  isAuthenticated: () => Promise<boolean>;
  load: (company: string) => Promise<unknown>;
}): Promise<Response> {
  let authenticated = false;
  try { authenticated = await input.isAuthenticated(); }
  catch { authenticated = false; }
  if (!authenticated) {
    return Response.json({ error: "ADMIN_UNAUTHORIZED" }, {
      status: 401,
      headers: PRIVATE_DOSSIER_RESPONSE_HEADERS,
    });
  }

  try {
    return Response.json(await input.load(input.company), { headers: PRIVATE_DOSSIER_RESPONSE_HEADERS });
  } catch (error) {
    const code = error instanceof PublishedDossierError ? error.code : "DOSSIER_ACCESS_UNAVAILABLE";
    const status = code === "ADMIN_UNAUTHORIZED" ? 401 :
      code === "COMPANY_NOT_ALLOWED" || code === "PUBLISHED_DOSSIER_NOT_AVAILABLE" ? 404 : 503;
    console.error("published_investment_dossier_unavailable", { code, status });
    return Response.json({ error: code }, { status, headers: PRIVATE_DOSSIER_RESPONSE_HEADERS });
  }
}
