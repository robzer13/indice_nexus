import { loadValuationArtifactCatalog } from "@/lib/orotitan-equity/v3/valuation-artifact-catalog-server";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function GET() {
  try {
    const items = await loadValuationArtifactCatalog();
    return Response.json({ items, registryWrite: false, publicationAuthorized: false }, {
      headers: { "Cache-Control": "no-store" },
    });
  } catch (error) {
    const unauthorized = error instanceof Error && error.message === "UNAUTHORIZED";
    return Response.json({
      items: [],
      registryWrite: false,
      publicationAuthorized: false,
      error: unauthorized ? "UNAUTHORIZED" : "VALUATION_CATALOG_UNAVAILABLE",
    }, { status: unauthorized ? 401 : 503, headers: { "Cache-Control": "no-store" } });
  }
}
