import { loadValuationArtifactCatalog } from "@/lib/orotitan-equity/v3/valuation-artifact-catalog-server";
import {
  createValuationCatalogDiagnostic,
  ValuationCatalogDiagnosticError,
  valuationCatalogCompleteness,
} from "@/lib/orotitan-equity/v3/valuation-catalog-diagnostics";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function GET() {
  try {
    const catalog = await loadValuationArtifactCatalog();
    return Response.json({
      items: catalog.items,
      completeness: valuationCatalogCompleteness(catalog),
      registryWrite: false,
      publicationAuthorized: false,
    }, {
      headers: { "Cache-Control": "no-store" },
    });
  } catch (error) {
    const diagnostic = error instanceof ValuationCatalogDiagnosticError
      ? error : createValuationCatalogDiagnostic("CATALOG_BUILD", error);
    console.error("valuation_catalog_failure", {
      stage: diagnostic.stage,
      code: diagnostic.code,
      ...(diagnostic.httpStatus ? { httpStatus: diagnostic.httpStatus } : {}),
    });
    const unauthorized = diagnostic.code === "ADMIN_UNAUTHORIZED";
    return Response.json({
      items: [],
      registryWrite: false,
      publicationAuthorized: false,
      error: unauthorized ? "UNAUTHORIZED" : "VALUATION_CATALOG_UNAVAILABLE",
    }, { status: unauthorized ? 401 : 503, headers: { "Cache-Control": "no-store" } });
  }
}
