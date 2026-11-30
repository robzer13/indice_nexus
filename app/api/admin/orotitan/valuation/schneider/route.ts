import { isAdminAuthenticated } from "@/lib/auth/admin-session";
import { loadSchneiderOperationalModelBytes } from "@/lib/orotitan-equity/v3/schneider-operational-model-source-server";
import { privateSourceResponse } from "@/lib/orotitan-equity/v3/private-source-response";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function GET() {
  return privateSourceResponse({
    isAuthenticated: isAdminAuthenticated,
    loadBytes: loadSchneiderOperationalModelBytes,
  });
}
