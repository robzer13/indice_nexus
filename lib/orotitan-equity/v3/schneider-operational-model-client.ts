import {
  parseOperationalImport,
  QUALIFIED_SCHNEIDER_DCF_SHA256,
  sha256Hex,
  type OperationalImport,
} from "./operational-import";
import { DynamicValuationError } from "./operational-valuation-engine";
import { OperationalValuationInputError } from "./operational-valuation-view";
import { SCHNEIDER_OPERATIONAL_MODEL_PIN } from "./schneider-operational-model-pin";

export class SchneiderOperationalSourceError extends Error {
  constructor(readonly code: string) {
    super(code);
    this.name = "SchneiderOperationalSourceError";
  }
}

export async function fetchSchneiderOperationalImport(
  isCurrent: () => boolean,
  signal?: AbortSignal,
  fetcher: typeof fetch = fetch,
): Promise<OperationalImport | null> {
  let response: Response;
  try {
    response = await fetcher("/api/admin/orotitan/valuation/schneider", {
      cache: "no-store", credentials: "same-origin", signal,
    });
  } catch {
    if (!isCurrent()) return null;
    throw new SchneiderOperationalSourceError("SCHNEIDER_SOURCE_UNAVAILABLE");
  }
  if (!isCurrent()) return null;
  if (!response.ok) {
    throw new SchneiderOperationalSourceError(response.status === 401
      ? "SCHNEIDER_SOURCE_UNAUTHORIZED" : "SCHNEIDER_SOURCE_UNAVAILABLE");
  }

  let bytes: ArrayBuffer;
  try {
    bytes = await response.arrayBuffer();
  } catch {
    if (!isCurrent()) return null;
    throw new SchneiderOperationalSourceError("SCHNEIDER_SOURCE_UNAVAILABLE");
  }
  if (!isCurrent()) return null;
  if (bytes.byteLength !== SCHNEIDER_OPERATIONAL_MODEL_PIN.sizeBytes) {
    throw new SchneiderOperationalSourceError("SCHNEIDER_SOURCE_SIZE_MISMATCH");
  }

  const sourceSha256 = await sha256Hex(bytes);
  if (!isCurrent()) return null;
  if (sourceSha256 !== SCHNEIDER_OPERATIONAL_MODEL_PIN.sha256 ||
      sourceSha256 !== QUALIFIED_SCHNEIDER_DCF_SHA256) {
    throw new SchneiderOperationalSourceError("SCHNEIDER_SOURCE_SHA256_MISMATCH");
  }

  let payload: unknown;
  try {
    payload = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)) as unknown;
  } catch {
    throw new SchneiderOperationalSourceError("SCHNEIDER_SOURCE_JSON_INVALID");
  }
  if (!isCurrent()) return null;
  try {
    return parseOperationalImport(payload, sourceSha256);
  } catch (error) {
    if (error instanceof OperationalValuationInputError || error instanceof DynamicValuationError) {
      throw new SchneiderOperationalSourceError(error.code);
    }
    throw new SchneiderOperationalSourceError("SCHNEIDER_SOURCE_MODEL_INVALID");
  }
}
