import { buildDynamicModel, DynamicValuationError, type DynamicModel } from "./operational-valuation-engine";
import {
  OperationalValuationInputError,
  projectOperationalReturns,
  projectOperationalValuation,
  type OperationalReturnView,
  type OperationalView,
} from "./operational-valuation-view";

export const QUALIFIED_SCHNEIDER_DCF_SHA256 = "5f0b74105cb1f081b7eb72d6b68e632e2e298061d1ce28f512b260b9d6e27de4";

export type OperationalImport = {
  returns: OperationalReturnView;
  valuation: OperationalView | null;
  dynamicModel: DynamicModel | null;
  dcfCompatibilityError: string | null;
};

/** Hashes the exact uploaded bytes before JSON decoding. */
export async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** P1.1 return eligibility is independent from the stricter Schneider DCF contract. */
export function parseOperationalImport(payload: unknown, sourceSha256: string): OperationalImport {
  const returns = projectOperationalReturns(payload);
  if (sourceSha256 !== QUALIFIED_SCHNEIDER_DCF_SHA256) {
    return {
      returns,
      valuation: null,
      dynamicModel: null,
      dcfCompatibilityError: "DCF_SOURCE_HASH_UNQUALIFIED",
    };
  }
  try {
    const valuation = projectOperationalValuation(payload);
    return { returns, valuation, dynamicModel: buildDynamicModel(payload), dcfCompatibilityError: null };
  } catch (error) {
    return {
      returns,
      valuation: null,
      dynamicModel: null,
      dcfCompatibilityError: error instanceof DynamicValuationError || error instanceof OperationalValuationInputError
        ? error.code : "DCF_MODEL_INCOMPATIBLE",
    };
  }
}

/** Invalidates older asynchronous file reads as soon as a newer selection starts. */
export class LatestImportGuard {
  private generation = 0;

  begin(): number {
    this.generation += 1;
    return this.generation;
  }

  isCurrent(generation: number): boolean {
    return generation === this.generation;
  }
}
