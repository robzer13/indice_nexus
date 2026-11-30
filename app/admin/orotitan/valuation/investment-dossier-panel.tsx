"use client";

import { useEffect, useRef, useState } from "react";
import { LatestImportGuard } from "@/lib/orotitan-equity/v3/operational-import";
import type { DossierArtifactReference, DossierDocument, PublishedInvestmentDossier } from "@/lib/orotitan-equity/v3/published-investment-dossier-v2";
import { alignPublishedValuationRun } from "@/lib/orotitan-equity/v3/published-valuation-alignment";
import type { ValuationCockpitCompany } from "@/lib/orotitan-equity/v3/valuation-cockpit";

export type InvestmentDossierTab = "SYNTHESIS" | "BUSINESS" | "QUALITY" | "RISKS" | "VALUATION" | "DECISION" | "SOURCES";
export const INVESTMENT_DOSSIER_TABS: ReadonlyArray<{ id: InvestmentDossierTab; label: string }> = [
  { id: "SYNTHESIS", label: "Synthèse" },
  { id: "BUSINESS", label: "Business" },
  { id: "QUALITY", label: "Qualité" },
  { id: "RISKS", label: "Risques" },
  { id: "VALUATION", label: "Valorisation" },
  { id: "DECISION", label: "Décision" },
  { id: "SOURCES", label: "Sources" },
];

type LoadState =
  | { kind: "IDLE" | "LOADING" }
  | { kind: "READY"; dossier: PublishedInvestmentDossier }
  | { kind: "UNAVAILABLE"; companySlug: string; code: string; status: number };

class DossierHttpError extends Error {
  constructor(readonly status: number, readonly code: string) { super(code); }
}

const object = (value: unknown): Record<string, unknown> | null =>
  value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown> : null;

function slugForCompany(company: ValuationCockpitCompany): string | null {
  if (company === "ASM International") return "asm-international";
  if (company === "Adyen") return "adyen";
  return null;
}

function label(key: string): string {
  return key.replaceAll("_", " ").replace(/\b[a-z]/g, char => char.toUpperCase());
}

function ValueTree({ value, depth = 0 }: { value: unknown; depth?: number }) {
  if (value === null) return <span className="text-slate-400">Valeur explicitement nulle dans la source.</span>;
  if (value === undefined) return <span className="text-slate-400">Champ absent de cette source.</span>;
  if (typeof value === "string") return <p className="whitespace-pre-wrap break-words text-sm leading-6 text-slate-200">{value || "Chaîne vide dans la source."}</p>;
  if (typeof value === "number" || typeof value === "boolean") return <span className="break-all text-sm text-slate-100">{String(value)}</span>;
  if (Array.isArray(value)) {
    if (value.length === 0) return <span className="text-sm text-slate-400">Liste vide dans la source.</span>;
    const content = <ol className="space-y-2 border-l border-slate-700 pl-4">
      {value.map((item, index) => <li key={index} className="min-w-0"><ValueTree value={item} depth={depth + 1}/></li>)}
    </ol>;
    return depth >= 1 ? <details className="min-w-0 rounded-lg border border-slate-800 p-3">
      <summary className="cursor-pointer text-xs text-slate-400">{value.length} élément(s) de source</summary>
      <div className="mt-3">{content}</div>
    </details> : content;
  }
  const entries = Object.entries(object(value) ?? {});
  if (entries.length === 0) return <span className="text-sm text-slate-400">Objet vide dans la source.</span>;
  const content = <dl className="space-y-3">
    {entries.map(([key, child]) => <div key={key} className="min-w-0 border-b border-slate-800/80 pb-2 last:border-0">
      <dt className="mb-1 text-xs font-semibold text-slate-400">{label(key)}</dt>
      <dd className="min-w-0 pl-2"><ValueTree value={child} depth={depth + 1}/></dd>
    </div>)}
  </dl>;
  return depth >= 2 ? <details className="min-w-0 rounded-lg border border-slate-800 p-3">
    <summary className="cursor-pointer text-xs text-slate-300">Afficher {entries.length} champ(s)</summary>
    <div className="mt-3">{content}</div>
  </details> : content;
}

function DataSection({
  title,
  source,
  value,
  absent = "ABSENT_SNAPSHOT",
}: {
  title: string;
  source: string;
  value: unknown;
  absent?: "ABSENT_SNAPSHOT" | "ABSENT_ARTIFACT";
}) {
  const missing = value === undefined;
  return <section className="min-w-0 rounded-xl border border-slate-800 bg-slate-950/40 p-4 sm:p-5">
    <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
      <h3 className="font-semibold text-white">{title}</h3>
      <span className="text-[11px] text-slate-500">Source vérifiée : {source}</span>
    </div>
    {missing
      ? <p className="text-sm text-slate-400">{absent === "ABSENT_ARTIFACT"
        ? "Cet artefact est absent du jeu de sorties actif."
        : "Ce champ est absent du snapshot canonique courant."}</p>
      : <ValueTree value={value}/>}
  </section>;
}

function DocumentSection({
  title,
  documents,
  stage,
  artifactType,
}: {
  title: string;
  documents: DossierDocument[];
  stage: "RESEARCH" | "DEEP_DIVE";
  artifactType: string;
}) {
  const doc = documents.find(item => item.stage === stage && item.artifactType === artifactType);
  return <DataSection title={title} source={`${stage} · ${artifactType}`} value={doc?.content} absent="ABSENT_ARTIFACT"/>;
}

function ReferenceCard({ item }: { item: DossierArtifactReference }) {
  return <details className="min-w-0 rounded-lg border border-slate-800 bg-slate-950/40 p-3">
    <summary className="cursor-pointer break-words text-sm font-medium text-slate-200">
      {item.stage} · {item.artifactType} · v{item.version}
    </summary>
    <dl className="mt-3 grid gap-x-4 gap-y-2 text-xs sm:grid-cols-2">
      <div><dt className="text-slate-500">Autorité</dt><dd className="break-all text-slate-300">{item.authority}</dd></div>
      <div><dt className="text-slate-500">Taille · SHA-256</dt><dd className="break-all text-slate-300">{item.sizeBytes} octets · {item.sha256}</dd></div>
      <div><dt className="text-slate-500">Git blob SHA</dt><dd className="break-all text-slate-300">{item.gitBlobSha}</dd></div>
      <div><dt className="text-slate-500">Commit immuable</dt><dd className="break-all text-slate-300">{item.gitCommitSha}</dd></div>
      <div className="sm:col-span-2"><dt className="text-slate-500">Chemin privé</dt><dd className="break-all text-slate-300">{item.path}</dd></div>
      <div className="sm:col-span-2"><dt className="text-slate-500">Artifact ID</dt><dd className="break-all text-slate-300">{item.artifactId}</dd></div>
    </dl>
  </details>;
}

function DossierUnavailable({ state }: { state: Extract<LoadState, { kind: "UNAVAILABLE" }> }) {
  const unauthorized = state.status === 401 || state.code === "ADMIN_UNAUTHORIZED";
  const absent = state.status === 404;
  const integrity = /INTEGRITY|PROVENANCE|MISMATCH|INVALID/i.test(state.code);
  return <div className={`rounded-xl border p-5 text-sm ${integrity ? "border-rose-700/60 bg-rose-950/30 text-rose-200" : "border-amber-700/60 bg-amber-950/20 text-amber-100"}`} role={integrity ? "alert" : "status"}>
    <h2 className="font-semibold">{unauthorized ? "Authentification admin requise" : absent ? "Source publiée absente" : integrity ? "Contrôle de provenance ou d’intégrité refusé" : "Accès aux sources indisponible"}</h2>
    <p className="mt-2">{unauthorized
      ? "Connectez-vous comme administrateur. Aucun résultat privé n’est affiché."
      : absent
        ? "Aucun snapshot publié courant n’est accessible pour cette société. Aucune conclusion n’est fabriquée."
        : integrity
          ? "Un lien de provenance, un manifeste ou les octets d’un artefact ne correspondent pas. Aucun résultat n’est affiché."
          : "Le Registry Production ou le lecteur Git privé est indisponible ou refuse cette référence. Aucun résultat n’est affiché."}</p>
    <p className="mt-2 text-xs opacity-80">Code : {state.code}</p>
  </div>;
}

export function InvestmentDossierPanel({
  company,
  activeSource,
  activeTab,
  valuationRunId,
  valuationCatalogResolved,
}: {
  company: ValuationCockpitCompany;
  activeSource: "COMPANY" | "MANUAL";
  activeTab: InvestmentDossierTab;
  valuationRunId: string | null;
  valuationCatalogResolved: boolean;
}) {
  const [state, setState] = useState<LoadState>({ kind: "IDLE" });
  const selectionGeneration = useRef(new LatestImportGuard());
  const controller = useRef<AbortController | null>(null);
  const [retryCount, setRetryCount] = useState(0);
  const slug = slugForCompany(company);

  useEffect(() => {
    const guard = selectionGeneration.current;
    const current = guard.begin();
    controller.current?.abort();
    controller.current = null;
    if (activeSource !== "COMPANY" || !slug) {
      return () => { guard.begin(); };
    }
    const abort = new AbortController();
    controller.current = abort;
    fetch(`/api/admin/orotitan/dossier/${slug}`, { cache: "no-store", signal: abort.signal })
      .then(async response => {
        let payload: unknown;
        try { payload = await response.json() as unknown; }
        catch { throw new DossierHttpError(response.status, "DOSSIER_RESPONSE_INVALID"); }
        if (!response.ok) {
          const body = object(payload);
          throw new DossierHttpError(response.status, typeof body?.error === "string" ? body.error : "DOSSIER_ACCESS_UNAVAILABLE");
        }
        const body = object(payload);
        if (!body || body.companySlug !== slug || typeof body.company !== "string" ||
            !object(body.canonicalPayload) || !object(body.publication) || !Array.isArray(body.documents) ||
            !Array.isArray(body.stages)) throw new DossierHttpError(response.status, "DOSSIER_RESPONSE_INVALID");
        return body as unknown as PublishedInvestmentDossier;
      })
      .then(dossier => {
        if (guard.isCurrent(current) && !abort.signal.aborted) setState({ kind: "READY", dossier });
      })
      .catch(error => {
        if (!guard.isCurrent(current) || abort.signal.aborted) return;
        setState({ kind: "UNAVAILABLE", companySlug: slug,
          code: error instanceof DossierHttpError ? error.code : "DOSSIER_ACCESS_UNAVAILABLE",
          status: error instanceof DossierHttpError ? error.status : 503,
        });
      })
      .finally(() => { if (controller.current === abort) controller.current = null; });
    return () => {
      abort.abort();
      if (controller.current === abort) controller.current = null;
      if (guard.isCurrent(current)) guard.begin();
    };
  }, [company, activeSource, slug, retryCount]);

  if (activeTab === "VALUATION" && (activeSource === "MANUAL" || !slug)) return null;
  if (activeSource === "MANUAL") return <section className="rounded-xl border border-amber-700/60 bg-amber-950/20 p-5 text-sm text-amber-100">
    <h2 className="font-semibold">Import manuel actif</h2>
    <p className="mt-2">Les vues du dossier Registry sont suspendues pendant l’analyse locale importée. Sélectionnez à nouveau l’entreprise pour recharger son dossier publié.</p>
  </section>;
  if (!slug) return <section className="rounded-xl border border-amber-700/50 bg-amber-950/20 p-5 text-sm text-amber-100">
    <h2 className="font-semibold">Dossier publié non implémenté pour ce dossier</h2>
    <p className="mt-2">Schneider Electric reste le modèle analyste non certifié de P1. Le présent périmètre documentaire publié couvre ASM International et Adyen.</p>
  </section>;
  const stateBelongsToSelection = state.kind === "READY"
    ? state.dossier.companySlug === slug
    : state.kind === "UNAVAILABLE" ? state.companySlug === slug : true;
  const displayState = stateBelongsToSelection ? state : { kind: "LOADING" as const };
  if (activeTab === "VALUATION") {
    const status = displayState.kind === "READY" && valuationRunId
      ? alignPublishedValuationRun(displayState.dossier.publication.runId, valuationRunId)
      : null;
    const message = status?.status === "MATCHES_CURRENT_DOSSIER"
      ? `Même run publié que le dossier courant (${status.dossierRunId}).`
      : status?.status === "HISTORICAL_OTHER_RUN"
        ? `Valorisation historique d’un autre run (${status.valuationRunId}); le dossier publié courant est ${status.dossierRunId}.`
        : displayState.kind === "UNAVAILABLE" && valuationRunId
          ? `Run de valorisation Registry ${valuationRunId}. Le dossier courant n’a pas pu être vérifié; le rapprochement reste indisponible.`
          : displayState.kind !== "READY" && valuationRunId
            ? `Run de valorisation Registry ${valuationRunId}. Vérification du run du dossier en cours.`
            : valuationCatalogResolved
              ? "Aucune valorisation Registry n’est disponible pour rapprocher les runs."
              : "Lecture de la valorisation Registry en cours; le rapprochement des runs reste en attente.";
    const isHistorical = status?.status === "HISTORICAL_OTHER_RUN";
    const matches = status?.status === "MATCHES_CURRENT_DOSSIER";
    return <section className={`rounded-xl border p-4 text-sm ${isHistorical ? "border-amber-700/60 bg-amber-950/25 text-amber-100" : matches ? "border-emerald-700/60 bg-emerald-950/25 text-emerald-100" : "border-slate-700 bg-slate-900/60 text-slate-300"}`} role="status">
      <h2 className="font-semibold">{isHistorical ? "Valorisation historique · autre run" : matches ? "Valorisation du run courant" : "Rapprochement dossier / valorisation"}</h2>
      <p className="mt-2">{message}</p>
    </section>;
  }
  if (displayState.kind !== "READY") {
    return <div className="space-y-4">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-xl font-semibold text-white">{company} · dossier publié</h2>
        {displayState.kind === "UNAVAILABLE"&&<button type="button" onClick={()=>{setState({kind:"LOADING"});setRetryCount(value=>value+1);}}
          className="rounded-lg border border-slate-700 px-3 py-2 text-sm text-slate-200">Réessayer</button>}
      </div>
      {displayState.kind === "UNAVAILABLE"&&<DossierUnavailable state={displayState}/>}
      {(displayState.kind === "LOADING"||displayState.kind === "IDLE")&&<p role="status" className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 text-sm text-slate-300">Chargement du dossier publié et vérification des sources immuables…</p>}
    </div>;
  }

  const { dossier } = displayState;
  const snapshot = dossier.canonicalPayload;
  const product = object(snapshot.v2_product) ?? {};
  const fundamentals = object(snapshot.l2_research_fundamentals) ?? {};
  const metrics = object(fundamentals.analytical_metrics);
  const quality = object(fundamentals.business_quality);
  const states = object(fundamentals.fundamental_states);
  const certification = object(fundamentals.certification);
  const valuation = object(snapshot.l3_investment_valuation) ?? {};
  const operating = object(snapshot.l4_operational_state) ?? {};
  const thesis = object(product.investment_thesis);
  const business = object(product.business_summary);
  const classification = object(product.classification);
  const files = dossier.documents;
  const references = dossier.stages.flatMap(stage => [stage.manifest, ...stage.artifacts]);
  const scoreArtifactType = files.some(item => item.stage === "DEEP_DIVE" && item.artifactType === "SCORING_ARTIFACT")
    ? "SCORING_ARTIFACT" : "SCORING_OUTPUTS";
  const sectionClass = "grid min-w-0 gap-4 xl:grid-cols-2";
  const documentsIn = (types: string[], stage: "RESEARCH" | "DEEP_DIVE") => types.map(type => {
    const doc = files.find(item => item.stage === stage && item.artifactType === type);
    return doc ? <DocumentSection key={`${stage}-${type}`} title={label(type)} documents={files} stage={stage} artifactType={type}/> :
      <DataSection key={`${stage}-${type}`} title={label(type)} source={`${stage} · ${type}`} value={undefined} absent="ABSENT_ARTIFACT"/>;
  });

  return <div className="min-w-0 space-y-5">
    <div className="flex flex-wrap items-start justify-between gap-4">
      <div>
        <h2 className="text-xl font-semibold text-white">{company} · dossier d’investissement</h2>
        <p className="mt-1 text-sm text-slate-400">Snapshot courant · cutoff {dossier.publication.cutoff} · rapport {dossier.publication.reportId}</p>
      </div>
      <span className="rounded-full border border-cyan-700/60 bg-cyan-950/30 px-3 py-1 text-xs font-semibold text-cyan-100">PUBLIÉ · AUTORITATIF · V2 HISTORIQUE</span>
    </div>
    {dossier.publication.parentManifestLineage === "INCOMPLETE"&&<section className="rounded-xl border border-amber-700/60 bg-amber-950/25 p-4 text-sm text-amber-100" role="note">
      <h3 className="font-semibold">Limite historique du lineage V2</h3>
      <p className="mt-2">Les références parent_manifests ne relient pas chaque manifeste FINAL actif au manifeste FINAL précédent. Les sorties présentées restent vérifiées dans le run courant; le graphe complet de filiation inter-étapes ne peut pas être reconstitué.</p>
    </section>}

    {activeTab === "SYNTHESIS"&&<div className={sectionClass}>
      <DataSection title="Identité et modèle" source="Snapshot canonique publié · v2_product" value={{
        entreprise: dossier.company,
        report_id: dossier.publication.reportId,
        execution_mode: dossier.publication.executionMode,
        data_cutoff: dossier.publication.cutoff,
        calculation_date: dossier.publication.calculationDate,
        business_summary: business,
        classification,
      }}/>
      <DataSection title="Thèse d’investissement source" source="Snapshot canonique publié · v2_product.investment_thesis" value={thesis}/>
      <DataSection title="Certification source" source="Snapshot canonique publié · l2_research_fundamentals.certification" value={certification}/>
      <DataSection title="Readiness et prochaine action source" source="Snapshot canonique publié · l4_operational_state" value={{
        dossier_readiness: operating.dossier_readiness,
        next_action: operating.next_action,
        activation_check_required: operating.activation_check_required,
      }}/>
      <section className="min-w-0 rounded-xl border border-amber-700/50 bg-amber-950/20 p-4 sm:p-5">
        <h3 className="font-semibold text-amber-100">Statuts à lire séparément</h3>
        <ul className="mt-3 list-inside list-disc space-y-2 text-sm text-amber-50/90">
          <li>Autorité : snapshot courant publié et artefacts de stage autoritatifs, vérifiés par octets.</li>
          <li>Génération : processus et contrats V2.0, snapshot de schéma {dossier.publication.schemaVersion}.</li>
          <li>Certification V3.1 : non réétablie pour cette publication historique.</li>
          <li>Certification analytique, readiness et gates : valeurs restituées depuis leurs champs et artefacts source.</li>
        </ul>
      </section>
    </div>}

    {activeTab === "BUSINESS"&&<div className={sectionClass}>
      <DataSection title="Description du modèle économique" source="Snapshot canonique publié · v2_product.business_summary" value={business}/>
      <DataSection title="Classification de l’entreprise" source="Snapshot canonique publié · v2_product.classification" value={classification}/>
      {documentsIn(["CLASSIFICATION_INPUT_RECORD", "MATERIAL_RESEARCH_HYPOTHESIS_REGISTER"], "RESEARCH")}
      {documentsIn(["STRUCTURED_INVESTMENT_THESIS_ARTIFACT", "DEEP_DIVE_REPORT"], "DEEP_DIVE")}
      <p className="text-xs text-slate-500 xl:col-span-2">Aucune segmentation ou conclusion sur le moat n’est déduite par cette interface. Elle affiche les champs et artefacts source présents.</p>
    </div>}

    {activeTab === "QUALITY"&&<div className={sectionClass}>
      <DataSection title="Métriques fondamentales" source="Snapshot canonique publié · l2_research_fundamentals.analytical_metrics" value={metrics}/>
      <DataSection title="Qualité du modèle" source="Snapshot canonique publié · l2_research_fundamentals.business_quality" value={quality}/>
      <DataSection title="États fondamentaux et horizon" source="Snapshot canonique publié · l2_research_fundamentals.fundamental_states" value={states}/>
      {documentsIn(["ANALYTICAL_BLOCK_OUTPUTS", "MATERIAL_ASSUMPTION_REGISTER", "INPUT_SUFFICIENCY_ASSESSMENT", "EVIDENCE_LEDGER"], "DEEP_DIVE")}
      {documentsIn(["INPUT_SUFFICIENCY_ASSESSMENT", "EVIDENCE_LEDGER", "RESEARCH_GAP_REGISTER"], "RESEARCH")}
      <p className="text-xs text-slate-500 xl:col-span-2">Une insuffisance analytique n’est indiquée que si les artefacts de suffisance ou de lacunes la signalent; un champ absent reste indiqué comme absent.</p>
    </div>}

    {activeTab === "RISKS"&&<div className={sectionClass}>
      <DataSection title="Limitations, inconnues et conflits de certification" source="Snapshot canonique publié · certification" value={certification ? {
        material_limitations: certification.material_limitations,
        critical_unknowns: certification.critical_unknowns,
        unresolved_conflicts: certification.unresolved_conflicts,
        required_fixes: certification.required_fixes,
        hard_blockers: certification.hard_blockers,
      } : undefined}/>
      <DataSection title="Déclencheurs d’invalidation de la thèse" source="Snapshot canonique publié · l4_operational_state.thesis_invalidation_triggers" value={operating.thesis_invalidation_triggers}/>
      {documentsIn(["RESEARCH_GAP_REGISTER", "CONFLICT_LEDGER", "MATERIAL_RESEARCH_HYPOTHESIS_REGISTER"], "RESEARCH")}
      {documentsIn(["RED_TEAM_PREMORTEM_RECORD", "CONFLICT_LEDGER", "MATERIAL_ASSUMPTION_REGISTER"], "DEEP_DIVE")}
    </div>}

    {activeTab === "DECISION"&&<div className={sectionClass}>
      <DataSection title="Classe d’investissement et valorisation publiées" source="Snapshot canonique publié · l3_investment_valuation" value={valuation}/>
      <DataSection title="Gates, gaps et statut OroTitan source" source="Snapshot canonique publié · l4_operational_state.orotitan" value={object(operating.orotitan)}/>
      {documentsIn(["CERTIFICATION_ARTIFACT", "OROTITAN_TERMINAL_GATE_ARTIFACT", "READINESS_NEXT_ACTION_ARTIFACT", scoreArtifactType], "DEEP_DIVE")}
      <section className="rounded-xl border border-amber-700/50 bg-amber-950/20 p-4 text-sm text-amber-100 xl:col-span-2">
        Le cockpit ne recalcule ni score, ni gate, ni readiness. Si une fonctionnalité est absente des artefacts actifs, elle reste absente ici; les artefacts présents sont affichés tels quels.
      </section>
    </div>}

    {activeTab === "SOURCES"&&<div className="min-w-0 space-y-5">
      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {dossier.stages.map(stage=><div key={stage.stage} className="rounded-xl border border-slate-800 bg-slate-950/40 p-4">
          <h3 className="font-semibold text-white">{stage.stage} · {stage.lifecycle}</h3>
          <p className="mt-1 text-xs text-slate-400">Contrat {stage.contractVersion} · gate {stage.handoffGate} · révision {stage.revision}</p>
          <p className="mt-2 break-all text-[11px] text-slate-500">{stage.contractName}</p>
        </div>)}
      </section>
      <div className={sectionClass}>
        {documentsIn(["EVIDENCE_LEDGER", "RESEARCH_SOURCE_MANIFEST", "CONFLICT_LEDGER"], "RESEARCH")}
        {documentsIn(["EVIDENCE_LEDGER", "CALCULATION_LEDGER", "CONFLICT_LEDGER"], "DEEP_DIVE")}
      </div>
      <section className="min-w-0 space-y-3 rounded-xl border border-slate-800 bg-slate-900/50 p-4 sm:p-5">
        <h3 className="font-semibold text-white">Manifests et sorties actives · références immuables privées</h3>
        <p className="text-xs text-slate-400">Les lignes ci-dessous sont les sorties référencées par les manifestes FINAL actifs du même run. Les documents affichés ont été vérifiés par taille, SHA-256 et Git blob SHA avant envoi au navigateur.</p>
        {references.map(item=><ReferenceCard key={`${item.stage}:${item.artifactId}:${item.version}`} item={item}/>)}
      </section>
      <section className="rounded-xl border border-slate-800 bg-slate-950/40 p-4 text-xs text-slate-400">
        <p>Run {dossier.publication.runId} · état {dossier.publication.runStateVersion} · snapshot {dossier.publication.currentSnapshotId}</p>
        <p className="mt-1">Publié le {dossier.publication.publishedAt} · contrat {dossier.publication.contractVersion} · méthode {dossier.publication.processVersion} / {dossier.publication.pilotageContractVersion}</p>
      </section>
    </div>}
  </div>;
}
