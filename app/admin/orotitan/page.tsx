import Link from "next/link";
import { redirect } from "next/navigation";
import type { Metadata } from "next";

import { AdminNav } from "@/components/admin/admin-nav";
import { isAdminAuthenticated } from "@/lib/auth/admin-session";
import { loadAdminPilotageCockpit } from "@/lib/orotitan-equity/v3/pilotage-operator-cockpit-server";
import { buildRecoveryWorklist } from "@/lib/orotitan-equity/v3/pilotage-blocker-recovery-v3-1";
import { filterOperatorRuns, operatorTriageTotals, type OperatorFilter } from "@/lib/orotitan-equity/v3/pilotage-operator-view-v3-1";

export const metadata: Metadata = { title: "Pilotage OroTitan V3.1 — diagnostic" };
export const dynamic = "force-dynamic";

const explanations: Record<string, string> = {
  ENVIRONMENT_OBSERVATION_TOKEN_MISSING: "Vérification approfondie indisponible : configurer le jeton de lecture Management API Supabase côté serveur.",
  ENVIRONMENT_OBSERVATION_FETCH_FAILED: "Impossible de confirmer l’environnement de production ; aucune preuve n’est admise.",
  ENVIRONMENT_OBSERVATION_HTTP_REJECTED: "Le jeton Management API ne permet pas de confirmer ce projet.",
  ENVIRONMENT_OBSERVATION_NOT_ADMITTED: "L’état, le nom ou la région du projet ne correspondent pas aux autorités épinglées.",
  RUN_NOT_FOUND: "Run absent du Registry.",
  LEGACY_RUN_USE_VERSIONED_PILOTAGE: "Ce run utilise une méthodologie historique. Consultez les données enregistrées ; le vérificateur V3.1 ne s’applique pas à sa version.",
  RUN_NOT_EXECUTABLE_UPSTREAM: "Le Registry signale un run bloqué, en pause ou annulé. Corrigez d’abord ses blocages enregistrés avant toute reprise.",
  REGISTRY_STAGES_QUERY_FAILED: "Impossible de consulter les étapes du Registry. Ne pas interpréter l’absence de blocages comme un feu vert.",
  CURRENT_STAGE_MISSING: "L’étape courante déclarée par le run est absente du Registry.",
  D5_FULL_PRECISION_INPUT_NOT_VERIFIED: "Artefact full-precision requis non vérifié.",
  D6_PROPOSED_SCHEMA_INVALID: "Format de provenance D6 invalide ou non conforme.",
  V31_PUBLICATION_WRITER_NOT_ADMITTED: "Le writer V3.1 n’est pas homologué ; publication interdite.",
  REGISTRY_LIST_QUERY_FAILED: "Impossible de charger le Registry ; vérifier la connexion Supabase côté serveur.",
};

function getMessage(code: string | null): string {
  if (!code) return "";
  return explanations[code] ??
    "Admission refusée à cette étape. Examiner le code de blocage et les pièces du Registry avant toute correction.";
}

export default async function OroTitanPilotagePage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  if (!(await isAdminAuthenticated())) redirect("/admin");
  const query = await searchParams;
  const selected = typeof query.run === "string" ? query.run : null;
  const view: OperatorFilter = query.view === "v31" || query.view === "blocked" ? query.view : "all";
  let data: Awaited<ReturnType<typeof loadAdminPilotageCockpit>> | null = null;
  try { data = await loadAdminPilotageCockpit(selected); }
  catch { /* No internal exception details or secrets in the administrator UI. */ }
  const totals = data ? operatorTriageTotals(data.runs) : null;
  const displayed = data ? filterOperatorRuns(data.runs, view) : [];
  const currentObservation = selected ? data?.runs.find(row => row.runId === selected) : null;
  const recovery = currentObservation?.supportsV31Verifier ? buildRecoveryWorklist(currentObservation) : null;

  return <main className="space-y-6">
    <header className="space-y-2">
      <p className="text-xs font-semibold uppercase tracking-[.2em] text-cyan-400">OroTitan · Pilotage V3.1</p>
      <h1 className="text-3xl font-semibold text-white">Runs de référence par entreprise</h1>
      <p className="max-w-3xl text-sm leading-6 text-slate-400">
        Un seul run opérationnel sélectionné par entreprise, archives conservées dans le Registry. Lecture seule :
        aucune création de run, exécution de stage, validation I3-B ou publication.
      </p>
    </header>
    <AdminNav />
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-cyan-900/50 bg-slate-900/55 p-4">
      <div><p className="text-sm font-semibold text-white">Valorisations de travail</p>
        <p className="text-xs text-slate-400">Charger localement un scénario Bear / Base / Bull, sans créer de score ni publier de données.</p>
      </div>
      <Link href="/admin/orotitan/valuation"
        className="rounded-lg border border-cyan-500/70 px-4 py-2 text-sm font-semibold text-cyan-200 hover:bg-cyan-950/40">
        Ouvrir l&apos;analyse
      </Link>
    </div>
    <section className="rounded-xl border border-amber-800/70 bg-amber-950/20 p-4 text-sm text-amber-100" aria-label="Limite de publication">
      <strong>Publication V3.1 interdite.</strong> Le gel D8 est un gel technique de revue,
      pas une homologation du writer. Les contrôles I2/I3-B, l’attestation de publication
      et le CAS transactionnel demeurent des prérequis distincts.
    </section>

    <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <h2 className="font-semibold text-white">Rechercher un run</h2>
      <form method="GET" className="mt-3 flex flex-col gap-3 sm:flex-row" action="/admin/orotitan">
        <input type="text" name="run" required defaultValue={selected ?? ""}
          placeholder="UUID du run OroTitan"
          aria-label="Identifiant UUID du run"
          className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2.5 font-mono text-sm text-white"
          maxLength={36} />
        <button className="rounded-lg bg-cyan-400 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-cyan-300">
          Vérifier en lecture seule
        </button>
      </form>
      <p className="mt-2 text-xs text-slate-500">La liste est une observation du Registry, non une validation des artefacts.
        La vérification complète nécessite aussi une observation indépendante de l’état Supabase.</p>
    </section>

    {!data ? <section role="status" className="rounded-xl border border-rose-900 bg-rose-950/20 p-4 text-sm text-rose-200">
      Le diagnostic n’est pas disponible. Vérifier la configuration serveur et la connexion Registry.
    </section> : <>
      {totals && <section aria-label="État de la file observée" className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {[
          ["Entreprises avec run de référence", totals.observed],
          ["En cours", totals.active],
          ["Bloqués", totals.blocked],
          ["V3.1 à traiter", totals.v31Active + totals.v31Blocked],
        ].map(([label, value]) => <div key={label} className="rounded-lg border border-slate-800 bg-slate-900/65 p-4">
          <p className="text-xs text-slate-400">{label}</p>
          <p className="mt-1 text-2xl font-semibold text-white">{value}</p>
        </div>)}
        <p className="col-span-full text-xs text-slate-500">
          {totals.v31} run(s) V3.1, dont {totals.v31Active} actif(s) et {totals.v31Blocked} bloqué(s).
          Statuts observés, sans preuve cryptographique. Références uniques figées ; archives non affichées dans la file.
        </p>
      </section>}

      {currentObservation && <section className="space-y-3 rounded-xl border border-slate-700 bg-slate-900/70 p-5">
        <div><p className="text-xs uppercase tracking-wider text-slate-400">État enregistré — non vérifié par D2–D8</p>
          <h2 className="mt-1 text-lg font-semibold text-white">
            Run {currentObservation.processVersion} · {currentObservation.stage} · {currentObservation.status}
          </h2>
        </div>
        <p className="text-xs text-slate-400">
          Étape : {currentObservation.stageLifecycle} · Handoff : {currentObservation.handoffGateState}
          · Manifeste : {currentObservation.activeManifestKind ?? "aucun"}
        </p>
        {currentObservation.contractStatusCode && <p className="break-all font-mono text-xs text-amber-200">
          Code Registry : {currentObservation.contractStatusCode}
        </p>}
        {currentObservation.blockers.length > 0 ? <div>
          <h3 className="font-semibold text-amber-100">Blocages et résolutions enregistrés</h3>
          <ul className="mt-3 space-y-3">
            {currentObservation.blockers.map((item, i) => <li key={i} className="rounded-lg border border-amber-900/50 bg-amber-950/10 p-3 text-sm text-slate-200">
              {item.code && <p className="mb-1 font-mono text-xs text-amber-300">{item.code}</p>}
              <p className="break-words">{item.text}</p>
              {item.resolution && <p className="mt-2 break-words text-cyan-200">
                Résolution demandée : {item.resolution}
              </p>}
            </li>)}
          </ul>
        </div> : <p className="text-sm text-slate-400">
          Aucun blocage détaillé dans ce champ du Registry. Cela ne prouve pas l’admissibilité du run.
        </p>}
      </section>}

      {recovery && recovery.tasks.length > 0 ? <section aria-label="Plan de résolution des blocages" className="space-y-4 rounded-xl border border-cyan-900/70 bg-slate-900/70 p-5">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-cyan-400">P0 · Reprise du travail</p>
          <h2 className="mt-1 text-lg font-semibold text-white">Plan de résolution ({recovery.tasks.length})</h2>
          <p className="mt-2 text-sm text-slate-400">
            Diagnostic déterministe fondé sur des observations non vérifiées du Registry.
            Chaque tâche propose une recherche ciblée puis une vérification indépendante.
            Aucune recherche n’est exécutée et aucun blocage n’est clos automatiquement.
          </p>
        </div>
        <ol className="space-y-3">
          {recovery.tasks.map(item => <li key={item.key} className="rounded-lg border border-slate-700 p-4">
            <p className="font-mono text-xs text-amber-300">{item.key} · {item.kind} · OPEN_UNVERIFIED</p>
            <p className="mt-2 break-words text-sm text-slate-200">{item.observedBlocker}</p>
            <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-slate-300">
              {item.workInstructions.map(instruction => <li key={instruction}>{instruction}</li>)}
            </ul>
            <p className="mt-3 text-sm text-cyan-200">Preuve de clôture requise : {item.acceptanceEvidence}</p>
            <details className="mt-2 text-xs text-slate-400"><summary className="cursor-pointer">En cas d’épuisement des sources</summary>
              <p className="mt-1">{item.humanEscalation}</p>
            </details>
          </li>)}
        </ol>
        <p className="text-xs text-amber-200">
          Un plan de recherche n’est ni une autorisation d’avancement, ni une validation d’artefact.
          Reprise uniquement après vérification des octets immuables et des gates du contrat.
        </p>
      </section> : null}

      {data.previewState === "BLOCKED" ? <section role="status" className="rounded-xl border border-amber-800 bg-amber-950/20 p-5">
        <h2 className="font-semibold text-amber-100">Vérification bloquée — aucune admission</h2>
        <p className="mt-2 font-mono text-sm text-amber-200">{data.blockerCode}</p>
        <p className="mt-2 text-sm leading-6 text-amber-100/90">{getMessage(data.blockerCode)}</p>
      </section> : null}

      {data.preview && <section className="space-y-4 rounded-xl border border-cyan-900/70 bg-slate-900/70 p-5">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-cyan-400">Contrôle cryptographique D2–D8</p>
          <h2 className="mt-2 text-lg font-semibold text-white">Diagnostic vérifié : {data.preview.outcome}</h2>
          <p className="mt-1 text-sm text-slate-400">
            Phase : {data.preview.phase} · Code : <code>{data.preview.reasonCode}</code>
          </p>
        </div>
        <p className="text-sm text-slate-200">{data.preview.nextAction}</p>
        <dl className="grid gap-3 text-xs text-slate-400 sm:grid-cols-2">
          <div><dt>Version run</dt><dd className="font-mono text-white">{data.preview.runStateVersion}</dd></div>
          <div><dt>Version étape</dt><dd className="font-mono text-white">{data.preview.stageStateVersion}</dd></div>
          <div className="sm:col-span-2"><dt>Empreinte d’état observé</dt>
            <dd className="break-all font-mono text-white">{data.preview.stateFingerprintSha256}</dd></div>
        </dl>
        {data.preview.verifiedPrompt ? <details className="border-t border-slate-800 pt-4">
          <summary className="cursor-pointer text-sm font-medium text-cyan-300">
            Voir le handoff proposé (non exécuté)
          </summary>
          <pre className="mt-3 max-h-96 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-slate-950 p-4 text-xs text-slate-300">
            {data.preview.verifiedPrompt}
          </pre>
        </details> : null}
      </section>}

      {data.pendingIssuers && data.pendingIssuers.length > 0 && <section aria-label="Entreprises sans run" className="rounded-xl border border-amber-800/60 bg-slate-900/60 p-5">
        <h2 className="font-semibold text-amber-100">Entreprises sans run de référence ({data.pendingIssuers.length})</h2>
        <p className="mt-2 text-sm text-slate-300">{data.pendingIssuers.join(" · ")}</p>
        <p className="mt-2 text-xs text-slate-500">Ces dossiers nécessitent la création d’un run conforme et son enrôlement explicite.</p>
      </section>}

      <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <h2 className="font-semibold text-white">File opérationnelle — une référence par entreprise</h2>
        <p className="mt-1 text-xs text-slate-500">
          Observation uniquement · les runs historiques restent dans le Registry mais sont exclus de cette file.
        </p>
        <nav aria-label="Filtrer les runs" className="mt-4 flex flex-wrap gap-2">
          {[
            ["v31", "V3.1 à traiter"],
            ["blocked", "Tous les blocages"],
            ["all", "Toutes les références"],
          ].map(([filter,label]) => <Link key={filter} href={"/admin/orotitan?view=" + filter}
            className={"rounded-lg border px-3 py-2 text-sm " +
              (view === filter ? "border-cyan-700 bg-slate-800 text-white" :
              "border-slate-700 text-slate-300 hover:border-cyan-800")}>{label}</Link>)}
        </nav>
        {displayed.length === 0 ? <p className="mt-4 text-sm text-slate-400">
          Aucun run dans ce filtre. Vous pouvez consulter les autres versions.
        </p> :
          <div className="mt-4 space-y-3">
            {displayed.map(run => <Link key={run.runId}
              href={"/admin/orotitan?run=" + encodeURIComponent(run.runId) + "&view=" + view}
              className={"block rounded-lg border p-4 text-sm transition hover:border-cyan-700 " +
                (run.runId === data.selectedRunId ? "border-cyan-800 bg-slate-800" : "border-slate-800 bg-slate-950/40")}>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-sm font-semibold text-cyan-200">{run.issuerName} <span className="ml-2 break-all font-mono text-xs font-normal text-slate-400">{run.runId}</span></span>
                <span className="font-medium text-slate-200">V{run.processVersion} · {run.status}</span>
              </div>
              <p className="mt-2 text-xs text-slate-400">
                {run.stage} / {run.stageLifecycle} · {run.mode} · cutoff {run.cutoff} · état #{run.stateVersion}
              </p>
              {run.contractStatusCode && <p className="mt-2 break-all font-mono text-xs text-amber-200">
                {run.contractStatusCode}
              </p>}
              {run.blockers.length > 0 && <p className="mt-2 line-clamp-2 text-xs text-amber-100">
                {run.blockers.length} blocage(s) documenté(s) · {run.blockers[0].text}
              </p>}
            </Link>)}
          </div>}
      </section>
    </>}
  </main>;
}
