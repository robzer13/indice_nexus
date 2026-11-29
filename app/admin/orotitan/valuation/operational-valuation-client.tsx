"use client";
import Link from "next/link";
import {useEffect,useRef,useState,type ChangeEvent} from "react";
import {projectOperationalValuation,OperationalValuationInputError,SCENARIOS,
  upsideToFairValue,type OperationalView,type ScenarioName} from "@/lib/orotitan-equity/v3/operational-valuation-view";
import {entryPriceForTargetReturn,marginOfSafety,xirrAtPurchasePrice} from "@/lib/orotitan-equity/v3/operational-return-engine";
import type {ValuationCatalogEntry} from "@/lib/orotitan-equity/v3/valuation-artifact-catalog-v1";

const euro=(x:number)=>x.toLocaleString("fr-FR",{style:"currency",currency:"EUR",maximumFractionDigits:2});
const percent=(x:number)=>(x*100).toLocaleString("fr-FR",{maximumFractionDigits:2})+" %";
type CatalogCompleteness={
  state:"COMPLETE"|"PARTIAL"|"REJECTED_ALL"; acceptedCount:number; candidateCount:number; rejectedCount:number;
  rejections:Array<{stage:string;code:string;count:number}>;
  rejectedCandidates:Array<{candidateId:string;stage:string;code:string}>;
};
function Field({name,value}:{name:string;value:string}){
  return <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-4">
    <div className="text-xs text-slate-400">{name}</div>
    <div className="mt-2 text-xl font-semibold text-white">{value}</div>
  </div>;
}
function safeCalculation(run:()=>number):number|null{
  try{const value=run();return Number.isFinite(value)?value:null;}catch{return null;}
}
export function OperationalValuationClient(){
  const [data,setData]=useState<OperationalView|null>(null);
  const [catalog,setCatalog]=useState<ValuationCatalogEntry[]>([]);
  const [catalogCompleteness,setCatalogCompleteness]=useState<CatalogCompleteness|null>(null);
  const [catalogState,setCatalogState]=useState<"LOADING"|"READY"|"UNAVAILABLE">("LOADING");
  const [catalogSelection,setCatalogSelection]=useState<string>("");
  const [catalogReload,setCatalogReload]=useState(0);
  const [filename,setFilename]=useState("");
  const [error,setError]=useState("");
  const [name,setName]=useState<ScenarioName>("BASE");
  const [ptc,setPtc]=useState(true);
  const [priceInput,setPriceInput]=useState("");
  const [targetReturnInput,setTargetReturnInput]=useState("12.5");
  // Latest-selection wins even if File.text() resolves out of order.
  const selectionGeneration=useRef(0);

  useEffect(()=>{
    let active=true;
    fetch("/api/admin/orotitan/valuation/catalog",{cache:"no-store"})
      .then(async response=>{
        if(!response.ok)throw new Error("CATALOG_UNAVAILABLE");
        const payload=await response.json() as {items?:unknown;completeness?:unknown};
        if(!Array.isArray(payload.items)||!payload.completeness||typeof payload.completeness!=="object")
          throw new Error("CATALOG_INVALID");
        const completeness=payload.completeness as CatalogCompleteness;
        if((completeness.state!=="COMPLETE"&&completeness.state!=="PARTIAL"&&completeness.state!=="REJECTED_ALL")||
          !Number.isSafeInteger(completeness.acceptedCount)||completeness.acceptedCount<0||
          !Number.isSafeInteger(completeness.candidateCount)||completeness.candidateCount<0||
          !Number.isSafeInteger(completeness.rejectedCount)||completeness.rejectedCount<0||
          completeness.acceptedCount+completeness.rejectedCount!==completeness.candidateCount||
          completeness.acceptedCount!==payload.items.length||!Array.isArray(completeness.rejections)||
          !Array.isArray(completeness.rejectedCandidates)||completeness.rejectedCandidates.some(item=>
            !item||typeof item.candidateId!=="string"||typeof item.stage!=="string"||typeof item.code!=="string"))
          throw new Error("CATALOG_INVALID");
        return {items:payload.items as ValuationCatalogEntry[],completeness};
      })
      .then(({items,completeness})=>{
        if(!active)return;
        setCatalog(items);
        setCatalogCompleteness(completeness);
        setCatalogSelection(current=>current&&items.some(item=>`${item.runId}:${item.artifactId}:${item.artifactVersion}`===current)
          ?current:items[0]?`${items[0].runId}:${items[0].artifactId}:${items[0].artifactVersion}`:"");
        setCatalogState("READY");
      })
      .catch(()=>{if(active)setCatalogState("UNAVAILABLE");});
    return()=>{active=false;};
  },[catalogReload]);

  async function openFile(event:ChangeEvent<HTMLInputElement>){
    const file=event.target.files?.[0];event.target.value="";
    if(!file)return;
    const generation=++selectionGeneration.current;
    setError("");setData(null);setFilename("");
    if(file.size===0||file.size>3_000_000){
      setError("Fichier vide ou trop volumineux (3 Mo maximum).");return;
    }
    try{
      const fileContents=await file.text();
      if(generation!==selectionGeneration.current)return;
      const parsed=projectOperationalValuation(JSON.parse(fileContents) as unknown);
      setData(parsed);setFilename(file.name);setName("BASE");setPtc(true);setTargetReturnInput("12.5");
      setPriceInput(String(parsed.referencePrice));
    }catch(err){
      if(generation!==selectionGeneration.current)return;
      setError(err instanceof OperationalValuationInputError?
        "Modèle non conforme : "+err.code:"JSON illisible ou mal formé.");
    }
  }
  const selected=data?.scenarios[name];
  const fair=selected?(ptc?selected.combinedFairValue:selected.coreFairValue):null;
  const price=Number(priceInput);
  const validPrice=priceInput.trim()!==""&&Number.isFinite(price)&&price>0&&price<=100000;
  const upside=fair===null||!validPrice?null:upsideToFairValue(fair,price);
  const safety=fair===null||!validPrice?null:marginOfSafety(fair,price);
  const targetReturnPercent=Number(targetReturnInput);
  const validTarget=targetReturnInput.trim()!==""&&Number.isFinite(targetReturnPercent)&&
    targetReturnPercent>=0&&targetReturnPercent<=1000;
  const selectedCashflows=selected?(ptc?selected.combinedCashflows:selected.coreCashflows):null;
  const simulatedIrr=selectedCashflows&&validPrice?
    safeCalculation(()=>xirrAtPurchasePrice(selectedCashflows,price)):null;
  const targetEntryPrice=selectedCashflows&&validTarget?
    safeCalculation(()=>entryPriceForTargetReturn(selectedCashflows,targetReturnPercent/100)):null;
  const waccRows=data?.waccSensitivity
    .filter(row=>Math.abs(row.terminalGrowth-.025)<1e-9)
    .sort((a,b)=>a.wacc-b.wacc)??[];
  const selectedCatalog=catalog.find(item=>`${item.runId}:${item.artifactId}:${item.artifactVersion}`===catalogSelection)??null;

  return <main className="mx-auto max-w-6xl space-y-6 px-5 py-8">
    <header className="space-y-2">
      <Link href="/admin/orotitan" className="text-sm text-cyan-400">← Retour au Pilotage</Link>
      <p className="text-xs font-semibold uppercase tracking-[.2em] text-cyan-400">OroTitan · espace analyste</p>
      <h1 className="text-3xl font-semibold text-white">Valorisation de travail</h1>
      <p className="max-w-3xl text-sm text-slate-400">
        Comparaison de scénarios financiers importés localement. Lecture dans le navigateur :
        aucun transfert vers le serveur, aucune écriture Registry ou Supabase.
      </p>
    </header>
    <section aria-label="Catalogue Registry des valorisations publiées" className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-white">Valorisations publiées · Registry</h2>
          <p className="mt-1 max-w-3xl text-xs text-slate-400">
            Historique de valorisations publiées sous l’autorité du Registry, lié au manifeste Deep Dive actif. Chaque résultat est relu au commit Git privé et contrôlé par taille, SHA-256 et Git blob SHA. Une publication historique n’est pas une nouvelle certification V3.1.
          </p>
        </div>
        <button type="button" onClick={()=>{setCatalogState("LOADING");setCatalogReload(value=>value+1);}}
          className="rounded-lg border border-slate-700 px-3 py-2 text-sm text-slate-200">Actualiser</button>
      </div>
      {catalogState==="LOADING"&&<p className="mt-4 text-sm text-slate-400" role="status">Lecture du catalogue…</p>}
      {catalogState==="UNAVAILABLE"&&<p className="mt-4 text-sm text-amber-200" role="status">
        Impossible de charger ou de vérifier le catalogue Registry. Aucun artefact non vérifié n&apos;est affiché. L&apos;import local reste utilisable.
      </p>}
      {catalogState==="READY"&&catalogCompleteness?.state!=="COMPLETE"&&catalogCompleteness&&<div className={`mt-4 rounded-lg border p-3 text-sm ${catalogCompleteness.state==="REJECTED_ALL"?"border-rose-700/60 bg-rose-950/25 text-rose-200":"border-amber-700/60 bg-amber-950/25 text-amber-200"}`} role={catalogCompleteness.state==="REJECTED_ALL"?"alert":"status"}>
        {catalogCompleteness.state==="REJECTED_ALL"?"Aucun artefact du catalogue n’a passé les contrôles. Le catalogue est indisponible, pas vide.":`Catalogue ${catalogCompleteness.state==="PARTIAL"?"partiel":"complet"} : ${catalogCompleteness.acceptedCount} entrée(s) vérifiée(s) sur ${catalogCompleteness.candidateCount}; ${catalogCompleteness.rejectedCount} rejetée(s).`}
        {catalogCompleteness.state==="REJECTED_ALL"&&<p className="mt-1">0 / {catalogCompleteness.candidateCount} entrée acceptée.</p>}
        {catalogCompleteness.state==="REJECTED_ALL"&&<p className="mt-1">Aucun résultat non vérifié n&apos;est affiché.</p>}
        <ul className="mt-2 list-inside list-disc text-xs">{catalogCompleteness.rejections.map((item,index)=><li key={`${item.stage}-${item.code}-${index}`}>{item.stage} · {item.code} · {item.count}</li>)}</ul>
        {catalogCompleteness.rejectedCandidates.length>0&&<details className="mt-2 text-xs">
          <summary className="cursor-pointer">Identifiants des {catalogCompleteness.rejectedCandidates.length} entrées rejetées</summary>
          <ul className="mt-1 max-h-48 list-inside list-disc overflow-auto">{catalogCompleteness.rejectedCandidates.map(item=><li key={`${item.candidateId}-${item.stage}-${item.code}`}>
            <code>{item.candidateId}</code> · {item.stage} · {item.code}
          </li>)}</ul>
        </details>}
      </div>}
      {catalogState==="READY"&&catalog.length===0&&catalogCompleteness?.state==="COMPLETE"&&<p className="mt-4 text-sm text-slate-400">
        Aucun artefact admissible détecté. Aucun résultat n&apos;a été fabriqué.
      </p>}
      {catalogState==="READY"&&catalog.length>0&&<>
        <label htmlFor="registry-valuation-run" className="mt-4 block text-sm text-slate-300">Société publiée</label>
        <select id="registry-valuation-run" value={catalogSelection} onChange={event=>setCatalogSelection(event.target.value)}
          className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-3 text-sm text-white">
          {catalog.map(item=><option key={`${item.runId}:${item.artifactId}:${item.artifactVersion}`} value={`${item.runId}:${item.artifactId}:${item.artifactVersion}`}>
            {item.company} · {item.cutoff} · v{item.artifactVersion}
          </option>)}
        </select>
        {selectedCatalog&&<div className="mt-4 space-y-4 rounded-lg border border-slate-800 bg-slate-950/60 p-4">
          <div className="flex flex-wrap justify-between gap-2 text-xs text-slate-400">
            <span>Valorisation historique publiée · cutoff {selectedCatalog.cutoff} · cours de référence {selectedCatalog.referencePrice??"non renseigné"}</span>
            <span>VALUATION_ARTIFACT v{selectedCatalog.artifactVersion}</span>
          </div>
          <div className="grid gap-3 sm:grid-cols-3">
            {selectedCatalog.scenarios.map(scenario=><Field key={scenario.name}
              name={`Valeur intrinsèque · ${scenario.name}`} value={scenario.value}/>) }
          </div>
          {selectedCatalog.ranges.length>0&&<div>
            <h3 className="text-sm font-semibold text-white">Rendements et autres données de l&apos;artefact</h3>
            <dl className="mt-2 divide-y divide-slate-800 text-sm">
              {selectedCatalog.ranges.map((range,index)=><div key={`${range.label}-${index}`} className="flex flex-wrap justify-between gap-3 py-2">
                <dt className="text-slate-400">{range.label}</dt><dd className="font-medium text-white">{range.value}</dd>
              </div>)}
            </dl>
          </div>}
          {selectedCatalog.entryPrices.length>0&&<div>
            <h3 className="text-sm font-semibold text-white">Prix d&apos;entrée par seuil de rendement source</h3>
            <dl className="mt-2 divide-y divide-slate-800 text-sm">
              {selectedCatalog.entryPrices.map((row,index)=><div key={`${row.label}-${index}`} className="flex flex-wrap justify-between gap-3 py-2">
                <dt className="text-slate-400">{row.label}</dt><dd className="font-medium text-white">{row.value}</dd>
              </div>)}
            </dl>
          </div>}
          <div>
            <h3 className="text-sm font-semibold text-white">Fiabilité, horizon et limites renseignés</h3>
            <dl className="mt-2 space-y-2 text-sm">
              <div className="flex justify-between gap-3"><dt className="text-slate-400">Fiabilité</dt><dd className="text-right text-white">{selectedCatalog.reliability??"Non renseignée"}</dd></div>
              <div className="flex justify-between gap-3"><dt className="text-slate-400">Horizon</dt><dd className="text-right text-white">{selectedCatalog.horizon??"Non renseigné"}</dd></div>
              <div><dt className="text-slate-400">Limitations</dt>{selectedCatalog.limitations===null
                ?<dd className="mt-1 text-white">Non renseignées dans l&apos;artefact.</dd>
                :selectedCatalog.limitations.length===0
                  ?<dd className="mt-1 text-white">Aucune limitation répertoriée dans l&apos;artefact.</dd>
                  :<ul className="mt-1 list-inside list-disc text-white">{selectedCatalog.limitations.map((item,index)=><li key={index}>{item}</li>)}</ul>}</div>
            </dl>
          </div>
          <p className="break-all text-[11px] text-slate-500">
            Manifest {selectedCatalog.manifestId} v{selectedCatalog.manifestVersion} · SHA-256 {selectedCatalog.artifactSha256}
          </p>
        </div>}
      </>}
    </section>
    <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <label htmlFor="operational-json" className="block text-sm font-semibold text-white">
        Ouvrir un résultat JSON de valorisation opérationnelle
      </label>
      <p className="my-2 text-xs text-slate-400">
        Import local temporaire. Exemple : operational-valuation.json.
        Le fichier financier n&apos;est ni préchargé ni conservé.
      </p>
      <input id="operational-json" type="file" accept=".json,application/json" onChange={openFile}
        className="block max-w-full text-sm text-slate-200 file:mr-4 file:rounded-lg file:border-0 file:bg-cyan-400 file:px-3 file:py-2 file:font-semibold file:text-slate-950"/>
      {data&&<div role="note" className="mt-4 rounded-xl border border-amber-700/60 bg-amber-950/25 p-4 text-sm text-amber-200">
        <strong>ANALYSE NON CERTIFIÉE.</strong> Ce modèle analyste importé est opérationnel et non autoritatif. Cette vue ne crée ni VALUATION_LOCK, ni score OroTitan, ni permission de publication.
      </div>}
      {filename&&<p className="mt-2 text-xs text-slate-400">Fichier ouvert : {filename}</p>}
      {error&&<p className="mt-3 text-sm text-rose-300" role="alert">{error}</p>}
    </section>
    {data&&selected&&fair!==null?<>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="text-xs text-slate-400">
          Run : <code>{data.runId}</code><span className="ml-2">· Cutoff : {data.cutoff}</span>
        </div>
        <label className="flex items-center gap-2 text-sm text-slate-200">
          <input type="checkbox" checked={ptc} onChange={e=>setPtc(e.target.checked)} className="accent-cyan-400"/>
          Inclure l&apos;effet PTC
        </label>
      </div>
      <nav aria-label="Choisir le scénario" className="grid grid-cols-3 gap-2">
        {SCENARIOS.map(s=><button key={s} type="button" aria-pressed={name===s}
          onClick={()=>setName(s)}
          className={"rounded-lg border px-3 py-3 text-sm font-semibold "+
            (name===s?"border-cyan-400 bg-cyan-950/50 text-cyan-200":"border-slate-700 bg-slate-900 text-slate-300")}>
          {s}
        </button>)}
      </nav>
      <section aria-label="Indicateurs" className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <Field name="Cours historique au cutoff" value={euro(data.referencePrice)}/>
        <Field name="Juste valeur indicative" value={euro(fair)}/>
        <Field name="Potentiel au prix simulé" value={upside===null?"Prix invalide":percent(upside)}/>
        <Field name="Marge de sécurité" value={safety===null?"Prix invalide":percent(safety)}/>
        <Field name="TRI recalculé · ACT/365" value={simulatedIrr===null?"Prix invalide":percent(simulatedIrr)}/>
      </section>
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="mb-1 text-lg font-semibold text-white">Comparer les scénarios</h2>
          <p className="mb-4 text-xs text-slate-400">Valeur par action au cutoff, avec ou sans PTC.</p>
          <div className="space-y-4">{SCENARIOS.map(s=>{
            const v=ptc?data.scenarios[s].combinedFairValue:data.scenarios[s].coreFairValue;
            const max=Math.max(1,...SCENARIOS.map(key=>ptc?data.scenarios[key].combinedFairValue:data.scenarios[key].coreFairValue));
            return <button key={s} type="button" onClick={()=>setName(s)}
              className="block w-full text-left">
              <div className="mb-1 flex justify-between text-sm"><span>{s}</span><span className="font-semibold text-white">{euro(v)}</span></div>
              <div className="h-3 overflow-hidden rounded-full bg-slate-800">
                <div className={"h-full rounded-full "+(s===name?"bg-cyan-400":"bg-slate-500")}
                  style={{width:(100*v/max)+"%"}}/>
              </div>
            </button>;
          })}</div>
        </section>
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="mb-1 text-lg font-semibold text-white">Simuler un prix d&apos;entrée</h2>
          <p className="mb-3 text-xs text-slate-400">Le prix change le TRI calculé sur les flux actionnaires datés du modèle.</p>
          <label htmlFor="test-entry" className="block text-sm text-slate-300">Prix d&apos;achat hypothétique (€/action)</label>
          <input id="test-entry" type="number" min="0.01" max="100000" step="0.01" value={priceInput}
            onChange={e=>setPriceInput(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-4 py-3 text-lg text-white"/>
          <label htmlFor="target-return" className="mt-4 block text-sm text-slate-300">Rendement annuel cible (ACT/365, %)</label>
          <input id="target-return" type="number" min="0" max="1000" step="0.1" value={targetReturnInput}
            onChange={e=>setTargetReturnInput(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-4 py-3 text-lg text-white"/>
          <p className="mt-4 text-sm text-slate-300">TRI au prix simulé : <strong className="text-xl text-white">
            {simulatedIrr===null?(validPrice?"TRI non convergent":"Prix invalide"):percent(simulatedIrr)}
          </strong></p>
          <p className="mt-2 text-sm text-slate-300">Prix d&apos;entrée au rendement cible : <strong className="text-xl text-white">
            {targetEntryPrice===null?"Rendement cible invalide":euro(targetEntryPrice)}
          </strong></p>
          <p className="mt-3 text-xs text-amber-200">
            Simulation au {data.cutoff} : le prix hypothétique historique ne représente pas un achat aujourd&apos;hui ni un investissement réalisé.
          </p>
        </section>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-lg font-semibold text-white">Prix d&apos;entrée actualisés des flux</h2>
          <p className="mt-1 text-xs text-slate-400">Flux du scénario {name} {ptc?"avec PTC":"sans PTC"}, actualisés à la date de valorisation {data.cutoff}.</p>
          <table className="mt-3 w-full text-sm">
            <thead className="text-slate-400"><tr><th className="py-2 text-left">TRI cible</th><th className="py-2 text-right">Prix maximal</th></tr></thead>
            <tbody className="divide-y divide-slate-800 text-slate-100">
              {([.1,.125,.15] as const).map(rate=><tr key={rate}>
                <td className="py-3">{percent(rate)}</td>
                <td className="py-3 text-right font-semibold">{safeCalculation(()=>entryPriceForTargetReturn(selectedCashflows??[],rate))===null
                  ?"Non calculable":euro(safeCalculation(()=>entryPriceForTargetReturn(selectedCashflows??[],rate))!)}</td>
              </tr>)}
            </tbody>
          </table>
        </section>
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-lg font-semibold text-white">Hypothèses de travail</h2>
          <dl className="mt-3 space-y-3 text-sm text-slate-300">
            {([
              ["WACC Schneider",percent(selected.wacc)],
              ["Actions économiques (proxy)",data.externalSharesProxyM.toFixed(2)+" M"],
              ["Dette nette (proxy)",data.netDebtProxyB.toFixed(2)+" Md€"],
              ["NPV de PTC",selected.ptcNpvB.toFixed(2)+" Md€"],
              ["Poids terminal",percent(selected.terminalWeight)],
            ] as const).map(([k,v])=><div key={k} className="flex justify-between gap-4">
              <dt className="text-slate-400">{k}</dt><dd className="font-medium text-white">{v}</dd>
            </div>)}
          </dl>
        </section>
      </div>
      {waccRows.length>0&&<section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <h2 className="text-lg font-semibold text-white">Sensibilité WACC · scénario Base</h2>
        <p className="mt-1 text-xs text-slate-400">PTC inclus, croissance terminale 2,5 % ; valeurs pré-calculées dans le JSON.</p>
        <div className="mt-4 flex flex-wrap gap-2">{waccRows.map((r,i)=><div key={i}
          className="rounded-lg border border-slate-700 bg-slate-950 px-4 py-3">
          <div className="text-xs text-slate-400">{percent(r.wacc)}</div>
          <div className="mt-1 font-semibold text-white">{euro(r.combinedFairValue)}</div>
        </div>)}</div>
      </section>}
      <p className="text-xs text-slate-500">Modèle analyste, non certifié · valorisation : {data.cutoff} · calcul source : {data.calculationDate}. PTC reste l&apos;option de scénario du fichier; aucun flux amont n&apos;est reconstruit. Aucun score ou gate Registry n&apos;est modifié.</p>
    </>:<p className="text-sm text-slate-500">Charge un fichier JSON de valorisation pour afficher ses résultats, sans import en base.</p>}
  </main>;
}
