"use client";
import Link from "next/link";
import {useEffect,useRef,useState,type ChangeEvent} from "react";
import {OperationalValuationInputError,SCENARIOS,
  upsideToFairValue,type OperationalReturnView,type OperationalView,type ScenarioName} from "@/lib/orotitan-equity/v3/operational-valuation-view";
import {calculateAllScenarios,calculateAtEntryPrice,calculateEntryPrice,DynamicValuationError,parseDecimalInput,
  type DynamicModel,type ScenarioInputs,type ScenarioResult} from "@/lib/orotitan-equity/v3/operational-valuation-engine";
import {entryPriceForTargetReturn,xirrAtPurchasePrice} from "@/lib/orotitan-equity/v3/operational-return-engine";
import {LatestImportGuard,parseOperationalImport,sha256Hex} from "@/lib/orotitan-equity/v3/operational-import";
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
const numericValue=(value:number)=>Number.isFinite(value)?String(Number(value.toPrecision(8))):"";
export function OperationalValuationClient(){
  const [data,setData]=useState<OperationalView|null>(null);
  const [returns,setReturns]=useState<OperationalReturnView|null>(null);
  const [model,setModel]=useState<DynamicModel|null>(null);
  const [dcfCompatibilityError,setDcfCompatibilityError]=useState<string|null>(null);
  const [mode,setMode]=useState<"RETURN"|"DCF">("DCF");
  const [inputs,setInputs]=useState<Record<ScenarioName,ScenarioInputs>|null>(null);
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
  const [decimalDrafts,setDecimalDrafts]=useState<Record<string,string>>({});
  // Latest-selection wins even if File.text() resolves out of order.
  const selectionGeneration=useRef(new LatestImportGuard());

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
    const generation=selectionGeneration.current.begin();
    setError("");setData(null);setReturns(null);setFilename("");
    setModel(null);setInputs(null);setDcfCompatibilityError(null);setMode("RETURN");
    setName("BASE");setPtc(true);setPriceInput("");setTargetReturnInput("12.5");setDecimalDrafts({});
    if(file.size===0||file.size>3_000_000){
      setError("Fichier vide ou trop volumineux (3 Mo maximum).");return;
    }
    try{
      const fileBytes=await file.arrayBuffer();
      if(!selectionGeneration.current.isCurrent(generation))return;
      const sourceSha256=await sha256Hex(fileBytes);
      if(!selectionGeneration.current.isCurrent(generation))return;
      const fileContents=new TextDecoder("utf-8",{fatal:true}).decode(fileBytes);
      const payload=JSON.parse(fileContents) as unknown;
      const imported=parseOperationalImport(payload,sourceSha256);
      setReturns(imported.returns);setData(imported.valuation);setModel(imported.dynamicModel);setDcfCompatibilityError(imported.dcfCompatibilityError);
      if(imported.dynamicModel){
        setInputs(structuredClone(imported.dynamicModel.scenarios));setMode("DCF");
      }
      setFilename(file.name);setName("BASE");setPtc(true);setTargetReturnInput("12.5");
      setDecimalDrafts({});
      setPriceInput(String(imported.returns.referencePrice));
    }catch(err){
      if(!selectionGeneration.current.isCurrent(generation))return;
      setError(err instanceof OperationalValuationInputError||err instanceof DynamicValuationError?
        "Modèle non conforme : "+err.code:"JSON illisible ou mal formé.");
    }
  }
  const activeModel=model&&inputs?{...model,scenarios:inputs}:null;
  let results:ReturnType<typeof calculateAllScenarios>|null=null;
  let calculationError="";
  if(activeModel){try{results=calculateAllScenarios(activeModel);}catch(err){
    calculationError=err instanceof DynamicValuationError?err.code:"CALCULATION_INVALID";
  }}
  const selected:ScenarioResult|undefined=results?.[name];
  const fair=selected?(ptc?selected.combinedFairValue:selected.coreFairValue):null;
  const price=parseDecimalInput(priceInput);
  const validPrice=priceInput.trim()!==""&&Number.isFinite(price)&&price>0&&price<=100000;
  const upside=fair===null||!validPrice?null:upsideToFairValue(fair,price);
  const safety=fair===null||!validPrice||fair<=0?null:1-price/fair;
  const targetReturnPercent=parseDecimalInput(targetReturnInput);
  const validTarget=targetReturnInput.trim()!==""&&Number.isFinite(targetReturnPercent)&&
    targetReturnPercent>=0&&targetReturnPercent<=500;
  const selectedReturnFlows=returns?.scenarios[name][ptc?"combinedCashflows":"coreCashflows"];
  const simulatedIrr=validPrice&&selectedReturnFlows?
    safeCalculation(()=>mode==="DCF"&&activeModel&&selected
      ?calculateAtEntryPrice(activeModel,selected,price,ptc)
      :xirrAtPurchasePrice(selectedReturnFlows,price)):null;
  const targetEntryPrice=validTarget&&selectedReturnFlows?
    safeCalculation(()=>mode==="DCF"&&activeModel&&selected
      ?calculateEntryPrice(activeModel,selected,targetReturnPercent/100,ptc)
      :entryPriceForTargetReturn(selectedReturnFlows,targetReturnPercent/100)):null;
  const currentInputs=inputs?.[name];
  const updateParameter=<K extends keyof ScenarioInputs>(key:K,value:ScenarioInputs[K])=>{
    setInputs(current=>current?{...current,[name]:{...current[name],[key]:value}}:current);
  };
  const updateForecast=(index:number,key:"emGrowth"|"iaGrowth"|"operatingMargin"|"salesToCapital",value:number)=>{
    setInputs(current=>current?{...current,[name]:{...current[name],forecast:current[name].forecast.map((row,i)=>
      i===index?{...row,[key]:value}:row)}}:current);
  };
  const decimalField=(key:string,value:number,onChange:(value:number)=>void,props:Record<string,string>={})=>{
    const draftKey=`${name}.${key}`;
    return <input {...props} type="text" inputMode="decimal" value={decimalDrafts[draftKey]??numericValue(value)}
      onChange={e=>{const raw=e.target.value;setDecimalDrafts(current=>({...current,[draftKey]:raw}));onChange(parseDecimalInput(raw));}}/>;
  };
  const restoreHistorical=()=>{
    if(!returns)return;
    if(model)setInputs(structuredClone(model.scenarios));
    setName("BASE");setPtc(true);
    setPriceInput(String(returns.referencePrice));setTargetReturnInput("12.5");
    setDecimalDrafts({});
  };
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
      {returns&&<div role="note" className="mt-4 rounded-xl border border-amber-700/60 bg-amber-950/25 p-4 text-sm text-amber-200">
        <strong>ANALYSE NON CERTIFIÉE.</strong> Ce modèle analyste importé est opérationnel et non autoritatif. Cette vue ne crée ni VALUATION_LOCK, ni score OroTitan, ni permission de publication.
      </div>}
      {filename&&<p className="mt-2 text-xs text-slate-400">Fichier ouvert : {filename}</p>}
      {error&&<p className="mt-3 text-sm text-rose-300" role="alert">{error}</p>}
    </section>
    {returns&&<section aria-label="Modes de simulation disponibles" className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div><h2 className="text-lg font-semibold text-white">Mode disponible</h2>
          <p className="mt-1 text-xs text-slate-400">Run : <code>{returns.runId}</code> · Cutoff : {returns.cutoff}</p>
          {dcfCompatibilityError&&<p className="mt-2 text-xs text-amber-200">{dcfCompatibilityError==="DCF_SOURCE_HASH_UNQUALIFIED"
            ?"Le DCF Schneider est temporairement réservé au fichier original qualifié (empreinte SHA-256 des octets importés)."
            :`DCF Schneider indisponible pour cet import (${dcfCompatibilityError}).`} Le simulateur de rendement P1.1 reste disponible.</p>}
        </div>
        <div className="flex flex-wrap gap-2" role="group" aria-label="Choisir le mode de simulation">
          <button type="button" aria-pressed={mode==="RETURN"} onClick={()=>setMode("RETURN")}
            className={`rounded-lg border px-3 py-2 text-sm ${mode==="RETURN"?"border-cyan-400 text-cyan-200":"border-slate-700 text-slate-300"}`}>Rendement historique P1.1</button>
          {model&&<button type="button" aria-pressed={mode==="DCF"} onClick={()=>setMode("DCF")}
            className={`rounded-lg border px-3 py-2 text-sm ${mode==="DCF"?"border-cyan-400 text-cyan-200":"border-slate-700 text-slate-300"}`}>DCF dynamique Schneider</button>}
        </div>
      </div>
      <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
        <nav aria-label="Choisir le scénario" className="grid grid-cols-3 gap-2">
          {SCENARIOS.map(s=><button key={s} type="button" aria-pressed={name===s} onClick={()=>setName(s)}
            className={`rounded-lg border px-3 py-2 text-sm font-semibold ${name===s?"border-cyan-400 bg-cyan-950/50 text-cyan-200":"border-slate-700 bg-slate-900 text-slate-300"}`}>{s}</button>)}
        </nav>
        <div className="flex flex-wrap items-center gap-4">
          <label className="flex items-center gap-2 text-sm text-slate-200">
            <input type="checkbox" checked={ptc} onChange={e=>setPtc(e.target.checked)} className="accent-cyan-400"/>Inclure l&apos;effet PTC
          </label>
          <button type="button" onClick={restoreHistorical} className="rounded-lg border border-slate-700 px-3 py-2 text-sm font-semibold text-slate-200 hover:border-cyan-500">Réinitialiser</button>
        </div>
      </div>
    </section>}
    {returns&&data&&mode==="DCF"&&model&&currentInputs?<>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-xs text-slate-400">DCF Schneider dynamique · reconstruction non certifiée · cutoff conservé : {data.cutoff}</p>
      </div>
      <section className="rounded-xl border border-amber-700/50 bg-amber-950/20 p-4 text-sm text-amber-100">
        <strong>Reconstruction indépendante non certifiée.</strong> Les conventions du replay historique sont distinguées des ponts déduits et contrôlés par la réconciliation P1.2. Les FCFF PTC sont importés et restent fixes ; leur génération amont n&apos;est pas réconciliée. Aucune valeur Registry n&apos;est modifiée.
      </section>
      <section aria-label="Hypothèses dynamiques" className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div><h2 className="text-lg font-semibold text-white">Hypothèses · {name}</h2>
            <p className="mt-1 text-xs text-slate-400">Les croissances, marges et ventes/capital sont déduites des projections importées ; elles sont modifiables et recalculent le modèle localement.</p>
          </div>
          <span className="text-xs text-slate-400">Taux affichés en % · valeurs d&apos;entrée modifiables</span>
        </div>
        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {([
            ["Fiscalité effective %", "taxRate", currentInputs.taxRate*100, (v:number)=>updateParameter("taxRate",v/100)],
            ["WACC core %", "coreWacc", currentInputs.coreWacc*100, (v:number)=>updateParameter("coreWacc",v/100)],
            ["Croissance terminale core %", "coreTerminalGrowth", currentInputs.coreTerminalGrowth*100, (v:number)=>updateParameter("coreTerminalGrowth",v/100)],
            ["ROIIC terminal %", "terminalRoiic", currentInputs.terminalRoiic*100, (v:number)=>updateParameter("terminalRoiic",v/100)],
            ["FCFF stub 2026 · Md€", "stubFcffB", currentInputs.stubFcffB, (v:number)=>updateParameter("stubFcffB",v)],
            ["Dette nette initiale · Md€", "initialNetDebtB", currentInputs.initialNetDebtB, (v:number)=>updateParameter("initialNetDebtB",v)],
            ["Actions externes · M", "externalSharesM", currentInputs.externalSharesM, (v:number)=>updateParameter("externalSharesM",v)],
          ] as const).map(([label,key,value,onChange])=><label key={key} className="block text-xs text-slate-300">
            {label}{decimalField(String(key),value,onChange,{"aria-label":label,"className":"mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"})}
          </label>)}
        </div>
        <div className="mt-5 overflow-x-auto">
          <table className="w-full min-w-[700px] text-sm">
            <thead className="text-left text-xs text-slate-400"><tr><th className="py-2">Année</th><th>Croissance EM %</th><th>Croissance IA %</th><th>Marge EBIT %</th><th>Ventes / capital</th></tr></thead>
            <tbody className="divide-y divide-slate-800">
              {currentInputs.forecast.map((row,index)=><tr key={row.year}>
                <th className="py-2 pr-2 text-left font-medium text-white">{row.year}</th>
                {(["emGrowth","iaGrowth","operatingMargin"] as const).map(key=><td key={key} className="p-1">
                  {decimalField(`${row.year}.${key}`,row[key]*100,v=>updateForecast(index,key,v/100),{"aria-label":`${row.year} ${key}`,"className":"w-28 rounded border border-slate-700 bg-slate-950 px-2 py-2 text-white"})}
                </td>)}
                <td className="p-1">{decimalField(`${row.year}.salesToCapital`,row.salesToCapital,v=>updateForecast(index,"salesToCapital",v),{"aria-label":`${row.year} sales to capital`,"className":"w-28 rounded border border-slate-700 bg-slate-950 px-2 py-2 text-white"})}</td>
              </tr>)}
            </tbody>
          </table>
        </div>
        {ptc&&<fieldset className="mt-5 rounded-lg border border-slate-800 p-4">
          <legend className="px-2 text-sm font-semibold text-white">Acquisition PTC · paramètres de valorisation vérifiés</legend>
          <p className="text-xs text-slate-400">Les FCFF PTC annuels restent ceux importés. WACC, croissance terminale PTC et EV agissent uniquement dans le pont de valorisation documenté. La date de clôture reste celle du modèle importé.</p>
          <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <label className="text-xs text-slate-300">WACC PTC %{decimalField("ptcWacc",currentInputs.ptcWacc*100,v=>updateParameter("ptcWacc",v/100),{"aria-label":"WACC PTC %","className":"mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"})}</label>
            <label className="text-xs text-slate-300">Croissance terminale PTC %{decimalField("ptcTerminalGrowth",currentInputs.ptcTerminalGrowth*100,v=>updateParameter("ptcTerminalGrowth",v/100),{"aria-label":"Croissance terminale PTC %","className":"mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"})}</label>
            <label className="text-xs text-slate-300">Enterprise value PTC · Md€{decimalField("ptcPurchaseEvB",currentInputs.ptcPurchaseEvB,v=>updateParameter("ptcPurchaseEvB",v),{"aria-label":"Enterprise value PTC · Md€","className":"mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"})}</label>
            <label className="text-xs text-slate-300">Date de clôture · verrouillée<input type="date" disabled value={model.ptcCloseDate} className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-400"/></label>
          </div>
        </fieldset>}
      </section>
      {calculationError&&<p className="rounded-lg border border-rose-700 bg-rose-950/40 p-3 text-sm text-rose-200" role="alert">
        Calcul suspendu : hypothèse invalide ou convergence impossible ({calculationError}). Aucun résultat n&apos;est affiché. Corrigez la saisie ou réinitialisez les hypothèses.
      </p>}
      {results&&selected&&fair!==null&&<>
      <section aria-label="Indicateurs recalculés" className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <Field name="Cours historique au cutoff" value={euro(data.referencePrice)}/>
        <Field name="Juste valeur dynamique" value={euro(fair)}/>
        <Field name="Potentiel au prix simulé" value={upside===null?"Prix invalide":percent(upside)}/>
        <Field name="Marge de sécurité" value={safety===null?"Prix invalide":percent(safety)}/>
        <Field name="TRI au prix simulé · ACT/365" value={simulatedIrr===null?"Non calculable":percent(simulatedIrr)}/>
      </section>
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="mb-1 text-lg font-semibold text-white">Comparer les scénarios</h2>
          <p className="mb-4 text-xs text-slate-400">Valeur par action recalculée au cutoff, avec ou sans PTC.</p>
          <div className="space-y-4">{SCENARIOS.map(s=>{
            const v=ptc?results[s].combinedFairValue:results[s].coreFairValue;
            const max=Math.max(1,...SCENARIOS.map(key=>ptc?results[key].combinedFairValue:results[key].coreFairValue));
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
          <input id="test-entry" type="text" inputMode="decimal" value={priceInput}
            onChange={e=>setPriceInput(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-4 py-3 text-lg text-white"/>
          <label htmlFor="target-return" className="mt-4 block text-sm text-slate-300">Rendement annuel cible (ACT/365, %)</label>
          <input id="target-return" type="text" inputMode="decimal" value={targetReturnInput}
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
                <td className="py-3 text-right font-semibold">{activeModel&&selected&&safeCalculation(()=>calculateEntryPrice(activeModel,selected,rate,ptc))!==null
                  ?euro(safeCalculation(()=>calculateEntryPrice(activeModel,selected,rate,ptc))!):"Non calculable"}</td>
              </tr>)}
            </tbody>
          </table>
        </section>
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-lg font-semibold text-white">Ponts recalculés</h2>
          <dl className="mt-3 space-y-3 text-sm text-slate-300">
            {([
              ["WACC core",percent(currentInputs.coreWacc)],
              ["WACC PTC",percent(currentInputs.ptcWacc)],
              ["Dette nette à la sortie · core",selected.netDebtAtExit.core.toFixed(2)+" Md€"],
              ["Dette nette à la sortie · avec PTC",selected.netDebtAtExit.combined.toFixed(2)+" Md€"],
              ["NPV PTC",selected.ptcNpvB.toFixed(2)+" Md€"],
              ["Prix de sortie · core",euro(selected.coreExitPrice)],
              ["Prix de sortie · avec PTC",euro(selected.combinedExitPrice)],
            ] as const).map(([k,v])=><div key={k} className="flex justify-between gap-4">
              <dt className="text-slate-400">{k}</dt><dd className="font-medium text-white">{v}</dd>
            </div>)}
          </dl>
        </section>
      </div>
      <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <h2 className="text-lg font-semibold text-white">Recalcul annuel · FCFF core</h2>
        <div className="mt-3 overflow-x-auto"><table className="w-full min-w-[650px] text-sm">
          <thead className="text-left text-xs text-slate-400"><tr><th className="py-2">Exercice</th><th>Date</th><th>Chiffre d&apos;affaires</th><th>NOPAT</th><th>Réinvestissement</th><th>FCFF core</th><th>FCFF PTC importé</th></tr></thead>
          <tbody className="divide-y divide-slate-800">{selected.forecast.map(row=><tr key={row.year}>
            <td className="py-2">{row.year}</td><td>{row.date}</td><td>{row.revenueB.toFixed(2)}</td><td>{row.nopatB.toFixed(2)}</td>
            <td>{row.reinvestmentB.toFixed(2)}</td><td>{row.coreFcffB.toFixed(2)}</td><td>{row.importedPtcFcffB.toFixed(3)}</td>
          </tr>)}</tbody>
        </table></div>
      </section>
      <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <h2 className="text-lg font-semibold text-white">Comparaison au JSON original</h2>
        <p className="mt-1 text-xs text-slate-400">Écart entre l&apos;hypothèse historique importée et le recalcul courant. Le prix d&apos;achat n&apos;affecte pas la juste valeur.</p>
        <div className="mt-3 overflow-x-auto"><table className="w-full min-w-[600px] text-sm">
          <thead className="text-left text-xs text-slate-400"><tr><th className="py-2">Scénario</th><th>JV core · originale</th><th>JV core · courante</th><th>JV PTC incluse · originale</th><th>JV PTC incluse · courante</th></tr></thead>
          <tbody className="divide-y divide-slate-800">{SCENARIOS.map(s=><tr key={s}><th className="py-2 text-left">{s}</th>
            <td>{euro(data.scenarios[s].coreFairValue)}</td><td>{euro(results[s].coreFairValue)}</td>
            <td>{euro(data.scenarios[s].combinedFairValue)}</td><td>{euro(results[s].combinedFairValue)}</td>
          </tr>)}</tbody>
        </table></div>
      </section>
      </>}
      <p className="text-xs text-slate-500">Reconstruction opérationnelle non certifiée · date de valorisation conservée au {data.cutoff} · calcul source : {data.calculationDate}. Prix simulé historique distinct d&apos;un investissement réalisé aujourd&apos;hui. Aucun score, gate ou résultat Registry n&apos;est modifié.</p>
    </>:returns&&mode==="RETURN"?<section aria-label="Simulateur de rendement P1.1" className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <h2 className="text-lg font-semibold text-white">Simulateur de rendement historique · P1.1</h2>
      <p className="mt-1 text-sm text-slate-400">TRI et prix d&apos;entrée calculés directement depuis les flux actionnaires datés importés, au cutoff {returns.cutoff}. Aucune projection DCF Schneider n&apos;est utilisée dans ce mode.</p>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <label htmlFor="test-entry" className="text-sm text-slate-300">Prix d&apos;achat hypothétique (€/action)
          <input id="test-entry" type="text" inputMode="decimal" value={priceInput} onChange={e=>setPriceInput(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-4 py-3 text-lg text-white"/>
        </label>
        <label htmlFor="target-return" className="text-sm text-slate-300">Rendement annuel cible ACT/365 (%)
          <input id="target-return" type="text" inputMode="decimal" value={targetReturnInput} onChange={e=>setTargetReturnInput(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-4 py-3 text-lg text-white"/>
        </label>
      </div>
      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        <Field name="TRI historique simulé · ACT/365" value={simulatedIrr===null?"Entrée ou flux invalides":percent(simulatedIrr)}/>
        <Field name="Prix d&apos;entrée au rendement cible" value={targetEntryPrice===null?"Rendement ou flux invalides":euro(targetEntryPrice)}/>
        <Field name="Cours historique au cutoff" value={euro(returns.referencePrice)}/>
      </div>
      <p className="mt-4 text-xs text-amber-200">Le prix hypothétique est appliqué au cutoff historique. Il ne représente pas un achat réalisé aujourd&apos;hui.</p>
    </section>:<p className="text-sm text-slate-500">Charge un fichier JSON de valorisation pour afficher ses résultats, sans import en base.</p>}
  </main>;
}
