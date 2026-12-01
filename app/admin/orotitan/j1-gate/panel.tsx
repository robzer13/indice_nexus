'use client';
import {useRef,useState} from 'react';
import {useRouter} from 'next/navigation';

type Proof=Readonly<{eventId:string;title:string;criterionIndex:number;verified:boolean;
 eventSeq:number;evidenceRef:string;operatorDetails:unknown;verifiedSnapshot:unknown}>;
type Gate=Readonly<{eligibleForReview:boolean;missingEvidenceIndices:readonly number[];
 openBlockers:number;journalWatermark:number;alreadyAccepted:boolean;
 acceptanceAllowedNow:boolean}>;
type GateResponse=Readonly<{ok:true;scope:'SHADOW_ONLY';gate:Gate;
 activationLocked:boolean;preparedReviews:number;persistedDecisions:number;
 accepted:boolean;proofs:readonly Proof[]}>;
type ReviewReceipt=Readonly<{ok:true;status:string;reviewId:string;reviewSha256:string;
 persistedReadbackVerified:true;accepted:false;governanceMode:'STANDARD_TWO_PERSON'|'SOLO_OWNER'}>;

const api='/admin/research-factory/control-tower/c8-gate';
export function J1C8GatePanel(){
 const router=useRouter();
 const reviewKey=useRef<string|null>(null);
 const decisionKey=useRef<string|null>(null);
 const [loading,setLoading]=useState(false);
 const [gate,setGate]=useState<GateResponse|null>(null);
 const [error,setError]=useState('');
 const [proofIds,setProofIds]=useState<string[]>(Array(7).fill(''));
 const [auditRef,setAuditRef]=useState('');
 const [auditSha,setAuditSha]=useState('');
 const [reviewer,setReviewer]=useState('');
 const [receipt,setReceipt]=useState<ReviewReceipt|null>(null);
 const [mode,setMode]=useState<'STANDARD_TWO_PERSON'|'SOLO_OWNER'>('STANDARD_TWO_PERSON');
 const [ownerEmail,setOwnerEmail]=useState('');
 const [ownerOtp,setOwnerOtp]=useState('');
 const [ownerAuthenticated,setOwnerAuthenticated]=useState(false);
 const [approver,setApprover]=useState('');
 const [authorityRef,setAuthorityRef]=useState('');
 const [consent,setConsent]=useState('');
 const [decisionResult,setDecisionResult]=useState('');
 const [technicalReview,setTechnicalReview]=useState({
  author:'',implementationAuthor:'',aiAssistance:'',method:'',findings:'',limitations:'',blockers:'NONE',
  conclusion:'INCONCLUSIVE' as 'CONCLUSIVE'|'INCONCLUSIVE',reportRef:'',reportSha256:'',
 });

 async function ownerAction(action:'request'|'verify'|'logout'){
  setLoading(true);setError('');
  try{
   const body=action==='request'?{email:ownerEmail.trim(),milestone:'J1'}:
    action==='verify'?{email:ownerEmail.trim(),token:ownerOtp.trim(),milestone:'J1'}:undefined;
   const response=await fetch(api+'/owner-session/'+action,{method:'POST',
    credentials:'same-origin',cache:'no-store',
    headers:body?{'Content-Type':'application/json'}:undefined,
    body:body?JSON.stringify(body):undefined});
   const value=await response.json() as {ok?:boolean;error?:string};
   if(!response.ok||value.ok!==true)throw Error(value.error??'Session owner refusée');
   if(action==='verify'){
    const check=await fetch(api+'/owner-session?milestone=J1',
     {cache:'no-store',credentials:'same-origin'});
    const checked=await check.json() as {ok?:boolean;authenticated?:boolean};
    setOwnerAuthenticated(check.ok&&checked.ok===true&&checked.authenticated===true);
    if(!checked.authenticated)throw Error('OWNER_ATTESTATION_REQUIRED');
   }else if(action==='logout')setOwnerAuthenticated(false);
  }catch(e){setError(e instanceof Error?e.message:'Session owner indisponible');}
  finally{setLoading(false);}
 }

 async function inspect(){
  setLoading(true);setError('');
  try{
   const response=await fetch(api+'?milestone=J1',{cache:'no-store',credentials:'same-origin'});
   const value:unknown=await response.json();
   if(!response.ok||!value||typeof value!=='object'||!('ok' in value)||value.ok!==true)
    throw Error(value&&typeof value==='object'&&'error' in value?String(value.error):'C8 J1 indisponible');
   setGate(value as GateResponse);
  }catch(e){setGate(null);setError(e instanceof Error?e.message:'C8 J1 indisponible');}
  finally{setLoading(false);}
 }

 async function prepare(){
  if(loading||!gate?.gate.eligibleForReview||new Set(proofIds).size!==7)return;
  if(!reviewKey.current)reviewKey.current='orotitan:c8:review:'+crypto.randomUUID();
  setLoading(true);setError('');setReceipt(null);
  try{
   const response=await fetch(api+'/prepare',{method:'POST',credentials:'same-origin',
    cache:'no-store',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({reviewKey:reviewKey.current,milestone:'J1',auditRef:auditRef.trim(),
     auditSha256:auditSha.trim(),reviewerLabel:mode==='SOLO_OWNER'?'owner':reviewer.trim(),
     evidenceEventIds:proofIds,governanceMode:mode,technicalReview})});
   const value:unknown=await response.json();
   if(!response.ok||!value||typeof value!=='object'||!('ok' in value)||value.ok!==true)
    throw Error(value&&typeof value==='object'&&'error' in value?String(value.error):'Préparation refusée');
   const entry=value as ReviewReceipt;
   if(entry.accepted!==false||entry.persistedReadbackVerified!==true)
    throw Error('J1_REVIEW_READBACK_INVALID');
   setReceipt(entry);router.refresh();
  }catch(e){setError(e instanceof Error?e.message:'Préparation impossible');}
  finally{setLoading(false);}
 }

 async function accept(){
  if(loading||!receipt||!gate?.gate.acceptanceAllowedNow)return;
  if(consent!==(mode==='SOLO_OWNER'?'ACCEPTER J1 SHADOW EN MODE SOLO':'ACCEPTER J1 SHADOW'))return;
  if(mode==='SOLO_OWNER'&&!ownerAuthenticated)return;
  if(!decisionKey.current)decisionKey.current='orotitan:c8:decision:'+crypto.randomUUID();
  setLoading(true);setError('');setDecisionResult('');
  try{
   const response=await fetch(api+'/accept',{method:'POST',credentials:'same-origin',
    cache:'no-store',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({decisionKey:decisionKey.current,reviewId:receipt.reviewId,
     reviewSha256:receipt.reviewSha256,approverLabel:mode==='SOLO_OWNER'?'owner':approver.trim(),
     consentPhrase:consent,authorityRef:authorityRef.trim(),governanceMode:mode})});
   const value:unknown=await response.json();
   if(!response.ok||!value||typeof value!=='object'||!('ok' in value)||value.ok!==true)
    throw Error(value&&typeof value==='object'&&'error' in value?String(value.error):'Décision refusée');
   const item=value as {decisionId?:string;accepted?:boolean;persistedReadbackVerified?:boolean};
   if(item.accepted!==true||item.persistedReadbackVerified!==true)
    throw Error('J1_DECISION_READBACK_INVALID');
   setDecisionResult('Décision persistée : '+item.decisionId);router.refresh();
  }catch(e){setError(e instanceof Error?e.message:'Acceptation impossible');}
  finally{setLoading(false);}
 }

 return <section className="space-y-4 rounded-xl border border-amber-700 bg-slate-950 p-5">
  <h2 className="text-xl font-bold text-white">C8 J1 · dossier de preuves et C8</h2>
  <p className="text-sm text-slate-300">STANDARD_TWO_PERSON reste disponible. SOLO_OWNER est limité à J1,
   exige une session SHADOW Auth et la référence exacte de l’amendement ratifié. Les verrous sont
   contrôlés côté serveur et SQL ; cette page ne les active pas.</p>
  <label className="block space-y-1 text-sm"><span>Mode</span>
   <select value={mode} disabled={loading||receipt!==null} onChange={event=>{
    setMode(event.target.value as typeof mode);setConsent('');setOwnerAuthenticated(false);
   }} className="w-full rounded border border-slate-600 bg-slate-900 p-2">
    <option value="STANDARD_TWO_PERSON">STANDARD_TWO_PERSON</option>
    <option value="SOLO_OWNER">SOLO_OWNER · J1 uniquement</option>
   </select>
  </label>
  {mode==='SOLO_OWNER'&&<div className="space-y-2 rounded border border-amber-700 p-3">
   <p className="text-xs text-amber-100">L’Auth vérifie le compte owner configuré, l’adresse confirmée et
    le caractère non anonyme. Ce contrôle n’atteste pas l’identité civile.</p>
   <input type="email" autoComplete="email" placeholder="Email du compte owner SHADOW"
    value={ownerEmail} onChange={event=>setOwnerEmail(event.target.value)}
    className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
   <div className="flex gap-2">
    <button type="button" disabled={loading||!ownerEmail.trim()} onClick={()=>void ownerAction('request')}
     className="rounded border border-cyan-500 px-3 py-2 disabled:opacity-50">Envoyer l’OTP</button>
    <input inputMode="numeric" autoComplete="one-time-code" placeholder="Code OTP" value={ownerOtp}
     onChange={event=>setOwnerOtp(event.target.value)} className="min-w-0 flex-1 rounded border border-slate-600 bg-slate-900 p-2"/>
    <button type="button" disabled={loading||!/^\d{6,10}$/.test(ownerOtp)} onClick={()=>void ownerAction('verify')}
     className="rounded border border-emerald-500 px-3 py-2 disabled:opacity-50">Vérifier</button>
   </div>
   <p className="text-xs">Session J1 : {ownerAuthenticated?'ATTESTÉE':'NON ATTESTÉE'}</p>
   {ownerAuthenticated&&<button type="button" onClick={()=>void ownerAction('logout')} className="text-xs underline">Déconnecter l’owner</button>}
  </div>}
  <button type="button" onClick={()=>void inspect()} disabled={loading}
   className="rounded border border-cyan-500 px-4 py-2 text-cyan-200 disabled:opacity-50">
   {loading?'Contrôle en cours…':'Lire le gate J1, les preuves et les verrous'}
  </button>
  {gate&&<>
   <div className="space-y-1 rounded border border-slate-700 p-3 text-sm">
    <p>J1 — préparation : <strong>{gate.gate.eligibleForReview?'ADMISSIBLE':'BLOQUÉE'}</strong></p>
    <p>Blocages ouverts : {gate.gate.openBlockers}</p>
    <p>Critères sans preuve : {gate.gate.missingEvidenceIndices.length?gate.gate.missingEvidenceIndices.join(', '):'aucun'}</p>
    <p>Watermark du journal : #{gate.gate.journalWatermark}</p>
    <p>Revues : {gate.preparedReviews} · Décisions : {gate.persistedDecisions}</p>
    <p>Acceptation : {gate.activationLocked?'VERROUILLÉE':'verrous actifs — GO runtime requis'}</p>
   </div>
   <section className="space-y-2 rounded border border-slate-700 p-3">
    <h3 className="font-semibold text-white">Observations rattachées à J1</h3>
    {gate.proofs.length===0?<p className="text-sm text-slate-400">Aucune preuve J1 enregistrée.</p>:
     gate.proofs.map(proof=><details key={proof.eventId} className="rounded bg-slate-900 p-3 text-sm">
      <summary className="cursor-pointer">C{proof.criterionIndex} · {proof.title} · {proof.eventId}</summary>
      <dl className="mt-2 grid gap-2 text-xs text-slate-300">
       <div><dt className="font-semibold">Référence d’observation</dt><dd className="break-all font-mono">{proof.evidenceRef}</dd></div>
       <div><dt className="font-semibold">Détails opérateur</dt><dd><pre className="whitespace-pre-wrap break-words">{JSON.stringify(proof.operatorDetails,null,2)}</pre></dd></div>
       {proof.verifiedSnapshot!==null&&<div><dt className="font-semibold">Instantané de relecture Registry</dt><dd><pre className="whitespace-pre-wrap break-words">{JSON.stringify(proof.verifiedSnapshot,null,2)}</pre></dd></div>}
      </dl>
     </details>)}
   </section>
  </>}
  {gate?.gate.eligibleForReview&&!gate.accepted&&<div className="space-y-3">
   <h3 className="font-bold">Préparer le dossier — sans accepter J1</h3>
   <p className="text-xs text-slate-400">Examine chaque observation ci-dessus, le rapport d’audit figé,
    ses constats, ses limites et ses blocages. Le dossier doit présenter une preuve exacte par critère C1–C7,
    et une revue technique contradictoire distincte de l’implémentation. Le rapport technique doit identifier
    son auteur, sa méthode, ses constats, ses limites et ses blocages. Une assistance IA doit être signalée
    et ne constitue pas une deuxième approbation humaine.</p>
   <div className="grid gap-2 md:grid-cols-2">
    {Array.from({length:7},(_,index)=>{
     const options=gate.proofs.filter(proof=>proof.criterionIndex===index+1);
     return <label key={index} className="space-y-1 text-sm"><span>C{index+1} · preuve</span>
      <select value={proofIds[index]} disabled={loading} onChange={event=>setProofIds(old=>old.map((id,i)=>i===index?event.target.value:id))}
       className="w-full rounded border border-slate-600 bg-slate-900 p-2">
       <option value="">Sélectionner</option>
       {options.map(proof=><option key={proof.eventId} value={proof.eventId}>{proof.title.slice(0,65)} · {proof.eventId.slice(0,8)}</option>)}
      </select>
     </label>;
    })}
    <label className="space-y-1 text-sm"><span>Rapport d’audit figé — commit GitHub</span>
     <input value={auditRef} onChange={event=>setAuditRef(event.target.value)} className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>SHA-256 exact du rapport</span>
     <input value={auditSha} onChange={event=>setAuditSha(event.target.value)} className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>Rapport immuable de revue technique contradictoire</span>
     <input value={technicalReview.reportRef} onChange={event=>setTechnicalReview(old=>({...old,reportRef:event.target.value}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>SHA-256 exact du rapport technique</span>
     <input value={technicalReview.reportSha256} onChange={event=>setTechnicalReview(old=>({...old,reportSha256:event.target.value}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>Auteur de la revue technique distincte</span>
     <input value={technicalReview.author} onChange={event=>setTechnicalReview(old=>({...old,author:event.target.value}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>Auteur de l’implémentation (distinct du réviseur)</span>
     <input value={technicalReview.implementationAuthor} onChange={event=>setTechnicalReview(old=>({...old,implementationAuthor:event.target.value}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>Déclaration d’assistance IA (obligatoire)</span>
     <textarea value={technicalReview.aiAssistance} onChange={event=>setTechnicalReview(old=>({...old,aiAssistance:event.target.value}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>Méthode d’examen</span>
     <textarea value={technicalReview.method} onChange={event=>setTechnicalReview(old=>({...old,method:event.target.value}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>Constats de la revue</span>
     <textarea value={technicalReview.findings} onChange={event=>setTechnicalReview(old=>({...old,findings:event.target.value}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>Limites</span>
     <textarea value={technicalReview.limitations} onChange={event=>setTechnicalReview(old=>({...old,limitations:event.target.value}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>Blocages ouverts (NONE requis pour conclure)</span>
     <textarea value={technicalReview.blockers} onChange={event=>setTechnicalReview(old=>({...old,blockers:event.target.value}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>
    <label className="space-y-1 text-sm"><span>Conclusion technique</span>
     <select value={technicalReview.conclusion} onChange={event=>setTechnicalReview(old=>({...old,conclusion:event.target.value as 'CONCLUSIVE'|'INCONCLUSIVE'}))}
      className="w-full rounded border border-slate-600 bg-slate-900 p-2">
      <option value="INCONCLUSIVE">INCONCLUSIVE</option><option value="CONCLUSIVE">CONCLUSIVE</option>
     </select>
    </label>
    {mode==='STANDARD_TWO_PERSON'&&<label className="space-y-1 text-sm"><span>Identifiant déclaré du réviseur</span>
     <input value={reviewer} onChange={event=>setReviewer(event.target.value)} className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
    </label>}
   </div>
   <button type="button" onClick={()=>void prepare()} disabled={loading||new Set(proofIds).size!==7||proofIds.some(id=>!id)||!auditRef.trim()||!/^[a-f0-9]{64}$/.test(auditSha)||!technicalReview.reportRef.trim()||!/^[a-f0-9]{64}$/.test(technicalReview.reportSha256)||technicalReview.author.trim().length<4||technicalReview.implementationAuthor.trim().length<4||technicalReview.author.trim().toLowerCase()===technicalReview.implementationAuthor.trim().toLowerCase()||technicalReview.aiAssistance.trim().length<10||technicalReview.method.trim().length<20||technicalReview.findings.trim().length<20||technicalReview.limitations.trim().length<10||technicalReview.blockers.trim().length<3||technicalReview.conclusion!=='CONCLUSIVE'||technicalReview.blockers.trim().toUpperCase()!=='NONE'||(mode==='STANDARD_TWO_PERSON'?reviewer.trim().length<4:!ownerAuthenticated)}
    className="rounded bg-cyan-300 px-4 py-2 font-semibold text-slate-950 disabled:opacity-50">Sceller et relire le dossier</button>
  </div>}
  {receipt&&<p className="break-all text-sm text-emerald-300">Revue {receipt.status} · {receipt.reviewId} · {receipt.reviewSha256} · aucune acceptation.</p>}
  {receipt&&gate?.gate.acceptanceAllowedNow&&<div className="space-y-2 border-t border-amber-800 pt-3">
   <h3 className="font-bold text-amber-200">Décision humaine distincte</h3>
   {mode==='STANDARD_TWO_PERSON'&&<input placeholder="Identifiant distinct de l’approbateur" value={approver} onChange={event=>setApprover(event.target.value)} className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>}
   <input placeholder="Référence GO_ACCEPT_J1 (mode exact)" value={authorityRef} onChange={event=>setAuthorityRef(event.target.value)} className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
   <input placeholder={mode==='SOLO_OWNER'?'ACCEPTER J1 SHADOW EN MODE SOLO':'ACCEPTER J1 SHADOW'} value={consent} onChange={event=>setConsent(event.target.value)} className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
   <button type="button" onClick={()=>void accept()} disabled={loading||(mode==='STANDARD_TWO_PERSON'&&approver.trim().length<4)||(mode==='SOLO_OWNER'&&!ownerAuthenticated)||consent!==(mode==='SOLO_OWNER'?'ACCEPTER J1 SHADOW EN MODE SOLO':'ACCEPTER J1 SHADOW')}
    className="rounded bg-rose-300 px-4 py-2 font-bold text-slate-950 disabled:opacity-50">Accepter J1 (uniquement après GO distinct)</button>
  </div>}
  {decisionResult&&<p className="text-emerald-300">{decisionResult}</p>}
  {error&&<p role="alert" className="text-rose-300">NON VALIDÉ — {error}</p>}
 </section>;
}
