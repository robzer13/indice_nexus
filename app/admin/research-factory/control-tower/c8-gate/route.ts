import {NextRequest,NextResponse} from 'next/server';
import {requireAdminSession} from '@/lib/auth/admin-session';
import {isHostedShadowResearchEnabled,isHostedC8ReadOnlyEnabled,
 isHostedC8SoloOwnerEnabled,isC8ReadOnlyRequested} from
 '@/lib/orotitan-equity/product/hosted-shadow-research-gate';
import {getC8GateReadClient} from
 '@/lib/orotitan-equity/product/c8-gate-read-server';

export const runtime='nodejs';
export const dynamic='force-dynamic';
const headers={'Cache-Control':'private, no-store'};
const fail=(error:string,status=409)=>NextResponse.json({
 ok:false,error,accepted:false,stageStarted:false,published:false,
},{status,headers});

export async function GET(req:NextRequest){
 const hostedResearch=isHostedShadowResearchEnabled(process.env);
 const c8SoloOwnerOnly=isHostedC8SoloOwnerEnabled(process.env)&&!hostedResearch;
 if(!(isHostedC8ReadOnlyEnabled(process.env)||c8SoloOwnerOnly||hostedResearch))
  return fail('SHADOW_ONLY',404);
 try{await requireAdminSession();}catch{return fail('UNAUTHORIZED',401);}
 const milestone=new URL(req.url).searchParams.get('milestone')??'J0';
 if(!/^J[0-8]$/.test(milestone))return fail('J0_C8_MILESTONE_INVALID',400);
 if(c8SoloOwnerOnly&&milestone!=='J1')return fail('C8_SOLO_OWNER_SCOPE_ONLY',403);
 try{
  const client=getC8GateReadClient();
  const [check,control,milestoneControl,reviews,decisions]=await Promise.all([
   client.rpc('orotitan_j0_c8_read_gate_v1',{p_milestone:milestone}),
   client.from('orotitan_j0_c8_acceptance_control_v1')
    .select('enabled,activation_authority_ref').eq('lock_name','GLOBAL_SHADOW').single(),
   client.from('orotitan_j0_c8_milestone_activation_v1')
    .select('enabled').eq('milestone_code',milestone).single(),
   client.from('orotitan_j0_c8_reviews_v1')
    .select('review_id',{count:'exact',head:true}).eq('milestone_code',milestone),
   client.from('orotitan_j0_c8_decisions_v1')
    .select('decision_id',{count:'exact',head:true}).eq('milestone_code',milestone),
  ]);
  const evidence=await client.from('orotitan_j0_events_v1')
   .select('event_id,event_seq,event_type,title,evidence_ref,operator_details,verification_state,verified_snapshot')
   .eq('milestone_code',milestone).eq('event_type','EVIDENCE_RECORDED')
   .order('event_seq',{ascending:true}).limit(1000);
  if(check.error||!check.data||control.error||!control.data||
     milestoneControl.error||!milestoneControl.data||
     reviews.error||reviews.count===null||
     decisions.error||decisions.count===null||evidence.error||!evidence.data||
     evidence.data.length>=1000||
     check.data.milestone!==milestone||
     check.data.preparedReviews!==reviews.count||
     check.data.accepted!==(decisions.count>0)||
     check.data.acceptanceEnabled!==(
      control.data.enabled===true&&milestoneControl.data.enabled===true))
   return fail('J0_C8_READBACK_MISMATCH',503);
  const runtimeGoEnabled=!isC8ReadOnlyRequested(process.env)&&
   process.env.OROTITAN_C8_ACCEPTANCE_GO_ENABLED==='1';
  const lockActive=control.data.enabled===true&&milestoneControl.data.enabled===true;
  return NextResponse.json({
   ok:true,scope:'SHADOW_ONLY',milestone,
   gate:{...check.data,
    acceptanceAllowedNow:check.data.acceptanceAllowedNow===true&&runtimeGoEnabled},
   activationLocked:!lockActive||!runtimeGoEnabled,
   proofs:evidence.data.map(row=>({
    eventId:row.event_id,title:row.title,
    criterionIndex:Number((row.operator_details as Record<string,unknown>)?.criterionIndex),
    verified:row.verification_state==='VERIFIED_DIRECT_REGISTRY_READBACK'&&row.verified_snapshot!==null,
    eventSeq:row.event_seq,evidenceRef:row.evidence_ref,
    operatorDetails:row.operator_details,verifiedSnapshot:row.verified_snapshot,
   })),
   preparedReviews:reviews.count,
   persistedDecisions:decisions.count,
   accepted:decisions.count>0,
   // Never report future/implicit approval from a missing decision.
   humanGoRequired:true,stageStarted:false,published:false,
  },{headers});
 }catch{return fail('J0_C8_GATE_UNAVAILABLE',503);}
}
