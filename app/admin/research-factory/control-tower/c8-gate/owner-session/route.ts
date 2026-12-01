import {NextRequest,NextResponse} from 'next/server';
import {requireAdminSession} from '@/lib/auth/admin-session';
import {requireSoloOwnerAttestation} from '@/lib/auth/c8-solo-owner';
import {isHostedC8SoloOwnerEnabled,isHostedShadowResearchEnabled} from
 '@/lib/orotitan-equity/product/hosted-shadow-research-gate';
export const runtime='nodejs';export const dynamic='force-dynamic';
const headers={'Cache-Control':'private, no-store'};
export async function GET(req:NextRequest){
 const hostedResearch=isHostedShadowResearchEnabled(process.env);
 const c8SoloOwnerOnly=isHostedC8SoloOwnerEnabled(process.env)&&!hostedResearch;
 if(!hostedResearch&&!c8SoloOwnerOnly)return NextResponse.json({ok:false,error:'SHADOW_ONLY'},{status:404,headers});
 const milestone=new URL(req.url).searchParams.get('milestone')??(c8SoloOwnerOnly?'J1':'J0');
 if(milestone!=='J0'&&milestone!=='J1')return NextResponse.json({ok:false,error:'C8_SOLO_MILESTONE_UNSUPPORTED'},{status:400,headers});
 if(c8SoloOwnerOnly&&milestone!=='J1')return NextResponse.json({ok:false,error:'C8_SOLO_OWNER_SCOPE_ONLY'},{status:403,headers});
 try{await requireAdminSession();await requireSoloOwnerAttestation(process.env,milestone);
  return NextResponse.json({ok:true,authenticated:true,provider:'SUPABASE_AUTH',milestone},{headers});
 }catch{return NextResponse.json({ok:true,authenticated:false},{headers});}
}
