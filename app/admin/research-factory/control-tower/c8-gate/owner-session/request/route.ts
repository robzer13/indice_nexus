import {NextRequest,NextResponse} from 'next/server';
import {requireAdminSession} from '@/lib/auth/admin-session';
import {createSoloOwnerAuthClient} from '@/lib/auth/c8-solo-owner';
import {isHostedC8SoloOwnerEnabled,isHostedShadowResearchEnabled} from
 '@/lib/orotitan-equity/product/hosted-shadow-research-gate';

export const runtime='nodejs';export const dynamic='force-dynamic';
const headers={'Cache-Control':'private, no-store'};
const fail=(error:string,status=400)=>NextResponse.json({ok:false,error},{status,headers});
export async function POST(req:NextRequest){
 const hostedResearch=isHostedShadowResearchEnabled(process.env);
 const c8SoloOwnerOnly=isHostedC8SoloOwnerEnabled(process.env)&&!hostedResearch;
 if(!hostedResearch&&!c8SoloOwnerOnly)return fail('SHADOW_ONLY',404);
 try{await requireAdminSession();}catch{return fail('UNAUTHORIZED',401);}
 if(req.headers.get('origin')!==new URL(req.url).origin)return fail('ORIGIN_MISMATCH',403);
 if(req.headers.get('content-type')?.split(';')[0]?.trim()!=='application/json')return fail('REQUEST_INVALID');
 let email='',milestone:'J0'|'J1'=c8SoloOwnerOnly?'J1':'J0';try{const body=await req.json() as {email?:unknown;milestone?:unknown};
  if(Object.keys(body).some(k=>!['email','milestone'].includes(k))||typeof body.email!=='string'||
    (body.milestone!==undefined&&body.milestone!=='J0'&&body.milestone!=='J1'))return fail('REQUEST_INVALID');
  email=body.email.trim();milestone=(body.milestone as 'J0'|'J1'|undefined)??(c8SoloOwnerOnly?'J1':'J0');}catch{return fail('REQUEST_INVALID');}
 if(c8SoloOwnerOnly&&milestone!=='J1')return fail('C8_SOLO_OWNER_SCOPE_ONLY',403);
 if(email.length>254||!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email))return fail('REQUEST_INVALID');
 try{const {client}=createSoloOwnerAuthClient(process.env,milestone);
  const {error}=await client.auth.signInWithOtp({email,options:{shouldCreateUser:false}});
  if(error)return fail('OWNER_OTP_REQUEST_REJECTED',403);
  return NextResponse.json({ok:true,status:'OTP_REQUESTED'},{headers});
 }catch{return fail('OWNER_AUTH_UNAVAILABLE',503);}
}
