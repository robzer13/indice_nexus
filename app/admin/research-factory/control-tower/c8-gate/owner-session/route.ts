import {NextRequest,NextResponse} from 'next/server';
import {requireAdminSession} from '@/lib/auth/admin-session';
import {requireSoloOwnerAttestation} from '@/lib/auth/c8-solo-owner';
import {isHostedShadowResearchEnabled} from '@/lib/orotitan-equity/product/hosted-shadow-research-gate';
export const runtime='nodejs';export const dynamic='force-dynamic';
const headers={'Cache-Control':'private, no-store'};
export async function GET(req:NextRequest){
 if(!isHostedShadowResearchEnabled(process.env))return NextResponse.json({ok:false,error:'SHADOW_ONLY'},{status:404,headers});
 const milestone=new URL(req.url).searchParams.get('milestone')??'J0';
 if(milestone!=='J0'&&milestone!=='J1')return NextResponse.json({ok:false,error:'C8_SOLO_MILESTONE_UNSUPPORTED'},{status:400,headers});
 try{await requireAdminSession();await requireSoloOwnerAttestation(process.env,milestone);
  return NextResponse.json({ok:true,authenticated:true,provider:'SUPABASE_AUTH',milestone},{headers});
 }catch{return NextResponse.json({ok:true,authenticated:false},{headers});}
}
