import {redirect} from 'next/navigation';
import type {Metadata} from 'next';
import {isAdminAuthenticated} from '@/lib/auth/admin-session';
import {isHostedJ2ResearchPreviewEnabled} from
 '@/lib/orotitan-equity/product/hosted-shadow-research-gate';
import {J2_PILOT_RUN_ID} from
 '@/lib/orotitan-equity/product/runfactory-j2-research-admission-v1';
import {J2ResearchStartClient} from './j2-research-start-client';

export const dynamic='force-dynamic';
export const metadata:Metadata={title:'OroTitan J2 · Research SHADOW'};

export default async function J2ResearchControl(){
 if(!await isAdminAuthenticated())redirect('/admin');
 if(!isHostedJ2ResearchPreviewEnabled(process.env))
  return <main className="p-6">J2_SHADOW_ONLY</main>;
 return <main className="mx-auto max-w-3xl space-y-5 p-6">
  <h1 className="text-2xl font-semibold">OroTitan — J2 Research</h1>
  <p className="text-sm text-slate-300">Run initial L’Oréal · cutoff 2026-10-30 ·
   Research V2.0. L’admission vérifie les autorisations J0/J1 avant d’afficher
   le contrôle de démarrage.</p>
  <J2ResearchStartClient runId={J2_PILOT_RUN_ID}/>
 </main>;
}
