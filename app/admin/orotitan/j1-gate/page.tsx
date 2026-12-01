import type {Metadata} from 'next';
import {redirect} from 'next/navigation';
import {AdminNav} from '@/components/admin/admin-nav';
import {isAdminAuthenticated} from '@/lib/auth/admin-session';
import {J1C8GatePanel} from './panel';

export const metadata:Metadata={title:'OroTitan J1 C8 — SHADOW'};
export const dynamic='force-dynamic';

export default async function OroTitanJ1C8Page(){
 if(!(await isAdminAuthenticated()))redirect('/admin');
 return <main className="space-y-6">
  <header className="space-y-2">
   <p className="text-xs font-semibold uppercase tracking-[.2em] text-cyan-400">OroTitan · C8 · SHADOW</p>
   <h1 className="text-3xl font-semibold text-white">J1 · revue et décision séparées</h1>
   <p className="max-w-3xl text-sm leading-6 text-slate-400">
    Les sept preuves doivent être examinées avec leur contenu, leur observation,
    leurs limites et leurs blocages. La préparation ne vaut jamais acceptation.
    Aucun stage Research, artefact analytique ou snapshot n’est déclenché ici.
   </p>
  </header>
  <AdminNav />
  <J1C8GatePanel />
 </main>;
}
