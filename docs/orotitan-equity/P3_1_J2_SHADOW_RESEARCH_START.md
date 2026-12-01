# P3.1 — J2 Research start in SHADOW

## Scope

This control starts only the existing L’Oréal `INITIAL` V3.1 run
`204390a1-5cba-4b9c-9821-ca0c7df43eca`, cutoff `2026-10-30`, with Contract Set
SHA-256 `3644e501909326af04d66730fa30b1ac3da0d82fb6b717202af6d948f3211fe2`.
It creates one `RESEARCH` stage pinned to the run’s Research V2.0 contract.
It does not execute Research, create artifacts or snapshots, or publish.

No database migration is needed. The official Registry RPC performs the
transactional run-version compare-and-swap, stage creation, run transition,
and `STAGE_STARTED` event in one transaction. The application verifies its
reply and then independently reads the run, stage, event and snapshot state.

## Admission gates

The admin session and same-origin POST are required. The server transport is
bound to the existing isolated Vercel project `orotitan-research-shadow-preview`
(`prj_RBi6Sw0XcL0AbxSHVfoTwDkyQAHE`) and the fixed SHADOW Supabase project
`awgsurdyvsyolcgpnygh`. It rejects J1/C8 deployments, the Screener project,
the VNext Pilotage project, other run IDs, other RPCs and all PostgREST writes
except the single canonical stage-start RPC.

Every attempt re-reads the J1 handoff, P0E receipt and Registry run, then reads
the C8 J0 and J1 decisions. Both decisions must be accepted in SHADOW. A
separate admin confirmation is also required:

```text
GO J2 RESEARCH SHADOW 204390a1-5cba-4b9c-9821-ca0c7df43eca
```

The observed SHADOW state on 2026-11-30 is intentionally not startable yet:
the run is `CREATED` at state version 2; its P0E receipt verifies all 15
original contract bytes; J0 is accepted; J1 has no accepted decision, its
milestone activation is disabled, the global C8 acceptance lock is disabled,
and all seven J1 evidence criteria are missing. The control therefore returns
`J2_J1_NOT_ACCEPTED` and does not call the stage RPC. This PR does not change
either human decision or gate.

## VNext / SHADOW qualification procedure

1. Keep this branch’s Vercel deployment disabled. Review and pass the complete
   GitHub CI before an independently authorized manual qualification deploy.
2. Use the existing isolated `orotitan-research-shadow-preview` Vercel project
   only. Keep its system `VERCEL_PROJECT_ID` equal to the pinned project ID.
   Do not enable the route in `orotitan-vnext-pilotage`, Screener, or the J1/C8
   project.
3. Configure the server environment so both app and Research client point to
   SHADOW: `OROTITAN_SHARED_INBOX_TEST_PROJECT_REF`,
   `OROTITAN_EXPECTED_SUPABASE_PROJECT_REF`, `NEXT_PUBLIC_SUPABASE_URL`, and
   `OROTITAN_SHARED_INBOX_TEST_URL`. Keep both service-role key variables
   identical and SHADOW-only; keep `ADMIN_PASSWORD` and
   `ADMIN_SESSION_SECRET` server-side. Never copy their values into the repo,
   browser, or test fixtures.
4. Set `OROTITAN_J2_STAGE_START_PROJECT_ID` to the pinned existing J2 project
   ID and `OROTITAN_J2_RESEARCH_STAGE_START_ENABLED=1`. Keep
   `OROTITAN_J2_STAGE_START_RUNTIME_GO=0` until J0/J1 acceptance and the
   independent review are complete. J1/C8 feature variables must be absent
   from this project’s environment; the server fails closed if present.
5. Log in through the admin session and open
   `/admin/research-factory/j2-research/control`. First qualify the read-only
   preflight and confirm the run ID, cutoff, all 15 pins, P0E receipt and J0/J1
   decision statuses. With the current observed state it must stop at
   `J2_J1_NOT_ACCEPTED`.
6. Complete the existing J1 evidence/review/acceptance process and any separate
   C8 activation approval. Only after the accepted J1 decision is persisted and
   independently read back, and after the explicit approval to enable the
   stage-start gate, set `OROTITAN_J2_STAGE_START_RUNTIME_GO=1`. Re-run the
   preflight, then use the exact confirmation phrase above once.
7. Verify by an independent read-only Registry query that the run is
   `ACTIVE / RESEARCH`, state version 3; exactly one Research stage is
   `IN_PROGRESS` at revision/state version 1; exactly one `STAGE_STARTED`
   event exists; and there is no snapshot, baseline snapshot or publication.
   If the response is uncertain, re-read Registry before any retry.

## Local qualification

`npm test` covers the HTTP guard and synthetic admission cases. The PostgreSQL
17 registry suite creates a disposable local database from synthetic fixtures
and exercises a real `start_orotitan_stage` call, sequential replay, stale CAS,
concurrent CAS, pin rejection, transaction rollback, and absence of snapshots
or publication. It never connects to either Supabase project.
