# OROTITAN — J1 SOLO_OWNER GOVERNANCE AMENDMENT V1.1

**Date :** 1er décembre 2026  
**Statut :** `READY_FOR_RATIFICATION`  
**Doctrine :** `FUNCTIONALITY FIRST`  
**Périmètre :** `J1 / C8 / SHADOW_ONLY`

## Références et provenance

Cette version V1.1 est un nouveau candidat documentaire établi à partir du texte V1.0 communiqué dans la conversation et des deux corrections normatives demandées. Elle ne prétend pas reproduire les octets du fichier V1.0 indisponible, dont le SHA-256 déclaré était `01256eeb8304f91bfd71e2a31c02a2a841bcd327e9bff28cf614dd89725b8b61`. La ratification conditionnelle antérieure ne s'applique pas à V1.1. Une nouvelle ratification humaine de ses octets exacts est nécessaire.

Autorité historique J0 : `docs/audits/OROTITAN_C8_SOLO_OWNER_GOVERNANCE_V1_FREEZE_20261105.md`, dépôt `robzer13/indice_nexus`, commit `60e09d5fa9163823cf812fce0eb3edcaa2635c10`, SHA-256 `d6e5dbf17409bb6706ac504c7b4510b480bd14d133d0f5fde9998debfa51000a`.

## Article 1 — Objet

Le présent amendement étend au jalon J1 l'exception de gouvernance `SOLO_OWNER` ratifiée pour J0, sous réserve d'une ratification distincte du présent document et d'une qualification préalable du dispositif.

OroTitan reste exploité sous la responsabilité d'un propriétaire humain unique. Pour J1 uniquement, ce propriétaire pourra préparer une revue puis accepter J1 sous son identité authentifiée, lors de deux opérations humaines distinctes et successives.

Cette exception n'assouplit aucun contrôle C8 relatif aux preuves, à l'intégrité, à la fraîcheur, à la persistance, aux verrous ou à la portée SHADOW. Elle ne crée aucune autorisation d'exécution technique ou analytique immédiate.

## Article 2 — Portée de l'exception

Les modes de gouvernance restent distincts :

- `STANDARD_TWO_PERSON` conserve le circuit existant et son exigence de rôles reviewer et approbateur distincts.
- `SOLO_OWNER` autorise le même propriétaire humain authentifié à préparer puis accepter J1, dans deux actes séparés et traçables.

L'extension créée par le présent amendement est limitée à `J1 / C8 / SHADOW_ONLY`. Elle ne modifie ni n'abroge l'exception J0 déjà ratifiée. Elle ne s'étend pas à J2–J8, à la certification financière ou à la publication canonique. L'acceptation historique de J0, son amendement ratifié, sa référence et son empreinte restent inchangés.

Le circuit `STANDARD_TWO_PERSON` et les critères C8 ne sont pas modifiés par le présent amendement. Les limites de vérification d'identité du circuit standard restent celles de son implémentation existante.

## Article 3 — Identité et responsabilité

Pour chaque opération `SOLO_OWNER` J1, les conditions suivantes sont cumulatives :

1. Une session administrateur valide.
2. Une session Supabase Auth SHADOW vérifiée côté serveur au moyen d'une vérification effective de l'utilisateur.
3. Un compte non anonyme dont l'adresse électronique est confirmée.
4. Un UUID identique à l'UUID du propriétaire autorisé par une configuration serveur contrôlée.
5. Une liaison exacte au présent amendement ratifié, à sa référence immuable et à son SHA-256.

Le propriétaire associé à la préparation doit être le même que celui associé à l'acceptation. Le navigateur ne peut ni déclarer l'identité autorisée, ni fournir la référence de ratification faisant autorité. Aucune clé privilégiée ne doit être transmise au client.

L'authentification établit le contrôle du compte configuré. Elle ne constitue ni une vérification d'identité civile, ni une signature électronique qualifiée, ni une revue humaine indépendante.

## Article 4 — Conservation des critères J1

Les sept critères probants J1 existants demeurent obligatoires :

1. L'Oréal — `HTTP REPLAYED`.
2. Second émetteur — `CREATED`.
3. Contrôles HTTP `401/403` et RLS.
4. Concurrence et absence de doublons.
5. Reprise d'erreur.
6. Absence de création de stage ou de snapshot.
7. Lecture Registry indépendante.

Le huitième critère demeure l'acceptation humaine C8. Le dossier doit présenter une preuve exacte pour chacun des sept critères, rattachée à J1. Quand un critère exige plusieurs observations (notamment les réponses `401/403` et les contrôles RLS), l'événement probant doit référencer les observations permettant de vérifier chaque partie du critère.

Aucun critère ne peut être supprimé, déclaré satisfait sans observation suffisante, simulé comme preuve réelle, ou remplacé par un résumé généré par une intelligence artificielle. Les scénarios synthétiques sont admis uniquement pour la qualification locale sur environnement jetable, jamais comme preuves d'acceptation réelle de J1.

La création d'un second émetteur à des fins de qualification ou de preuve réelle exige une autorisation distincte.

## Article 5 — Revue des preuves

Chaque critère doit être associé à un événement de preuve exact, immuable et appartenant au jalon J1. Le dossier de revue doit comporter :

- les sept identifiants des événements probants, un par critère ;
- la référence immuable du rapport d'audit et le SHA-256 de ses octets exacts ;
- l'empreinte SHA-256 des critères applicables ;
- le journal watermark observé ;
- l'identité authentifiée du propriétaire ;
- la référence immuable et l'empreinte SHA-256 du présent amendement ratifié ;
- les observations, limites et éventuels blocages examinés.

Une revue technique contradictoire du dossier, séparée du travail d'implémentation, doit examiner les résultats, les limites et les preuves. Son auteur, sa méthode et ses constats doivent être identifiés. Toute assistance par IA doit être signalée ; elle ne constitue jamais une deuxième approbation humaine.

Les contrôles SQL de présence et d'association des événements ne suffisent pas à établir à eux seuls leur qualité probante. La revue doit examiner le contenu des observations et confirmer que chacune répond au critère visé. Les preuves manquantes, l'impossibilité d'accéder aux sources ou les blocages non résolus entraînent un refus.

## Article 6 — Préparation et acceptation séparées

`PREPARE_REVIEW` produit exclusivement une revue immuable. Cette opération ne vaut ni acceptation de J1 ni démarrage d'une étape.

`ACCEPT_REVIEW` constitue une nouvelle opération humaine explicite portant sur l'identifiant et le SHA-256 exacts de la revue préparée. L'acceptation exige cumulativement :

- sept preuves admissibles et une revue technique concluante ;
- aucun blocage ouvert ;
- un journal watermark inchangé depuis la préparation ;
- une définition et une empreinte des critères inchangées ;
- une identité propriétaire inchangée entre préparation et acceptation ;
- un amendement J1 ratifié, référencé et empreint exactement ;
- l'absence de décision J1 préexistante incompatible ;
- le respect des verrous et de l'autorité C8 spécifiques à J1.

Toute modification du journal watermark depuis la préparation invalide la revue et impose une nouvelle revue. La décision persistée doit être relue indépendamment et correspondre à l'identifiant et à l'empreinte de revue soumis.

## Article 7 — Activation contrôlée

Le régime `SOLO_OWNER` J1 reste désactivé par défaut. Une acceptation future exige cumulativement :

1. La ratification de la présente version exacte.
2. L'activation runtime C8 autorisée séparément.
3. L'activation autorisée du verrou global SHADOW.
4. L'activation autorisée du verrou spécifique au jalon J1.
5. Une référence d'autorité correspondant exactement à J1 et au mode concerné.
6. Une confirmation humaine explicite portant sur J1.

Pour `SOLO_OWNER`, la convention proposée pour l'autorité est :

`GO_ACCEPT_J1_SOLO_<REFERENCE_UNIQUE>`

La phrase de consentement proposée est :

`ACCEPTER J1 SHADOW EN MODE SOLO`

Ces conventions doivent être validées, contrôlées côté serveur et implémentées avant toute utilisation. L'autorité J0 existante n'autorise pas J1 ; l'autorité J1 n'autorise aucun autre jalon. Les références et empreintes de ratification sont conservées indépendamment de la référence d'activation runtime.

La ratification du présent amendement ne déclenche aucune activation. Tous les verrous restent fermés jusqu'à une autorisation distincte et limitée.

## Article 8 — Persistance et intégrité

Les mécanismes Registry C8 existants sont conservés. La revue et la décision sont immuables, journalisées et rattachées à leur identité, à leurs preuves et à leurs références exactes.

Les contrôles transactionnels existants, notamment les verrous, l'idempotence, le journal watermark et la prévention des décisions concurrentes, demeurent obligatoires. Aucune écriture directe permettant de contourner les RPC gouvernés n'est autorisée.

La décision acceptée doit être relue indépendamment après persistance. Aucune décision historique, en particulier la décision J0, ne doit être modifiée ou réinterprétée.

## Article 9 — Absence d'autorité analytique

L'acceptation J1 autorise uniquement la reconnaissance de la qualification de ce jalon. Elle n'autorise pas :

- le démarrage de Research ;
- une transition Deep Dive ou Integration ;
- l'admission d'un artefact analytique ;
- une certification ou un score ;
- la création d'un snapshot canonique ;
- une publication ;
- une opération en Production.

J2 demeure soumis à son propre préflight, à son verrou runtime, au CAS Registry et à une autorisation humaine distincte. Les contrats FREEZE applicables aux étapes analytiques restent inchangés.

## Article 10 — Qualification préalable

Toute implémentation doit démontrer, sur un environnement local jetable, les cas suivants sans créer de run, stage, artefact analytique ou snapshot :

- fonctionnement positif d'une revue et d'une acceptation J1 `SOLO_OWNER` synthétiques ;
- refus d'un propriétaire non autorisé ;
- refus d'un amendement absent, non ratifié ou divergent ;
- refus d'une preuve manquante, altérée, dupliquée ou rattachée à un autre jalon ;
- refus d'un journal modifié après préparation ;
- refus d'une autorité portant sur un autre jalon ou un autre mode ;
- refus lorsque le verrou runtime, le verrou global SHADOW ou le verrou J1 est fermé ;
- idempotence des répétitions et prévention des décisions concurrentes ;
- absence de régression de J0 et de `STANDARD_TWO_PERSON` ;
- préservation intégrale du régime SOLO_OWNER J0 historiquement ratifié, refus de toute utilisation de l'amendement J1 pour J0 et interdiction de toute extension à J2–J8 ;
- absence d'appel ou de mutation du démarrage Research, des stages, des artefacts et des snapshots.

La qualification synthétique locale ne constitue ni une preuve J1 réelle, ni une activation SHADOW, ni une acceptation.

## Article 11 — Ratification

La ratification doit identifier cette version par une référence immuable et le SHA-256 exact de ses octets. Toute modification ultérieure exige une nouvelle version et une nouvelle décision de ratification.

Le présent candidat ne vaut ni ratification définitive, ni mandat d'implémentation distante, ni activation, ni acceptation J1. La référence d'exécution GitHub immuable exigée par les contrôles C8 devra être créée et enregistrée uniquement après les autorisations de changement documentaire applicables.

`SOLO_OWNER_J1 = PROPOSED`

`RATIFICATION = PENDING`

`ACTIVATION = NO`

`J1_ACCEPTED = NOT_ESTABLISHED_BY_THIS_DOCUMENT`

`RESEARCH_START_AUTHORIZED = NO`

`PRODUCTION_MUTATION_AUTHORIZED = NO`

`PUBLICATION_AUTHORIZED = NO`
