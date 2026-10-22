# Privacy, consent and rights

AEVEX edits real people's faces and voices, so it keeps two questions apart:

- **Is the software allowed to do this?** Its licences are covered in
  [MODELS_AND_LICENSES.md](MODELS_AND_LICENSES.md).
- **Is this use of this footage and this person allowed?** That is recorded per asset and per
  character, and checked at the point of use.

## Footage rights (per asset)

Each uploaded clip or reference can carry a rights record with these activities:

| Activity | Meaning |
|---|---|
| `view_analyze` | Look at it and run face analysis |
| `edit_transform` | Edit and render it |
| `reference_storage` | Keep it as a reference of a person |
| `dataset_preparation` | Prepare it as training data |
| `training` | Train models on it |
| `model_distribution` | Distribute models derived from it |
| `commercial_deployment` | Use it commercially |

Each activity is *permitted*, *not permitted* or *unknown*. A record can also carry an expiry,
research-only and commercial flags, and regions.

**How the checks work:**
- **Renders and previews:** refused when `edit_transform` is *not permitted*.
- **Reference storage, datasets, profiles and training:** each checks its own activity.
- **Unknown:** treated as unknown, and the UI says so. It is never upgraded to permitted.

**Public figures.** A person being famous does not make their footage licensed. AEVEX never
downloads or scrapes footage, and it treats publicly visible media like any other: you record what
you are permitted to do with it.

## Characters and consent

A *character* is a person whose likeness is used as a reference: age profiles, generative
references, adapters. Each has consent records with scopes (`face_reference`, `voice_reference`,
`training`, …), an attestation, an optional document, and a revocation date.

- **Checked on every use.** Every profile load, render and training run re-checks consent, so a
  revocation applies from the next preview or render.
- **Revocation evicts adapters.** It also stops the character being used.
- **Ages.** An age is never inferred from appearance. Birth dates are entered only with a stated
  source.
- **No built-in identities.** No character is hard-coded or seeded; the app works with none.

**Deletion** shows what depends on a character (references, profiles, adapters, renders that used
them) and asks for typed confirmation. It then removes the stored media, derived data and models,
and keeps an audit entry.

## What is stored, and how

| Data | Where | Protection |
|---|---|---|
| Project video, proxies, renders | Storage (local disk or S3) | Signed, expiring links; per-project roles |
| Face analysis (landmarks, blendshapes, identity embeddings) | Storage | **Encrypted at rest** (AES-GCM, per-object data keys) |
| Reference media, age profiles, generated references, adapters | Storage | **Encrypted at rest** |
| Consent documents | Storage | Encrypted at rest |
| Edit documents, jobs, audit log | Database | Roles; audit of identity-media access |

Retention:
- **Reference media:** older than a character's retention window (365 days by default) it is purged
  by the scheduled retention job.
- **Live render streams:** removed after 6 hours.

## Sent off the machine

Nothing is sent by default. The only outbound path is the optional Gemini integration. It sends
selected face crops after you acknowledge it in the editor, and it uses your own API key, stored in
`.env` and never committed.

## Labelling

Renders carry AI-modification metadata and a provenance file (see MODELS_AND_LICENSES.md). If you
publish an edited video of a real person, you need:
- the footage rights holder's licence;
- the person's consent for their likeness (and voice, if it was changed);
- compliance with local rules on synthetic media disclosure.

Recording these in AEVEX does not grant them.
