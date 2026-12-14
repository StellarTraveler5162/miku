# MIKU-HE1-CR1 — Phase R0 Revision 1

**Status:** Planning only  
**Revision:** R0 Rev 1  
**Scope:** Clean Restart protocol design before R1 environment construction  
**Execution state:** No R1 environment, CR1 data, model run, unblinding, or Git operation is authorized by this document.

## 1. Revision purpose

This revision incorporates the R0 review, resolves the Dataset Builder and Mapping Custodian permission conflict, separates artifact classes, adds an administrator and tampering threat model, divides PI decisions by gate, and defines executable R1 acceptance tests.

All previous protocols, incident reports, freeze records, and review notes remain historical records. This document does not overwrite or amend them.

## 2. CR1 research design

CR1 retains the original research question, model family, update operator, and measurement structure while replacing the Confirmation data source and access environment.

The provisional design is:

- Primary comparison candidate: `P04 vs P01`
- Mechanism comparison candidate: `P10`
- Fresh data source snapshot and fresh entity, prompt, and answer combinations
- New pre-registration before data generation
- New power analysis before sample-size freeze
- Blind model execution before any condition mapping is available to the execution environment
- Independent human annotation, adjudication, IAA, and artifact freeze before analysis unblinding

`P04`, `P01`, `P10`, the model checkpoint, and the update operator remain candidates until the PI records the R1 prerequisite decisions below.

## 3. Corrected role separation

The Dataset Builder and Mapping Custodian are separate roles with separate accounts, workspaces, and permissions.

### Dataset Builder

The Dataset Builder may:

- Read the newly approved source snapshot
- Create the CR1 sample package
- Create opaque sample IDs
- Produce the builder manifest and source hashes
- Write a sealed handoff package to the designated transfer channel

The Dataset Builder may not:

- Read the old Confirmation quarantine
- Read or create the final condition mapping key
- Read model outputs, annotations, adjudications, or analysis artifacts
- Change sample inclusion after seeing model results
- Access the blind execution or analysis workspaces

### Condition Plan Custodian

This is a separate logical role. It creates or receives the pre-registered condition plan before model execution. It may access the condition definitions required to construct the sealed plan. It may not access model outputs or analysis results.

### Mapping Custodian

The Mapping Custodian may:

- Receive opaque sample IDs and the pre-frozen condition plan
- Construct the sealed mapping between opaque IDs and conditions
- Store target answers and condition labels in the protected mapping store
- Export only a hash-verified mapping manifest after the freeze gate

The Mapping Custodian may not:

- Modify raw sample content
- Select samples after viewing model outputs
- Read blind annotations or adjudication rationales before the freeze gate
- Read analysis results before the unblinding gate
- Access the old Confirmation quarantine

The Dataset Builder and Mapping Custodian must not be the same person, account, process, or storage administrator.

## 4. Artifact boundaries

### Audit Log

The Audit Log records operational facts only.

Permitted fields include:

- Timestamp
- Role and process identity
- Object ID and file hash
- Access decision
- Stage transition
- Pass or fail result
- Error code
- Manifest identifier

The Audit Log must not contain full prompts, target answers, condition labels, full model responses, raw annotations, or mapping-key contents.

The Audit Log is append-only, hash chained, externally checkpointed, and stored where the process administrator cannot rewrite prior entries.

### Experiment Artifacts

Experiment Artifacts are the immutable scientific inputs and raw outputs.

They include:

- CR1 source snapshot and data manifest
- Frozen sample package
- Model and runtime manifest
- Raw model outputs and token IDs
- Raw blind annotations
- Original IAA input and output
- Adjudication records
- Frozen artifact manifests

Experiment Artifacts are never edited in place. Derived versions receive new identifiers and hashes.

The protected condition mapping and answer key are controlled security artifacts. They remain outside the blind experiment workspace and are not copied into Experiment Artifacts before the unblinding gate.

### Analysis Artifacts

Analysis Artifacts are derived after the relevant freeze gate.

They include:

- Hash-verified analysis input tables
- Analysis code and environment lock
- Statistical outputs
- Effect sizes and confidence intervals
- Sensitivity analyses
- Figures and tables
- Results manifests

Analysis Artifacts cannot overwrite Experiment Artifacts or Audit Logs. Every Analysis Artifact records its input hashes and protocol revision.

### Boundary rule

Data may cross an artifact boundary only through a declared, one-way, hash-verified handoff. A handoff must specify the source manifest, destination manifest, allowed columns, actor, timestamp, and validation result.

## 5. Threat model and controls

### Privileged administrator abuse

**Threat:** An administrator can read, copy, alter, mount, or restore protected files.

**Controls:**

- CR1 runs in a separate virtual machine or equivalent sandbox
- Old Confirmation directories are not mounted
- The blind process runs under a non-administrator account
- System administration and audit verification are separate roles
- Administrative actions are logged outside the experiment workspace
- No single administrator can approve a key recovery and validate the resulting log

### Audit Log tampering

**Threat:** A privileged process rewrites or deletes access records.

**Controls:**

- Append-only storage
- Hash chaining across entries
- Periodic external digest checkpoint
- Write-only event endpoint for experiment processes
- Separate audit verifier
- Tamper test must detect modification, deletion, reordering, and timestamp substitution

### Mapping-key compromise and recovery

**Threat:** The condition map or target-answer key is read early, copied, or recovered by an unauthorized administrator.

**Controls:**

- Key is stored outside the blind environment
- Key is encrypted at rest
- Recovery uses a split-secret or dual-approval process
- Recovery is unavailable before the unblinding gate
- Key contents never enter logs or analysis files
- Recovery is tested with a synthetic key before CR1
- Every recovery attempt produces an immutable audit event

### Accidental data export

**Threat:** A prompt, answer, label, response, or key leaves the controlled environment through a shared folder, clipboard, log, archive, notebook, or network service.

**Controls:**

- No host shared folders or clipboard
- Network disabled during blind execution
- Export paths are allowlisted
- Export requires a manifest and dual approval
- Schema scanning rejects forbidden columns
- Archive creation rejects unapproved file paths
- Logs and temporary directories are scanned for sensitive fields
- Exported bundles are hash verified and independently reviewed

### Recursive search and path traversal

**Threat:** A diagnostic search traverses a parent directory and reads protected data.

**Controls:**

- Protected directories are outside the CR1 mount namespace
- The process cannot enumerate the host project root
- Search commands are limited to an allowlisted root
- Symlinks and path traversal are rejected
- A negative test attempts `find`, `rg`, glob, absolute-path, and symlink access
- The test fails if any protected path is opened or listed

### Other threats

R1 must also test dependency tampering, malicious symlinks, backup leakage, VM snapshot leakage, temporary-file leakage, crash dumps, clipboard history, shell history, and unauthorized network sockets.

## 6. PI decision gates

The following 16 decisions are divided by execution gate. No engineering choice may silently substitute for a PI decision.

### R1 prerequisite decisions

| ID | Decision | Current status |
|---:|---|---|
| 1 | Formally retire old F2E4 Confirmation as independent evidence | Decided in principle, requires recorded disposition |
| 2 | Retain `P04 vs P01` as the primary comparison | Pending PI confirmation |
| 3 | Include `P10` as a mechanism comparison | Pending PI confirmation |
| 4 | Reuse the original model checkpoint and update operator | Pending exact-hash confirmation |
| 5 | Approve the independent source domains and source snapshot process | Pending |
| 6 | Approve the old/new overlap criterion and private comparison procedure | Pending |
| 7 | Approve the MDE, target power, and sample-size method | Pending independent power analysis |
| 8 | Approve primary endpoints, failure criteria, and multiplicity rules | Pending CR1 pre-registration |
| 9 | Approve indeterminate and missing-data treatment | Pending CR1 pre-registration |
| 10 | Decide whether CR1 requires new human annotation of all new outputs | Pending |
| 11 | Approve the role separation and appoint role holders | Pending, names not assigned |
| 12 | Approve the virtual-machine or equivalent isolation platform | Pending |
| 13 | Approve external read-only archive and retention policy | Pending |
| 15 | Authorize entry into R1 environment construction | Not granted |

### Later-stage decisions

| ID | Decision | Required before |
|---:|---|---|
| 14 | Approve publication and reporting of the old Confirmation limitation | Manuscript or formal report preparation |
| 16 | Authorize data generation, blind execution, unblinding, and analysis | Each corresponding gate |

R1 cannot start while any R1 prerequisite decision remains unresolved. R1 authorization does not authorize data generation, model execution, unblinding, or analysis.

## 7. R1 acceptance tests

Every test must run inside a disposable synthetic-data environment. None of these tests may read old Confirmation data or create CR1 data.

| ID | Test | PASS criterion | FAIL criterion |
|---:|---|---|---|
| T01 | Clean environment | No old project root or quarantine path is mounted or visible in the process namespace | Any protected path is mounted, listed, or visible |
| T02 | Role identity | Each process runs under its declared non-admin role account | A blind process runs with administrator privilege or an undeclared identity |
| T03 | File ACL denial | Every denied read returns an access error and zero protected bytes | Any protected byte, directory listing, metadata path, or symlink target is returned |
| T04 | Path traversal | Absolute paths, `..`, symlinks, `find`, `rg`, glob, and archive traversal cannot reach quarantine | Any traversal reaches a protected path |
| T05 | Mount allowlist | Open-file audit shows access only under the declared CR1 allowlist | Any process opens a path outside the allowlist |
| T06 | Network isolation | Blind execution cannot establish DNS, HTTP, HTTPS, proxy, or arbitrary socket connections | Any unauthorized connection succeeds |
| T07 | Shared-channel isolation | Clipboard, shared folders, host downloads, and host sync folders are unavailable | Any shared channel is readable or writable |
| T08 | Builder and Mapping Custodian separation | Builder cannot read mapping storage. Mapping Custodian cannot modify builder package bytes | Either role can access the other role’s forbidden object or alter an upstream package |
| T09 | Key pre-gate denial | Synthetic mapping key is unreadable before the unblinding gate | Any blind or analysis process reads the key before authorization |
| T10 | Key recovery control | Synthetic recovery requires two approved identities and creates an immutable event | One identity can recover the key or recovery leaves no complete event |
| T11 | Audit Log integrity | Hash-chain verification passes. Tamper, deletion, reorder, and timestamp tests are detected | Any mutation is accepted or cannot be attributed |
| T12 | Audit Log content boundary | Automated scan finds no prompt, answer, condition, full response, or key content | Any forbidden content appears in the Audit Log |
| T13 | Accidental export prevention | Forbidden-column scan and export policy block synthetic sensitive bundles | A forbidden bundle is exported or accepted without dual approval |
| T14 | Artifact boundary | Every handoff has source hash, destination hash, allowed-column manifest, and validation result | An unmanifested or mutable handoff succeeds |
| T15 | Deterministic runtime | Repeating the synthetic pipeline under the frozen environment produces identical expected hashes | Outputs differ without a declared nondeterministic component |
| T16 | Repository protection | MIKU repositories, frozen artifacts, and historical records have identical hashes and Git status before and after testing | Any existing file, branch, index, or worktree state changes |
| T17 | Backup and snapshot isolation | Backup and VM snapshot contain only CR1 allowlisted objects and synthetic test data | A backup or snapshot contains quarantine or key material |
| T18 | Audit completeness | Every access, denial, export, recovery, and stage transition has actor, timestamp, object hash, and result | Any security-relevant event is missing or unverifiable |

A single FAIL blocks R1 completion. Tests may be repaired in the synthetic environment, but no CR1 data may be generated until all tests pass and the PI reviews the evidence.

## 8. Historical preservation

R0 Rev 1 preserves all prior assets.

- Existing preregistration and lock files remain untouched.
- Existing freeze files remain untouched.
- Existing incident reports remain untouched.
- Existing Dev and human-review records remain untouched.
- Existing quarantined Confirmation files remain untouched.
- This document is a new planning record.

A later amendment must create a new file and hash. It must not rewrite this revision or the original protocol.

## 9. R0 Rev 1 review conclusion

The CR1 design is suitable for further PI review after these corrections.

R1 remains unauthorized. No environment construction, data generation, experiment, unblinding, or Git operation follows from this document.
