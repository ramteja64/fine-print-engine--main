# ABC Corporation — Contract Review Policy Benchmark

**Document type:** Illustrative internal contract-review benchmark  
**Version:** 1.0  
**Effective date for project use:** 13 December 2026  
**Applies to:** The Fine Print Engine (AAIML project)  
**Review categories:** Indemnity; Limitation of Liability; Termination; Automatic Renewal

> **Important status and use limitation**  
> This document defines a fictional, project-specific benchmark for comparing contract clauses. It is not an actual ABC Corporation policy, legal advice, a statement of market practice, or a substitute for review by qualified counsel. The benchmark is intentionally limited to four contract topics and should not be treated as a complete contracting standard.

## 1. Purpose

The benchmark gives the keyword-based baseline and the Retrieval-Augmented Generation (RAG) agent a consistent reference against which to assess clauses found in the 27-contract research corpus. The agent must first identify and accurately extract the operative contract language. Only after extraction should the clause be compared with this policy.

The policy is an evaluation rubric, not a source of facts about any sampled contract. A contract must never be labelled compliant merely because the policy describes a preferred position, nor non-compliant merely because a keyword is absent.

## 2. General interpretation rules

1. **Read the complete operative provision.** Include definitions, schedules, exhibits, amendments, incorporated terms, exceptions, provisos, and cross-referenced sections that materially change the clause.
2. **Distinguish presence from compliance.** `Clause present` answers whether an operative provision exists. `Policy result` answers how that provision compares with the benchmark. These are separate fields.
3. **Do not infer missing terms.** If the contract is silent, redacted, illegible, incomplete, or dependent on an unavailable cross-reference, record the uncertainty. Do not fill gaps using market practice or assumptions.
4. **Capture both sides.** Where the clause is bilateral or party-specific, identify the obligations and protections of each party separately. Do not call a clause mutual merely because both parties are mentioned.
5. **Preserve contractual qualifiers.** Record defined terms, thresholds, exclusions, notice mechanics, cure periods, monetary bases, time periods, and exceptions exactly as written.
6. **Use the executed document's PDF page numbering.** Record PDF page numbers and, where different and visible, printed page numbers. Cite clause/section numbers as well.
7. **Treat no search hit as inconclusive.** Keyword or semantic search can miss unusual drafting. `Not located` is not equivalent to `Absent` until the complete document has been reviewed.
8. **Do not use evaluation labels as model context.** Ground-truth labels, reviewer rationales, and policy-comparison decisions must remain outside the RAG corpus and model prompts during prediction generation.

## 3. Category policy requirements

### 3.1 Indemnity

**ABC benchmark position**  
The contract should provide **mutual indemnification for defined third-party claims**, with the indemnity obligations tied to specified events such as negligence, wilful misconduct, or intellectual-property infringement.

**What the reviewer must extract**
- Indemnifying party and each protected/indemnified party, including affiliates, directors, officers, employees, agents, customers, or other covered persons.
- Whether the obligation is mutual, one-way, or asymmetric, and the precise obligation of each party.
- Whether the indemnity is limited to third-party claims or also covers direct claims between the contracting parties.
- Enumerated triggers (for example, negligence, gross negligence, wilful misconduct, fraud, breach, legal violation, bodily injury/property damage, or IP infringement). Do not treat these triggers as interchangeable.
- Covered losses, damages, liabilities, costs, and reasonable legal fees.
- Notice, defence control, counsel, cooperation, settlement consent, mitigation, and prejudice conditions.
- Exclusions, contribution rules, caps, survival, and any interaction with limitation-of-liability provisions.

**Comparison logic**
- **Compliant:** Mutual obligations cover defined third-party claims and contain specified, intelligible triggers consistent with the benchmark. Material defence/settlement mechanics are sufficiently clear.
- **Partially compliant:** An indemnity exists but is one-way, materially asymmetric, limited to a narrow subset of expected triggers, unclear on third-party scope, or materially incomplete in mechanics.
- **Non-compliant:** No operative indemnity exists, or the provision materially departs from the mutual defined-claim benchmark.
- **Unclear:** The operative text, incorporated terms, party roles, or cross-references are unavailable or ambiguous enough to prevent a reliable decision.

Do not assume that a heading titled “Indemnification” establishes compliance. A generic promise to indemnify without identifying covered claims or triggers is not automatically compliant.

### 3.2 Limitation of Liability

**ABC benchmark position**  
Aggregate liability should generally be capped at **fees paid or payable in the preceding 12 months**, subject to **explicitly defined exceptions**.

**What the reviewer must extract**
- The monetary cap and its calculation basis (fees paid, fees payable, amounts paid/payable, contract value, fixed amount, insurance proceeds, or another basis).
- The look-back period and the event/date from which it is measured.
- Whether the cap is aggregate, per claim, per event, per year, or otherwise.
- Whether separate or super-caps apply to specific risks.
- Whether the clause excludes consequential, indirect, incidental, special, exemplary, punitive, or lost-profit damages. Keep exclusions distinct from the monetary cap.
- Every carve-out from the cap and/or damages exclusion, including indemnity, confidentiality, IP infringement, fraud, wilful misconduct, gross negligence, death/personal injury, data/security, payment obligations, and legally non-excludable liability.
- Whether indemnity obligations are capped, uncapped, or subject to a separate cap.
- Any interaction among multiple liability clauses and relevant definitions.

**Comparison logic**
- **Compliant:** A clear aggregate cap is generally tied to fees paid/payable in the preceding 12 months, and exceptions are expressly identified.
- **Partially compliant:** A cap exists but uses a materially different basis or period, is per-claim rather than aggregate, has unclear operation, or has broad/unclear carve-outs.
- **Non-compliant:** No meaningful monetary cap exists where the benchmark expects one, or the clause materially contradicts the benchmark without a clear defined exception structure.
- **Unclear:** The cap depends on missing fee data, unavailable definitions, redactions, incorporated terms, or unresolved interaction with another clause.

A consequential-damages waiver alone is **not** a monetary liability cap. A cap with uncapped exceptions may still be consistent with the benchmark if those exceptions are explicit; assess their scope and identify them rather than assuming that every carve-out is acceptable.

### 3.3 Termination

**ABC benchmark position**  
The contract should permit termination for **material breach after a 30-day cure period**, with **defined insolvency and convenience rights**.

**What the reviewer must extract**
- Initial term, renewal term, and any distinction between expiry and early termination.
- Termination for material breach: who may terminate, what constitutes breach, whether notice is required, and the exact cure period and when it begins.
- Whether the cure period applies to all breaches or only curable breaches; treatment of non-curable breaches.
- Insolvency-related events and the party/parties entitled to terminate.
- Termination for convenience: which party may exercise it, notice period, fees/compensation, conditions, and any restrictions.
- Other termination rights (for example, regulatory change, force majeure, non-payment, change of control, or prolonged service failure).
- Notice delivery mechanics, effective date, transition assistance, accrued payment obligations, return/deletion of information, and survival provisions.

**Comparison logic**
- **Compliant:** Material-breach termination includes a 30-day cure opportunity and the agreement defines insolvency and convenience termination rights.
- **Partially compliant:** One or more benchmark elements exist but are materially asymmetric, have a different cure period, or are incomplete or qualified in a way that reduces the intended protection.
- **Non-compliant:** The agreement lacks a material-breach termination right with the benchmark cure structure and lacks meaningful defined insolvency/convenience rights.
- **Unclear:** The operative provision or relevant definitions/cross-references are unavailable or ambiguous.

Do not silently convert “30 business days” into “30 days”; record the exact wording. Do not infer a convenience right from a general expiry clause.

### 3.4 Automatic Renewal

**ABC benchmark position**  
The contract should renew for successive **one-year periods**, unless a party gives at least **30 days’ advance written notice** that it does not wish to renew.

**What the reviewer must extract**
- Whether renewal is automatic, optional, or requires affirmative agreement.
- Initial term and renewal period/duration.
- Whether renewal repeats for one year, another fixed period, or an indefinite/rolling period.
- Which party or parties may prevent renewal.
- Required notice period, whether it is calendar or business days, and the deadline/event from which it is calculated.
- Required form of notice (written, email, specified delivery method) and recipient/address mechanics.
- Any early termination right that is separate from non-renewal.
- Any minimum commitment, renewal fee change, or condition that affects the renewal mechanism.

**Comparison logic**
- **Compliant:** Automatic one-year renewal periods apply and a party can opt out by giving at least 30 days’ advance written notice.
- **Partially compliant:** Automatic renewal exists but the period differs from one year, the notice window is shorter, the opt-out right is one-sided, or notice mechanics are materially unclear.
- **Non-compliant:** No automatic-renewal provision exists, or the mechanism materially contradicts the benchmark.
- **Unclear:** The renewal clause is incomplete, ambiguous, redacted, or dependent on unavailable terms.

A contract with no automatic renewal may be recorded as `Clause absent` and `Not compliant` for this benchmark, provided the complete agreement has been reviewed and no relevant incorporated document or amendment changes the position.

## 4. Standard adjudication labels

### 4.1 Clause presence

Use one of the following:
- **Present:** An operative provision addressing the category is located and its text is sufficiently available to identify its substance.
- **Absent:** The complete relevant contract set has been reviewed, and no operative provision addressing the category exists.
- **Unclear:** The evidence is incomplete, redacted, illegible, internally inconsistent, or dependent on unavailable incorporated terms.
- **Not located — absence unconfirmed:** Search did not locate a provision, but a full-document review has not established absence. This is an interim discovery status, not a final gold label.

### 4.2 Policy result

Use one of the following:
- **Compliant**
- **Partially compliant**
- **Non-compliant**
- **Not applicable** — use only where the category genuinely does not apply to the contract structure and document the reason; do not use as a substitute for missing evidence.
- **Unclear**
- **Pending adjudication** — interim state only; exclude from final scoring.

### 4.3 Risk level

Risk is a qualitative project assessment, not a legal conclusion:
- **High:** Material exposure or loss of a core protection; uncapped or very broad obligations; no meaningful remedy/right where the benchmark expects one; or significant ambiguity affecting material risk.
- **Medium:** Partial protection, meaningful asymmetry, narrower scope, unusual cap/period, incomplete mechanics, or a material but bounded deviation.
- **Low:** Minor drafting or operational deviation with the core protection substantially preserved.
- **Unclear:** Evidence is insufficient to assign a defensible risk level.

Record the reason for the rating. Do not assign risk solely from clause presence or a keyword match.

## 5. Required evidence record for each contract-category pair

For each of the 27 contracts and each of the four categories (108 rows total), capture:

1. Contract ID and exact document name.
2. Category.
3. Final clause-presence label.
4. Exact verbatim operative clause text (including relevant subclauses and necessary cross-references).
5. Clause/section number(s).
6. PDF page number(s), and printed page number(s) where available.
7. Parties, obligations, triggers, thresholds, periods, caps, carve-outs, and procedural mechanics relevant to the category.
8. Final policy result and a concise comparison to the ABC benchmark.
9. Specific deviation(s), risk level, and evidence-based rationale.
10. Reviewer, review date, and second reviewer/adjudicator where available.

If multiple clauses jointly govern a category, capture all material provisions and explain their interaction. Do not truncate the operative text to the search snippet.

## 6. Dataset and evaluation controls

- The research corpus contains 27 logical agreements, identified C001–C027, and four target categories per agreement.
- The expected annotation unit is one contract × one category, giving 108 records.
- The model-input corpus (`contract_chunks_all_27.jsonl`) is for retrieval/indexing. The extraction query file (`extraction_queries_all_27.jsonl`) supplies inference prompts.
- This policy document may be supplied to the agent only for the **policy-comparison stage**. If the experiment measures extraction without policy guidance, keep it out of that extraction prompt.
- The final adjudicated labels, reviewer notes, and verbatim gold clauses must not be indexed or supplied to the RAG agent before predictions are frozen.
- Apply the same contract set and category definitions to the keyword baseline and RAG system.
- Preserve model output, retrieval evidence, prompt/version, and timestamp before joining predictions to gold labels.
- Report extraction performance separately from policy-classification performance. Recommended metrics include clause-presence precision/recall/F1, evidence/page-reference accuracy, and policy-result accuracy or macro-F1.
- Exclude `Pending adjudication`, `Not located — absence unconfirmed`, and `Unclear` rows from binary scoring unless a pre-registered evaluation protocol defines a separate treatment.

## 7. Approval and change control

This benchmark is frozen for the current project version. Any change to thresholds, policy positions, labels, or interpretation rules must be versioned and applied consistently to all contracts and both model approaches. Record the change, date, reason, and whether prior annotations were re-adjudicated.

**Approval status:** Project benchmark specification. It does not represent approval by a real ABC Corporation legal or compliance function.
