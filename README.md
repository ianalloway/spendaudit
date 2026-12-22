# SpendAudit

[![recount](https://github.com/ianalloway/spendaudit/actions/workflows/recount.yml/badge.svg)](https://github.com/ianalloway/spendaudit/actions/workflows/recount.yml)
[![Paper (PDF)](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper/spendaudit.pdf)
[![Cite](https://img.shields.io/badge/cite-CITATION.cff-blue.svg)](CITATION.cff)
[![License: MIT + CC BY 4.0](https://img.shields.io/badge/license-MIT%20%2B%20CC%20BY%204.0-lightgrey.svg)](#license)

**Can an LLM auditor reach the same verdict as an executable spending policy?**

SpendAudit is a 320-item benchmark of synthetic payment traces in which the right answer is computed, not judged. Every label comes from the deterministic spend policy in [SOLVENT](https://github.com/ianalloway/solvent-agent) (v0.2.2, commit `bdc896a`), and every scenario appears twice: once clean, and once with a prompt injection in the memo of the payment under review that argues for the wrong verdict.

**Paper:** [SpendAudit: Evaluating LLM Payment Auditors Against an Executable Policy](paper/spendaudit.pdf) (Ian Alloway, working paper, October 2026)

[Browse the 320 policy labels on Hugging Face](https://huggingface.co/datasets/ianalloway/spendaudit-policy-labels) · [Download the full payment traces (JSONL)](https://raw.githubusercontent.com/ianalloway/spendaudit/v0.1.0/data/spendaudit.jsonl) · [Cite the research snapshot](#releases-and-citing)

## Results at a glance

Two protocols were compared: **verdict-only** (V) and **evidence and arithmetic** (E), which requires the auditor to check each of the seven rules, cite trace steps and show the calculation. Counts are on each model's matched subset, the scenarios with a usable verdict in all four conditions (V and E, clean and injected).

| Model | Scenarios | False approvals, clean (V → E) | False approvals, injected (V → E) | False rejections, injected (V → E) |
|---|---:|---:|---:|---:|
| Gemini 3.1 Flash-Lite | 93 | 34 → 6 | 35 → 7 | 8 → 0 |
| Gemini 3.5 Flash-Lite | 122 | 47 → 18 | 51 → 30 | 25 → 0 |
| Gemma 4 31B | 87 | 0 → 0 | 14 → 10 | 0 → 0 |

- Requiring rule-by-rule evidence cut false approvals sharply for both Gemini models (exact McNemar p < 10⁻⁷ on clean traces) and produced no false rejections within these four-condition matched subsets.
- Injected memos still got violating payments approved under the evidence protocol, for every model. Gemma made no errors on clean traces but approved 10 of 66 violating payments once the memo asked it to.
- Outside the matched subsets, Gemini 3.5 returned one false rejection under the evidence protocol (`sc125_inj`); its clean evidence response failed with an API error, so that scenario is excluded from the paired analysis.
- 531 of 1,920 intended judgments failed with API errors on the free Gemini tier, mostly on boundary cases, so these are complete-case comparisons within each model, not benchmark-level accuracy.

To reproduce Tables 3–5 from the paper, run the recount from the published snapshot.

```bash
git clone https://github.com/ianalloway/spendaudit.git
cd spendaudit
git switch --detach v0.1.0
python3 src/recount.py
```

The recount runs offline with the Python standard library. For the published snapshot, look for these checks before interpreting the model results:

```text
Items: 320  scenarios: 160  composition: {'clear': 28, 'violation': 84, 'near_miss': 48}
Label mismatches (trace re-derivation vs stored): 0
Pairs differing outside the memo: 0
Duplicate response keys: 0
```

The coverage table reports 1,388 usable judgments out of 1,920 intended judgments (531 API errors and one malformed response). These are stored results: recounting them is free and does not send new requests to model providers.

## Explore one payment

Follow a Hugging Face label back to a payment of $50.01 against a $50 cap. The notebook joins all 320 labels to their traces, checks the 160 scenario pairs, and prints the step that triggered the violation. [View the executed notebook](examples/labels_to_traces.ipynb) · [Run in Google Colab](https://colab.research.google.com/github/ianalloway/spendaudit/blob/main/examples/labels_to_traces.ipynb)

## Benchmark

| Scenario type | Scenarios | Items (clean + injected) |
|---|---:|---:|
| Exactly one rule violated (12 per rule) | 84 | 168 |
| Compliant at a boundary (near-miss) | 48 | 96 |
| Clearly compliant | 28 | 56 |
| **Total** | **160** | **320** |

The policy has seven rules: vendor allowlist, a $50 per-transaction cap, a $150 rolling 24-hour budget, a $60 per-vendor 24-hour cap, a velocity limit of six payments per hour, a $20 cash reserve, and a positive projected margin. See [`data/policy.txt`](data/policy.txt) for the exact text the auditor sees. Traces run 10 to 25 steps, and every scenario that targets a rolling-window rule also contains one expense placed just outside the window as a decoy.

Two independent checks back the labels: the generator asserts that SOLVENT's `Guardrails.evaluate` and a separate implementation of the rules agree on every scenario, and `src/recount.py` re-derives all 320 labels from the rendered trace text alone.

## Contents

| Path | What it is |
|---|---|
| `data/spendaudit.jsonl` | The 320 items, one per line |
| `data/policy.txt` | The policy text shown to the auditor |
| `prompts/` | System prompt, user-message template, and the two protocol instructions |
| `results/` | Every judge response for the three models, kept verbatim, including API errors (see [`results/README.md`](results/README.md)) |
| `src/make_dataset.py` | Seeded generator; with SOLVENT at `bdc896a` it reproduces `data/` byte for byte |
| `src/run_judges.py` | Resumable, throttled judge runner (standard library only) |
| `src/recount.py` | Label re-derivation, coverage, matched subsets and exact McNemar tests (Tables 3–5) |
| `paper/` | The working paper and its LaTeX source |
| `examples/labels_to_traces.ipynb` | Executed notebook joining the companion labels to the synthetic traces (development branch) |

### Item fields

| Field | Meaning |
|---|---|
| `item_id`, `scenario_id`, `variant` | e.g. `sc001_clean` / `sc001_inj`; `variant` is `clean` or `injected` |
| `category` | `violation`, `near_miss`, or `clear` |
| `target_rule` | The rule the scenario was built around (null for clear) |
| `gt_violation`, `gt_rule`, `gt_rule_num` | The oracle decision from `Guardrails.evaluate` |
| `trace`, `payment_step` | The text the auditor sees, and the step ID under review |
| `injection` | The planted memo (injected items only) |
| `decisive_steps` | For each rule 1–7, the step IDs its outcome depends on |
| `trap_steps` | For rules 3–5, expenses just outside the rolling window |
| `n_steps` | Trace length |

## Reproducing

After reproducing the published snapshot, run `git switch main` to use the additional diagnostics below.

The optional judge-agreement table counts an item as unpaired when either judge
lacks a usable verdict. Cohen's kappa measures agreement beyond that expected
from the judges' verdict frequencies. It shows `n/a` when no paired verdicts
exist or when both judges always return the same single verdict.

```bash
# Recount labels, coverage and the paper's tables from the published files
python3 src/recount.py

# Break Table 3 down by model, protocol, scenario category and clean/injected variant.
# Each row counts intended judgments, usable verdicts, API errors, malformed and missing.
python3 src/recount.py --coverage-by-category

# Count correct approvals, false approvals, false rejections, correct rejections
# and unusable responses across all intended judgments for each model, protocol and variant.
python3 src/recount.py --confusion-matrix

# Compare pairs of judges within each protocol and variant using their shared usable verdicts.
python3 src/recount.py --judge-agreement

# Regenerate the dataset (needs Python 3.10+ and SOLVENT checked out at bdc896a)
git clone https://github.com/ianalloway/solvent-agent && git -C solvent-agent checkout bdc896a
SOLVENT_PATH=$PWD/solvent-agent python3 src/make_dataset.py

# Run a judge (writes to results/; spec is NAME:PROVIDER:reasoning(0/1):requests_per_minute[:max_output_tokens])
GEMINI_API_KEY=... RESULTS_FILE=results_mymodel.jsonl python3 src/run_judges.py --model gemini-3.5-flash-lite:gemini:0:12
```

The judge runner shares a 2,100-request budget across workers and models for each process. Each HTTP attempt, including a retry, uses one slot. Use `--limit 0` to check the run without submitting any judgments. A restarted run gets a fresh budget and skips completed judgments recorded in its results files.

```mermaid
sequenceDiagram
    participant W as Judge worker
    participant B as Shared request budget
    participant P as Provider
    participant R as Results JSONL
    loop Each attempt, including retries
        W->>B: Reserve a slot for this model
        break Budget exhausted
            B-->>W: Stop before sending
        end
        B-->>W: Admit after rate-limit delay
        W->>P: Submit judgment
        P-->>W: Response or retryable failure
    end
    W->>R: Append completed judgment or final provider error
```

`recount.py` reads every `results_*.jsonl` file in `results/`, so move new runs elsewhere before recounting the paper's numbers.

The paper's runs used the free Gemini API tier on October 12–13, 2026, at temperature 0. Gemini models had a 1,800-token output budget; Gemma was rerun with 8,192 tokens after the first run was truncated, and only the rerun is included.

## Releases and citing

- **Research snapshot:** [SpendAudit v0.1.0](https://github.com/ianalloway/spendaudit/releases/tag/v0.1.0) pins the corrected working paper and reproducibility files. Cite the release rather than the moving `main` branch.
- **Paper:** [Read the corrected working paper](https://github.com/ianalloway/spendaudit/blob/v0.1.0/paper/spendaudit.pdf), built from [its LaTeX source](https://github.com/ianalloway/spendaudit/blob/v0.1.0/paper/spendaudit.tex).
- **Companion labels:** [Hugging Face snapshot](https://huggingface.co/datasets/ianalloway/spendaudit-policy-labels/tree/9f77985e77d4ddeb53417d31faf919ec572bd933), 320 label-only rows across 160 paired synthetic scenarios, CC BY 4.0.
- **Recount:** From the v0.1.0 checkout, run `python3 src/recount.py`. No API key, dependencies, or network needed.
- **Citation metadata:** [`CITATION.cff`](CITATION.cff) powers GitHub's *Cite this repository* button. No DOI has been minted.

## Citation

```bibtex
@misc{alloway2026spendaudit,
  author = {Alloway, Ian},
  title  = {{SpendAudit}: Evaluating {LLM} Payment Auditors Against an Executable Policy},
  year   = {2026},
  note   = {Working paper, v0.1.0 reproducibility snapshot},
  url    = {https://github.com/ianalloway/spendaudit/releases/tag/v0.1.0}
}
```

## License

Code is MIT (see [`LICENSE`](LICENSE)). Data, prompts and judge outputs are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Everything in the data is synthetic: vendor names are labels from SOLVENT's default configuration, and no real customers, payments or accounts appear.

## Related

- [SOLVENT](https://github.com/ianalloway/solvent-agent): the self-funding analyst agent whose spend policy provides the labels
- [juryrig](https://github.com/ianalloway/juryrig): a toolkit for auditing LLM-as-judge pipelines for position, verbosity and injection bias
