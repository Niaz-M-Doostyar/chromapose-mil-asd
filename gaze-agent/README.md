# Statistical tool selection for autism gaze research

This directory contains the research code for a study of how a language interface chooses statistical operations on longitudinal data. The unit of analysis, partner scope and source of measurement determine the intended answer. We evaluate the selected operation as well as its numerical output. A restricted agent runs against a precomputed aggregate registry.

The scientific question concerns measurement and reporting. The software cannot classify a person, estimate personal risk, diagnose autism or recommend treatment. Use only constructed group-level questions. No source video, personal data, experimental results or trained weights are distributed in this directory.

## What the study tests

* We compare the rule-led agent with a final version that gives the trained language model greater discretion. An exhaustive substitution test determines how many outputs can change when the model changes. The final model continues the fourth adapter’s training on earlier requests and errors. A separate experiment uses a local 27B model to read retrieved abstracts for real publication questions.

* The three initial small language adapters learn statistical tool selection from synthetic instructions, without clinical observations in their training text. The first two predict an operation and scope. A secondary alternative fits the operation with a consistency penalty. The initial agreement policy checks agreement between two adapter proposals and an explicit parser.
* A repeated-measurement audit distinguishes changes in the counted unit, time allocation, measurement source and estimand. The same number can arise from two different procedures.
* Statistical software tests first preserve the study design, then change specific design constraints in synthetic fixtures. The second set of fixtures is exclusively for code testing. No fabricated observation enters an empirical result.
* Video calibration uses pretrained I3D features and summary measurements. A temporal transformer, a feed-forward model and conventional regressors predict two human-coded proportions. Children stay together across folds.
* The independent infant dataset is a control for exclusive gaze coding and terminology. It does not replicate the longitudinal autism cohort.

The agent is a bounded, two-token language policy with a fixed registry and a clarification branch. The user selects the study. MLX performs constrained next-token decoding. A separate program supplies the reported number and denominators. Different policies and their failures are retained, including the prompted-only and simple rule baselines. No tool permits raw record lookup or arbitrary code execution.

## Reproducible environments

Run from this directory. Both environments were tested on macOS 27.3.1 (arm64). The measurement environment was tested on Python 3.14.10 with Apple silicon and the versions in requirements.txt. The language environment was tested separately on Python 3.11.18, MLX 0.32.2 and MLX-LM 0.31.1 on a 48 GB M3 Max. A Metal GPU is required for the supplied MLX training path. A standard CPU suffices for the statistical, geometry and vision comparison scripts. The Python and MLX stacks have separate requirements files.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.11 -m venv .mlx
.mlx/bin/python -m pip install -r requirements-mlx.txt
.venv/bin/python test_geometry.py
```

The smoke test needs no study files. Scripts use assertions for archive and alignment checks. Keep Python assertions enabled. Keep the working directory private. Caches under private/ contain study-level material subject to source terms. Do not publish the caches, data or models through Git.

## Obtain data from the original providers

Read each source's access and research terms before use. Obtain metadata.tar.gz and i3d_rgb.tar.gz from [ASD-FEAT](https://zenodo.org/records/22261227). Set ASD_ROOT to the local directory containing those two files. The script verifies SHA-256 before reading them. Both streams have a canonical recording key. Identifiers serve only for matching, repeated-measurement grouping and split checks. No attempt at identification, linkage to outside sources or reconstruction is permitted.

The [independent coding study](https://doi.org/10.3758/s13428-026-03040-x) shares a subset of coded data at [OSF](https://doi.org/10.17605/OSF.IO/HPRC2). After reviewing those terms, obtain all_concat_2026Jan15_forSharing.csv in private/tokyo/. The optional tokyo_download.py retrieves this anonymised table and verifies its digest. It never downloads source recordings. A separate data provider's consent or approval does not constitute approval for a new research use.

```sh
.venv/bin/python prepare.py "$ASD_ROOT"
.venv/bin/python check_metadata.py "$ASD_ROOT"
.venv/bin/python fit.py
.venv/bin/python analyse.py
.venv/bin/python pilot.py
.venv/bin/python certificate.py
.venv/bin/python verify_design.py
.venv/bin/python registry.py
```

The final registry combines 56 ASD-FEAT and 13 Tokyo records. For the geometry and measurement work alone, registry.py --asd-only builds an incomplete registry that must be replaced before testing the agent. The participant identifiers in different studies are never linked. The test of the final 36-month field is a release-specific audit and is not used in any learned predictor.

## Train the language policy

Question files in prompts/ are intentionally synthetic. The initial models use train.jsonl. The later expand.py script supplements these 1,104 items with 1,440 new instructions. The final replay experiment deliberately reuses the earlier test files for training. The second and third draws never enter a training step. Normalised text overlap is checked after generation. Read the chronology below before interpreting the scores. The original statistical notes, LANGUAGE-PLAN.md and EXTENSION.md give the sequence of decisions. They are local notes and do not establish prospective registration. Use the supplied files for exact replication. questions.py recreates the initial grammar and scripted challenges. The separate generated sets were created with the local writer scripts and are supplied to avoid changes from re-sampling.

```sh
.mlx/bin/python loadmodel.py
.mlx/bin/python llm.py
.mlx/bin/python factor.py train predict
.mlx/bin/python reproduction.py
.venv/bin/python evaluate.py
.venv/bin/python extension.py
.venv/bin/python committee.py
.venv/bin/python quality.py
.venv/bin/python integrity.py
.venv/bin/python witnesses.py
.mlx/bin/python expand.py
.mlx/bin/python rescore.py infer
.venv/bin/python rescore.py score
.mlx/bin/python adapt.py train
.mlx/bin/python repeat_eval.py infer
.venv/bin/python repeat_eval.py score
.mlx/bin/python adapt.py test
.venv/bin/python replay_eval.py
.venv/bin/python influence.py
.mlx/bin/python confirm_eval.py test
.venv/bin/python plots.py
.venv/bin/python -m unittest test_controller
```

loadmodel.py uses curl to obtain the pinned [MLX checkpoint](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8). It downloads weights and tokenizer files only. Subsequent MLX calls are offline. The 0.6B model uses 4-bit quantisation, rank-eight query and value adapters on the last eight layers and tied embedding scores restricted to valid output tokens. This is adapter training with a frozen backbone. The scope-only ablation reuses the primary adapter and parses role expressions directly.

The optional 27B comparisons require a locally installed batiai/qwen3.6-27b:q4 build with digest 30824a1e4eaef7b2f603444477c24b3f5c23960c26cf2baf9d22462bc8651312 and Ollama 0.40.25 listening only on loopback. The scripts send only study-level question text and public operation definitions. No measurements are included. Run compare_large.py before extension.py for the short-prompt baseline. Run documented.py and fullprompt.py for the full descriptions. Re-run plots.py afterwards. The original prompts and local versions matter. A fitted size or quantisation label is not a fair comparison of model classes.

If regenerating the optional writing sets, paraphrase.py uses the local 27B model and new_challenge.py expects a path to local gpt-oss-20b MLX weights. Their outputs are intermediate text. The supplied evaluation files are definitive. Do not replace the evaluation files during a run.

## Try the local research prototype

After creating the registry and completing the steps through adapt.py train, use either command below.

```sh
.mlx/bin/python agent.py asd "What shift in looking toward faces did trained coders record on average, combining every partner code?"
.mlx/bin/python app.py
```

The second command starts a temporary server on 127.0.0.1 and opens the default browser. Stop it with Control+C. Use --no-open to display the local address without opening a browser. The application has no account, outside analytics, question archive, public deployment or raw data access. The only inputs should be non-identifying questions about the fixed studies. The guard is fallible. Verify all selected functions against the intended scientific question. A correct aggregate can come from an unintended calculation.

## Reading the outputs

The scripts create CSV tables and four figures. See final_summary.csv for the full-denominator comparison. The method app refers to the final interactive version. The label deployed in the earlier controller and repeat tables refers to the rule-led predecessor. See proposal_summary.csv for the exact limits imposed by those rules. Registry and committee reports give the scope, action and reporting unit. Exact agreement is assessed on constructed questions. Precision among released answers must be read alongside coverage. Unanswered requests are never counted as successful numerical answers. Clinical outcomes and diagnosis are outside the prediction targets.

Use the statistical study with attribution to Liaqat et al., [ASD-FEAT preprint](https://arxiv.org/abs/2610.04051) and [dataset DOI](https://doi.org/10.5281/zenodo.22261227), and Hagihara et al., [infant gaze comparison](https://doi.org/10.3758/s13428-026-03040-x) and [data DOI](https://doi.org/10.17605/OSF.IO/HPRC2).

The MIT licence in this directory covers the new software. Upstream models, third-party software and study materials retain their own terms. This project is separate from earlier classification and video-shuffling work elsewhere in the repository.

## Demonstration and time estimates

Run `.venv/bin/python smoke_demo.py` after installing the statistical stack. It uses four artificial paired observations and no study files. The expected output is

```
Examiner counts coincide at 2. Pooled counts separate into 2 children and 4 comparisons.
First comparison. Nearest projection raises change loss by 0.005. Protected shift preserves change.
```

Allow about 1–5 seconds for this demonstration in a warm environment, plus the one-time package installation. The clean geometry test checks 30,006 examples and 176 numerical optimisations. With a local package cache setup can take a few minutes. A cold network install and model or archive downloads are bandwidth dependent and may take much longer. On the test Mac the two small adapter fits, primary evaluations and frozen comparison in llm.py together took about two minutes with weights present. Background workload can increase this considerably. No GPU is used in the data-free demonstration.

To replay an actual question after the data-dependent build, use the agent.py command above. For the tested adapters this yields call F0, the human face change with pooled scope. Confirm the scope and units in the response. The restricted agent may also ask for clarification or refuse. See the command sequence above for regenerating all inputs, fits, test predictions and tables. All generated files stay inside this working directory.

## How to adapt the calculations

For a new study, obtain appropriate permissions and use a separate private workspace. The data loaders verify the exact source versions and intentionally reject substitutes. Add a new loader instead of relabelling an incompatible target. The stats function in registry.py accepts a group vector g, two observed arrays x and y, and an optional prediction array v. Use shape (comparisons, 2 time points, 2 behaviours) with fractions between 0 and 1. Define the target and order of the two behaviours explicitly and verify that the reference lies in the triangle before applying the guarantee. Define a new role schema and regenerate the action library, tests and consent review for that study. The original controller has no evidence of generalisation to a new clinical setting.

## Runtime procedure

1. Choose a study and enter a single group-level question. Invalid requests and requests for an individual assessment are outside the interface.
2. Adapter 8404 proposes an operation and a role. The app uses the trained operation, reads the partner from the text and applies the explicit count, source, interval and scope checks in model_first.py. An unresolved request may lead to a clarification or refusal. The full earlier rule-led decision logic in intent.py is retained for the ablation experiments.
3. If the source is omitted from a simple share change, the app displays the human reference and names this assumption. It gives the original automated estimate for comparison. The no-default analysis counts each such request as a miss.
4. A registered call supplies the estimate, units, denominators and uncertainty where available. A person must verify the measurement, scope and applicability.

## Development and evaluation sequence

The project has no public preregistration. The design notes and checksum lists are local records. The primary outcome is exact operation and role agreement across every labelled question. Invalid calls, clarifications and refusals are misses on supported requests. Synthetic prompts were written from the tool definitions and their assigned labels may be incomplete or inconsistent.

| Phase | Files used | Interpretation |
|---|---|---|
| Original | challenge, paraphrases, new | 599 supported and 40 unsupported items. These were available when the rules and expanded training set were designed. |
| Draw 1 | fresh | First frozen controller check. Later used for rule revisions and replay training. |
| Draw 2 | replicate | Primary comparison of replay training and the influence of rule overrides. Available when designing the final application. |
| Draw 3 | confirm | Evaluation of the fixed application and replay adapter. No training or rule changes from this draw. |

Each draw has 168 ASD-FEAT and 52 Tokyo requests from the same local writer with new seeds. The fixed files are the benchmark. To resample in a separate scratch copy, use fresh.py, repeat_writer.py or confirm_writer.py with an empty corresponding output path. The scripts resume after the last completed operation. Regeneration can change individual questions even with the recorded seed.

The training program adapt.py reuses the previous 859 requests, adds two presentations of each of the expanded model’s errors, samples 1,008 earlier instructions, and creates 208 Tokyo-style examples. The model has access to no participant records. The reported comparison uses the complete second draw and also excludes normalised training repeats in a sensitivity analysis. The final audit checks exposure to earlier evaluation texts separately. Program influence.py enumerates every possible two-token proposal permitted by the decoder, including unsupported messages. It computes exact upper and lower bounds for the rule-led agent, keeping each user request fixed.

The local design records are FROZEN.md, REPLICATION.md and CONFIRMATION.md. The corresponding checksum files include private weight digests for run identification. Fitted weights are excluded from the repository.

## Literature validation

This separate optional research run uses a locally running 27B reader. It is not a general-purpose clinical service. The public repository includes bibliographic identifiers and scripts for this part. Public abstracts and the original questions and answers stay in iteration/private. Observe each provider’s terms. The question sources are the [BioASQ derivative](https://huggingface.co/datasets/enelpol/rag-mini-bioasq-with-metadata/tree/d197a40e378bca542b342e6a9fd8b58f3311e72c) and the [expert-labelled PubMedQA data](https://github.com/pubmedqa/pubmedqa). The [Europe PMC API](https://europepmc.org/RestfulWebService) supplies the abstracts. Metadata may change. The procedure requires curl with compressed-transfer support. Use a separate Python 3.13 environment for DuckDB.

```sh
uv venv --python 3.13 .reader
uv pip install --python .reader/bin/python duckdb==2.0.1
.reader/bin/python literature_data.py
.venv/bin/python literature.py index
.mlx/bin/python literature.py read
.venv/bin/python literature.py score
.mlx/bin/python outside.py
.reader/bin/python domain_control.py get
.mlx/bin/python domain_control.py evaluate
.reader/bin/python temporal_control.py get
.mlx/bin/python temporal_control.py assess
.mlx/bin/python repeat_eval.py negative
.reader/bin/python exam.py get
.mlx/bin/python exam.py infer
.venv/bin/python exam.py score
.mlx/bin/python confirm_eval.py prior
.venv/bin/python confirm_eval.py score
.venv/bin/python endpoint_audit.py
.venv/bin/python scope_audit.py enumerate
.mlx/bin/python scope_audit.py infer
.venv/bin/python scope_audit.py score
.venv/bin/python validate_results.py
```

The linked-document test deliberately includes the cited studies in the candidate collection. It measures ranking in that collection. A retrieved paper may support only part of an answer. Finding one linked paper differs from recovering all linked evidence, and both differ from producing a factually accurate synthesis. The model sees the question and up to five retrieved abstracts. PubMedQA uses the supplied context without its concluding answer. Literature response text and downloaded abstracts are deliberately excluded from the source release. An exact string or token overlap score does not establish factual correctness.

The separate title test links question-form article titles to abstract bodies. Program outside.py asks whether the statistical agent mistakenly issues a numerical estimate for these unrelated questions. Program domain_control.py contrasts the later release check with the frozen version on two disjoint publication periods. Neither benchmark provides independent clinician validation of the statistical registry. Confirmatory evidence requires independent users who agree on the intended analyses before inference.

Program temporal_control.py uses an additional 2010–2015 period. The confirm_eval.py steps reproduce the outcome tables for the app. The scope audit needs the literature files. For each unrelated question the audit evaluates every permissible proposal. It runs the replay adapter on the CPU only when some proposal could release a number. For this step, MLX unpacks the stored four-bit weights and uses float32 matrix products. Empty proposals in this table denote an exhaustive check that no possible proposal can return a result. The CPU and GPU may round differently. The separate examination experiment uses the [MedMCQA release](https://huggingface.co/datasets/openlifescienceai/medmcqa/tree/91c6572c454088bf71b679ad90aa8dffcd0d5868). It checks agreement with the single supplied answer index, even when the metadata say multi. All matching items came from the published training split. This is a benchmark comparison, with possible pretraining exposure. It cannot measure the correctness of narrative research answers.

The data providers retain their terms. The literature scripts cache external documents in iteration/private and write derived counts and item identifiers into tables. Keep those caches private. Do not use generated answers for health decisions.

## Matched requests and policy effects

The paired experiments ask what happens when two statistics appear together and the question exchanges which one is requested. They are exploratory tests of the saved policy. The three generator draws, the single-statistic controls, the first context test and the follow-up with crossed sentence orders have different denominators. No pooled accuracy is appropriate.

Run the structural checks in the analysis environment from this directory. They require no model, study records or external service.

```bash
.venv/bin/python -m unittest test_audit
```

For a CPU reanalysis, copy the **tables** directory from the accompanying source-data archive into a clean working copy of this directory. The scripts rebuild the derived CSV files and use the archived predictions. No local weights are needed for that route. Set aside an untouched copy of the source archive for comparison.

```bash
.venv/bin/python crossed.py
.venv/bin/python wording.py
.venv/bin/python contrast.py score
.venv/bin/python context_order.py score
.venv/bin/python audit_tables.py
.venv/bin/python score_images.py
.venv/bin/python controller_transfer.py
.venv/bin/python audit_figures.py
```

For fresh inference on Apple silicon, complete the training and confirmation steps above, then run these two commands before scoring. The private prediction files take precedence over the archived calls when present. Both scripts load the same replay adapter, unpack the quantised weights and evaluate on CPU using float32 arithmetic. Model loading still requires a working MLX installation. The requests contain only simulated text.

```bash
.mlx/bin/python contrast.py infer
.mlx/bin/python context_order.py infer
```

- `crossed.py` combines the two stored proposals with both routing policies. It also compares nearest examples, logistic regression and a constant refusal proposal. It reads `tables/final_calls.csv` and the public prompts. All feature vocabularies for the learned controls come from training rows. The analysis holds the complete set of evaluation texts fixed.
- `wording.py` adds matching directly to operation descriptions and uses only the expanded instruction set for its learned controls. The generated tests share descriptions with this comparator.
- `contrast.py` generates opposite requests with identical word unigram, bigram and within-word character features. The two sentences confound order with the cue used for context. `context_order.py` separates them. The protocol notes and hashes are local records, without independent time stamps.
- `audit_tables.py` traces errors to aggregate outputs from `registry.csv` and checks the pair bound. `audit_figures.py` regenerates the four main and two supplementary figures from the complete source tables. It supersedes the earlier figure ordering in `plots.py`.

The application remains the originally tested prototype. The extra experiments document limitations with more than one named statistic. Always inspect the selected source, procedure and unit. No independent user study has tested the workflow.

## Scanpath images, synthetic controls and model substitution

This exploratory extension uses a separate [eye-tracking scanpath release, version 1](https://doi.org/10.6084/m9.figshare.7073087.v1) and the [study report](https://doi.org/10.2196/27706). Obtain Images.rar and Metadata.rar from that record under the provider’s terms. Keep them together outside this repository. SCAN_DIR is their directory. ASD_DIR contains metadata.tar.gz from ASD-FEAT and TOKYO_CSV points to the shared all_concat_2026Jan15_forSharing.csv file. Use the analysis environment with Pillow and a RAR-capable bsdtar as on macOS. Archive hashes are checked before reading any image. The scripts do not extract files to disk.

Run these from a working copy with tables/registry.csv already generated or copied from the article source data.

```bash
.venv/bin/python -m unittest test_audit test_visual
.venv/bin/python cohort_recheck.py "$ASD_DIR" "$TOKYO_CSV"
.venv/bin/python measure_scanpaths.py "$SCAN_DIR"
```

The independent implementation of the joins checks matched source values, comparison units and leave-one-child sensitivity. The scanpath audit reads all files and reconciles metadata before computing aggregate coverage and central trace share. It checks all possible toroidal translations of every normalised participant map against the exact mean. No participant-level output is written. The synthetic time example uses specified coordinates and durations. It is not a reconstruction of any participant.

VISUAL-STUDY.md records the exploratory design. image-freeze.txt gives software, plan and adapter digests. These local checks have no independent timestamp. The 120 menu presentations are distinct combinations of question, competitor and order. The 60 unordered question–menu pairs contain 57 distinct question texts. They reuse six contrasts. This exercise assumes the correct calculation is on the menu. It does not extend the live app.

For fresh model calls, create private/ and complete the earlier MLX setup for the base and replay models. For the larger model, use a local Ollama installation with batiai/qwen3.6-27b:q4 (local digest prefix 30824a1e4eae). Only synthetic question text and schema definitions go to the loopback service. The large runs resume from the private text files. Start in a clean run directory to avoid mixing predictions. Use an identical environment if checking model outputs. Decoding can depend on hardware and runtime.

```bash
.venv/bin/python image_choices.py check
.mlx/bin/python image_choices.py 0
.mlx/bin/python image_choices.py 8404
.mlx/bin/python image_choices.py large
.mlx/bin/python controller_transfer.py infer
.venv/bin/python score_images.py
.venv/bin/python controller_transfer.py
.venv/bin/python audit_figures.py
```

The last three commands also work from the accompanying tables without inference or individual data. They reuse stored choices if there are no private predictions. These files include order_items.csv for the original 200 contextual requests. The larger-model substitution followed inspection of the menu results. It passes the same user text and allowed proposals to a different decoder, then applies the unchanged final controller. Differences cannot be attributed to model size alone. Tables and reversals share requests, so do not sum test sizes across conditions. Main figures use indices 1–4 and supplementary figures use 6 and 7 in the figure scripts.

## Bounds for constrained calls and independent database questions

The new experiments address a question about the software. Can any deterministic selector using the same inputs reach the requested statistic after the controller acts? Each request has a set of proposals the controller would turn into the correct call. For each distinct input, count the most requests any single proposal could satisfy and sum these counts. This is a label-dependent ceiling for the fixed observations. It uses no trained weights. It is not a prediction procedure.

The database benchmark uses [WikiSQL](https://github.com/salesforce/WikiSQL/tree/cffb423077756d04c1bac5bcd45167c86903fbcb), described by [Zhong, Xiong and Socher](https://arxiv.org/abs/1709.00103). The human paraphrases come from the original release. This experiment supplies field labels, chooses question pairs and restricts output to six aggregation classes. No query is executed. No raw database, question text from the source or prediction table is in this repository. This experiment evaluates a different software task. It cannot establish how autism researchers interact with the study prototype.

For replay, copy the accompanying tables into tables/ as described above. These checks do not need source text, model files or a local inference service. The scripts rebuild summaries and the additional display from archived anonymous codes. The separation control joins repeated contrasts to their source requests without treating repeats as new questions.

```bash
.venv/bin/python -m unittest test_audit test_visual test_roles
.venv/bin/python role_fields.py
.venv/bin/python external_scores.py
.venv/bin/python external_followup.py
.venv/bin/python external_display.py
```

For recomputation, obtain the [official release archive](https://github.com/salesforce/WikiSQL/raw/cffb423077756d04c1bac5bcd45167c86903fbcb/data.tar.bz2) under its upstream terms. Save it as private/wiki/data.tar.bz2. The digest check precedes reading. Training and test splits stay separate. Do not copy the resulting private/ directory into a public repository. To reconstruct the integer representation groups from the training and test files use the analysis environment.

```bash
.venv/bin/python external_operators.py freeze
.venv/bin/python decision_bound.py
```

For fresh inference, first follow the MLX setup for the base 0.6B model and local Ollama setup for the 27B model. Run freeze before inference. The following commands have no cloud inference dependency. Use a new run directory to avoid resuming a different attempt. The numerical labels and order can be compared with the archived test codes. The base path uses one restricted token decision and the larger model uses a JSON enum. Hardware and runtime versions can affect decoding.

```bash
.mlx/bin/python external_operators.py infer
.venv/bin/python external_scores.py fit
.mlx/bin/python external_followup.py infer
.venv/bin/python external_followup.py
.venv/bin/python external_display.py
```

The first four entries in table-freeze.txt belong to the initial test. The last two document a follow-up on the first 50 selected tables, planned after the initial model results. The digests document local files without an external timestamp. The plans are in TABLE-CHECK.md and TABLE-FOLLOWUP.md. The initial evaluation uses a fixed hash ordering. The comparison on 50 tables is a subset of the first experiment. Never combine these rows into a new denominator. The additional display is written as figure8 and appears as Supplementary Fig. 3.

### Comparing the same tables

After the follow-up, run `.venv/bin/python paired_tables.py` on the derived codes in `tables/external_followup_items.csv`. This exploratory analysis compares the two full-input methods on the same tables. It also gives a control that passes only the marked request to the linear classifier. Using the explicit field boundary assumes that a user or upstream system has supplied it correctly.

The all-table differences use the larger model minus each comparison method. The percentile intervals draw whole tables 20,000 times with replacement, preserving both directions, both field orders and every method together. The shared subset requires each full-input method to answer both isolated questions on a table correctly. The complementary subset is printed alongside it. The conditional results cannot estimate performance on a new question sample. This comparison was added after looking at the outcomes. It leaves the frozen predictions and plans unchanged.
