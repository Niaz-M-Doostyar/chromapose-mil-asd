# Statistical tool selection for autism gaze research

This directory contains the research code for a study of how a language interface chooses statistical operations on longitudinal data. The unit of analysis, partner scope and source of measurement determine the intended answer. We evaluate the selected operation as well as its numerical output. A restricted agent runs against a precomputed aggregate registry.

The scientific question concerns measurement and reporting. The software cannot classify a person, estimate personal risk, diagnose autism or recommend treatment. Use only constructed group-level questions. No source video, personal data, experimental results or trained weights are distributed in this directory.

## What the study tests

* Three small language adapters learn statistical tool selection from synthetic instructions, without clinical observations in their training text. The first two predict an operation and scope. A secondary alternative fits the operation with a consistency penalty. The final exploratory agent checks agreement between two adapter proposals and an explicit parser.
* A repeated-measurement audit distinguishes changes in the counted unit, time allocation, measurement source and estimand. The placeholder numeric result of a tool call is only one part of its meaning.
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

Question files in prompts/ are intentionally synthetic. Only train.jsonl is passed to model optimisation. The other files support held-out comparisons. The original statistical notes, LANGUAGE-PLAN.md and EXTENSION.md give the sequence of decisions. They are local notes and do not establish prospective registration. Use the supplied files for exact replication. questions.py recreates the initial grammar and scripted challenges. The separate generated sets were created with the local writer scripts and are supplied to avoid changes from re-sampling.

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
.venv/bin/python plots.py
```

loadmodel.py uses curl to obtain the pinned [MLX checkpoint](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8). It downloads weights and tokenizer files only. Subsequent MLX calls are offline. The 0.6B model uses 4-bit quantisation, rank-eight query and value adapters on the last eight layers and tied embedding scores restricted to valid output tokens. This is adapter training with a frozen backbone. The scope-only ablation reuses the primary adapter and parses role expressions directly.

The optional 27B comparisons require a locally installed batiai/qwen3.6-27b:q4 build with digest 30824a1e4eaef7b2f603444477c24b3f5c23960c26cf2baf9d22462bc8651312 and Ollama 0.40.25 listening only on loopback. The scripts send only study-level question text and public operation definitions. No measurements are included. Run compare_large.py before extension.py for the short-prompt baseline. Run documented.py and fullprompt.py for the full descriptions. Re-run plots.py afterwards. The original prompts and local versions matter. A fitted size or quantisation label is not a fair comparison of model classes.

If regenerating the optional writing sets, paraphrase.py uses the local 27B model and new_challenge.py expects a path to local gpt-oss-20b MLX weights. Their outputs are intermediate text. The supplied evaluation files are definitive. Do not replace the evaluation files during a run.

## Try the local research prototype

After creating the registry and training both initial adapters, use either of the following.

```sh
.mlx/bin/python agent.py asd "What shift in looking toward faces did trained coders record on average, combining every partner code?"
.mlx/bin/python app.py
```

The second command starts a temporary server on 127.0.0.1 and opens the default browser. Stop it with Control+C. Use --no-open to display the local address without opening a browser. The application has no account, outside analytics, question archive, public deployment or raw data access. The only inputs should be non-identifying questions about the fixed studies. The guard is fallible. Verify all selected functions against the intended scientific question. A correct aggregate can come from an unintended calculation.

## Reading the outputs

The scripts create CSV tables and four figures. Registry and committee reports give the scope, action and reporting unit. Exact agreement is assessed on constructed questions. Precision among released answers must be read alongside coverage. Unanswered requests are never counted as successful numerical answers. Clinical outcomes and diagnosis are outside the prediction targets.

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

1. Select the study from the interface and read the question. Reject invalid input.
2. Constrain each adapter to the operation vocabulary. Generate its suggested operation and argument. Override partner scope using explicit role terms for the final agreement check.
3. Compute a third proposal using the lexical rules. Apply the research-scope filter.
4. Return an unsupported response for a blocked request. Defer without an estimate on disagreement or a missing registry key.
5. For an accepted call, look up the precomputed aggregate and report the operation, unit, number of people and comparisons, weighting and any available uncertainty. For automated changes display the corresponding reference when available.
6. Evaluate exact operation and scope separately from numerical agreement. Check whether different operations collide on the observed data, native simulations and deliberately altered software-test designs.
