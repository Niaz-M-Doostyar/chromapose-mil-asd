# Feature scaling and video shuffling

Version 3.0 · Niaz M Doostyar

Code for *Feature scaling can reverse the measured effect of shuffling video frames*. A fixed affine classifier is evaluated with two choices of standardisation. We report ordered accuracy, accuracy of the winner at the exact mean permutation score, mean accuracy over random orders and paired contrasts. The experiments include fully frozen Kinetics video encoders with trained linear readouts.

The [MIT licence](LICENSE) applies to new code in this directory. Source data, model weights, dependencies and the original project keep their own terms. This versioned directory contains no videos, participant records, weights or feature caches. OpenAI Codex helped design the analyses, write and run code, interpret results, prepare figures and draft documentation. These checks do not constitute independent replication. Earlier work remains in its original directory. Use this folder alone for the version 3 paper.

## Offline demonstrations

Use a fresh copy of this directory with Python 3.14.10 on macOS. The study ran on an Apple silicon CPU. No specialised hardware is required. Allow 5–20 minutes for installing binary wheels on a broadband connection, excluding data and model downloads.

```sh
umask 077
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scale_demo.py
python demo.py
```

The first command after installation uses two ramps with slopes one and three. It checks 24 block orders at each of two lengths and the upper and lower decision boundaries. Expected signed losses at one and eight copies, updated then frozen within each count, are 0, 0, +0.5 and −0.5. The second demo checks permutation moments, synthetic controls and probe fits. Both print PASS within seconds on the tested CPU. Keep Python assertions enabled.

Supplementary Software 1 includes the aggregate results. In its root, run `python verify.py`, `python verify_scaling.py`, `python verify_blocks.py` and `python scaling_figures.py` to check summaries and redraw the five current figures without downloading videos. Use another working copy to regenerate results from original inputs. Scripts reuse caches. Start fresh after any change to inputs, sampling, code or weights.

## Gesture data and transformer experiments

Obtain the original 640 × 480 videos and annotations from [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/), by Benitez-Garcia, Olivares-Mercado, Sanchez-Perez and Yanai ([ICPR paper](https://doi.org/10.1109/ICPR48806.2021.9412317)). Data and annotations are CC BY 4.0. This study selects gesture intervals, samples and transforms frames and reports aggregate measures. The providers do not endorse this analysis.

Place the five archives videos01.tgz through videos05.tgz, Annot_TrainList.txt, Annot_TestList.txt and metadata.csv in data/. Do not unpack. Despite the MP4 label on the data page, the source archive members we processed have AVI filenames. Retain the official training/test split. The reported sample is limited to the complete members specified in `selection.py`. See [IPN-PLAN.md](IPN-PLAN.md), [AVAILABILITY.md](AVAILABILITY.md) and [SAMPLING.md](SAMPLING.md). The local plans are not a public preregistration.

For a broader run of the main analysis only, change PRIMARY and DENSE in a fresh copy of selection.py to five counts of 40. The one training video with an undecodable endpoint remains excluded. This deliberate change will give different results. The original random permutation of the full annotation row numbers remains fixed. The Complete condition limits fitting and evaluation to people who contributed all four videos.

Use [Video Swin Tiny](https://download.pytorch.org/models/swin3d_t-7615ae03.pth), [MobileNetV3 Small](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) and [ResNet18](https://download.pytorch.org/models/resnet18-f37072fd.pth) in weights/ under the published filenames. TorchVision loads R(2+1)D-18 KINETICS400_V1 into its cache. The video models use the supplied weight transforms. Neither is fine-tuned. The source frame arrays never leave local processing. Keep private/, data/ and weights/ out of version control.

Run the original benchmark preparation below before the combined analysis. The IPN and Swin extraction commands can run in either order. Allow several hours on a laptop for full extraction, simulation and verification, including the original comparisons. Downloads depend on provider access and can take longer.

```sh
python ipn.py data weights
python ipn.py data weights --verify-inputs
python selection.py
python bridge.py weights/swin3d_t-7615ae03.pth
python check_inputs.py --analysis . --davis /path/to/DAVIS-2017-trainval-480p.zip --out tables
python scaling.py
python inputs.py
python sampling.py --encode weights
python replicate.py
python training_sensitivity.py
python refit_bootstrap.py
python block_encode.py
python shuffle_units.py
python refit_blocks.py
python controls.py --analysis . --out tables --davis /path/to/DAVIS-2017-trainval-480p.zip
python direction.py --analysis . --out tables
python sources.py /path/to/DAVIS-2017-trainval-480p.zip
python verify_scaling.py
python verify_blocks.py
python scaling_figures.py
```

- `scaling.py` checks material repetition, the sorted and pairwise formulas, both policy paths, class switches and 512 shared draws. Run `python scaling.py --datasets Weizmann KTH --encoders mobile resnet --out basic` for the discovery analysis alone after original benchmark preparation.
- `inputs.py` fits separate chronological and shuffled probes, then evaluates both on the same held-out examples. In each two-letter code the first letter gives training, the second testing. O is chronological, U shuffled. Correctness is averaged across four held-out random inputs. The 32-frame comparison keeps the one-copy coefficients.
- `sampling.py` uses adjacent duplication or new samples over the entire recorded interval. The original frame experiment uses central 16-frame windows. Their baselines need not coincide.
- `training_sensitivity.py` omits each training participant in turn and refits the classifier and both scalers. It keeps test people and permutations fixed and reports only ranges and counts. This post hoc diagnostic assesses training influence. The 23 fits are dependent.
- `replicate.py` recomputes all external scale contrasts and video accuracies from the stored features with separate code. `verify_scaling.py` checks aggregate numerical relationships. `controls.py`, `direction.py` and `sources.py` reproduce the post hoc controls.
- Accuracy and loss fields in CSV files are fractions. Multiply differences by 100 for percentage points. Updated and frozen refer to ordered training statistics. A change in the scaler is distinct from fitting a new classifier. Token permutations occur after contextual encoding. They cannot remove all timing information from the vectors.

For another dataset, supply a floating-point array of shape clips × positions × channels to `scaling.means` or `scaling.check`. The latter also needs consecutive integer labels starting at zero, group IDs, disjoint held-out group masks and opaque numeric clip indices. Follow `scaling.datasets` for the split contract. Keep all records from any one participant in the same partition. The algebra requires fixed-length inputs, a common positive copy count and an affine score on mean absolute changes.

## Matched shuffle controls and refits

These exploratory checks follow the specifications in [BLOCKS.md](BLOCKS.md) and [RESAMPLING.md](RESAMPLING.md). The four shuffle draws and the exact winner at the mean score target different quantities. Table fields are in fractions. Multiply a signed contrast by 100 for percentage points.

- `block_encode.py` checks the original input hashes and re-encodes 421 held-out excerpts under four orders with copies kept together. It requires the public weights in weights/ and complete eligible recordings. The published sample is fixed even if more archives become available. One IPN test participant lacks a second decode. All 349 IPN training examples are still used.
- `shuffle_units.py` uses chronological fits. It compares block and individual shuffling at eight copies per encoded vector or two copies per RGB frame. The unit-norm control normalises each change descriptor before standardisation, retaining a zero vector unchanged. Its model is separately fitted. The block result under updated scaling is an identity only for the fixed change features.
- `refit_bootstrap.py` resamples the 23 training and eight evaluation participants separately, refits using every sampled occurrence and retains the original test draws. 2,000 replicates are shared between the two models. These percentile ranges measure sensitivity to the observed sample. They do not measure replication probabilities.
- `refit_blocks.py` independently calculates the difference between the two policy contrasts using only shuffled predictions. It repeats fitting and held-out participant sampling on the two disjoint split datasets. The ordered baseline cancels. See RESAMPLING.md for the post hoc design.
- `verify_blocks.py` checks the aggregate results. `synthetic.py` supports the data-free checks in `demo.py`. Use a fresh working directory when regenerating outputs. The aggregate tables supplied with the paper refer only to the published subset. A larger run would require updating membership and sample-size assertions for the new experiments.

## Original public video benchmarks

Review the terms for [KTH](https://www.csc.kth.se/cvap/actions/), [Weizmann](https://doi.org/10.1109/TPAMI.2007.70711) and [DAVIS 2017](https://davischallenge.org/davis2017/code.html) before obtaining the data. We used the non-commercial research copies of [KTH](https://huggingface.co/datasets/dronefreak/KTH-Actions) and [Weizmann](https://huggingface.co/datasets/dronefreak/Weizmann-Actions). These H.264 copies are unofficial. The repository revisions are pinned in `fetch_videos.py`. Use `python fetch_videos.py --manifest-only` for the file manifest and KTH annotation check alone.

Obtain DAVIS-2017-trainval-480p.zip from the DAVIS site and retain the archive. Put [MobileNetV3 Small](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) and [ResNet18](https://download.pytorch.org/models/resnet18-f37072fd.pth) in a directory called weights with their original filenames. TorchVision retrieves R(2+1)D-18 KINETICS400_V1 if absent from its cache. The assigned video orders and the SHA-256 checks for the DAVIS archive and the KTH timing file are in `encode.py`.

```sh
umask 077
python fetch_videos.py
python encode.py weights /path/to/DAVIS-2017-trainval-480p.zip weizmann davis d1 d2 d3 d4
python experiment.py
python neural_checks.py
python summarize.py
python cross_orders.py
python verify.py
```

Allow tens of minutes on a modern laptop CPU for feature extraction and analysis, in addition to downloads. Timing varies with hardware. The full run processes 93 Weizmann recordings, 599 KTH recordings and 88 retained DAVIS scenes. We use one central 16-frame sample in each recording or first KTH take. The two DAVIS orders have the same frames and opposite labels. The task measures temporal discontinuity and has no segmentation endpoint.

- `experiment.py` fits training-only scalers and balanced logistic probes. It checks that no actor or scene appears in both partitions. It tests mean, centred, scaled and refitted inputs, frame repetitions, reverse playback and two-way walk/run transfer.
- `neural_checks.py` varies the fitting permutation for the frozen video encoder and fits a two-layer transformer on MobileNetV3 features. `summarize.py` estimates paired intervals and checks the first change in the winning class. `cross_orders.py` also evaluates shuffled training on recorded test clips and repeats the calculation with explicitly duplicated frames.
- `private/` holds unaggregated outputs. Keep it local. `tables/` holds the analytical summaries. In tables, C is inverse regularisation strength. At C = 0.01, Fixed uses the exact mean score for frame models. Sampled averages correctness over 512 frame-model permutations or four video-model orders. In the reciprocal tables O denotes recorded or assigned order and U denotes unordered inputs. Training comes first.
- `verify.py` tests group means, paired intervals and numerical checkpoints. Results may vary with decoder, platform or library version. Investigate any verification failure before interpreting comparisons.
