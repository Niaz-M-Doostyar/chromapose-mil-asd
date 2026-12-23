# Feature scaling and video shuffling

Version 2.0 · Niaz M Doostyar

Code for *Feature scaling can reverse the measured effect of shuffling video frames*. A fixed affine classifier is evaluated with two choices of standardisation. We report ordered accuracy, accuracy of the winner at the exact mean permutation score, mean accuracy over random orders and paired contrasts. The experiments include fully frozen Kinetics video encoders with trained linear readouts. There is no endpoint for clinical use.

The [MIT licence](LICENSE) applies to new code in this directory. Source data, model weights, dependencies and the original project keep their own terms. This repository contains no videos, person-level results, weights or feature caches. OpenAI Codex helped design the analyses, write and run code, interpret results, prepare figures and draft documentation. These checks do not constitute independent replication. Version 1.0 remains available at [its original commit](https://github.com/Niaz-M-Doostyar/chromapose-mil-asd/tree/262d024d01ac86763c44c237914fb5dffd7d6c9c/temporal-order).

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

Supplementary Software 1 includes the aggregate results. In its root, run `python verify.py`, `python verify_scaling.py` and `python scaling_figures.py` to check summaries and redraw the five current figures without downloading videos. The older `plots.py` is retained for historical work only. Use another working copy to regenerate results from original inputs. Scripts reuse caches. Start fresh after any change to inputs, sampling, code or weights.

## Gesture data and transformer experiments

Obtain the original 640 × 480 videos and annotations from [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/), by Benitez-Garcia, Olivares-Mercado, Sanchez-Perez and Yanai ([ICPR paper](https://doi.org/10.1109/ICPR48806.2021.9412317)). Data and annotations are CC BY 4.0. This study selects gesture intervals, samples and transforms frames and reports aggregate measures. The providers do not endorse this analysis.

Place the five archives videos01.tgz through videos05.tgz, Annot_TrainList.txt, Annot_TestList.txt and metadata.csv in data/. Do not unpack. Despite the MP4 label on the data page, the source archive members we processed have AVI filenames. Retain the official training/test split. The reported sample is limited to the complete members specified in `selection.py`. See [IPN-PLAN.md](IPN-PLAN.md), [AVAILABILITY.md](AVAILABILITY.md) and [SAMPLING.md](SAMPLING.md). The local plans are not a public preregistration.

For a broader run, change PRIMARY and DENSE in a fresh copy of selection.py to five counts of 40. The one training video with an undecodable endpoint remains excluded. This deliberate change will give different results. The original random permutation of the full annotation row numbers remains fixed. The Complete condition limits fitting and evaluation to people who contributed all four videos.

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
python controls.py --analysis . --out tables --davis /path/to/DAVIS-2017-trainval-480p.zip --labels /path/to/subject_labels.csv
python direction.py --analysis . --out tables
python sources.py /path/to/DAVIS-2017-trainval-480p.zip
python verify_scaling.py
python scaling_figures.py
```

The labels argument to controls.py is optional. Omit it if the infant metadata are unavailable. The optional partition check uses clinical/estimates.csv, supplied among the aggregate software outputs or produced by the developmental workflow. With no developmental material, the other benchmark controls still run.

- `scaling.py` checks material repetition, the sorted and pairwise formulas, both policy paths, class switches and 512 shared draws. Run `python scaling.py --datasets Weizmann KTH --encoders mobile resnet --out basic` for the discovery analysis alone after original benchmark preparation.
- `inputs.py` fits separate chronological and shuffled probes, then evaluates both on the same held-out examples. In each two-letter code the first letter gives training, the second testing. O is chronological, U shuffled. Correctness is averaged across four held-out random inputs. The 32-frame comparison keeps the one-copy coefficients.
- `sampling.py` uses adjacent duplication or new samples over the entire recorded interval. The original frame experiment uses central 16-frame windows. Their baselines need not coincide.
- `training_sensitivity.py` omits each training participant in turn and refits the classifier and both scalers. It keeps test people and permutations fixed and reports only ranges and counts. This post hoc diagnostic assesses training influence. The 23 fits are dependent.
- `replicate.py` recomputes all external scale contrasts and video accuracies from the stored features with separate code. `verify_scaling.py` checks aggregate numerical relationships. `controls.py`, `direction.py` and `sources.py` reproduce the post hoc controls.
- Accuracy and loss fields in CSV files are fractions. Multiply differences by 100 for percentage points. Updated and frozen refer to ordered training statistics. A change in the scaler is distinct from fitting a new classifier. Token permutations occur after contextual encoding. They cannot remove all timing information from the vectors.

For another dataset, supply a floating-point array of shape clips × positions × channels to `scaling.means` or `scaling.check`. The latter also needs consecutive integer labels starting at zero, group IDs, disjoint held-out group masks and opaque numeric clip indices. Follow `scaling.datasets` for the split contract. Keep all records from any one participant in the same partition. The algebra requires fixed-length inputs, a common positive copy count and an affine score on mean absolute changes.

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
python plots.py
```

Allow tens of minutes on a modern laptop CPU for feature extraction and analysis, in addition to downloads. Timing varies with hardware. The full run processes 93 Weizmann recordings, 599 KTH recordings and 88 retained DAVIS scenes. We use one central 16-frame sample in each recording or first KTH take. The two DAVIS orders have the same frames and opposite labels. The task measures temporal discontinuity and has no segmentation endpoint.

- `experiment.py` fits training-only scalers and balanced logistic probes. It checks that no actor or scene appears in both partitions. It tests mean, centred, scaled and refitted inputs, frame repetitions, reverse playback and two-way walk/run transfer.
- `neural_checks.py` varies the fitting permutation for the frozen video encoder and fits a two-layer transformer on MobileNetV3 features. `summarize.py` estimates paired intervals and checks the first change in the winning class. `cross_orders.py` also evaluates shuffled training on recorded test clips and repeats the calculation with explicitly duplicated frames.
- `private/` holds unaggregated outputs. Keep it local. `tables/` holds the analytical summaries. In tables, C is inverse regularisation strength. At C = 0.01, Fixed uses the exact mean score for frame models. Sampled averages correctness over 512 frame-model permutations or four video-model orders. In the reciprocal tables O denotes recorded or assigned order and U denotes unordered inputs. Training comes first.
- `verify.py` tests group means, paired intervals and numerical checkpoints. `plots.py` draws the panels supported by the available summaries. Results may vary with decoder, platform or library version. Investigate any verification failure before interpreting comparisons.

## Developmental examples

Obtain permitted copies of [OpenPose-ADOS v2](https://doi.org/10.5281/zenodo.12658214) and [ASD-FEAT](https://doi.org/10.5281/zenodo.22261227). Follow the data owners’ conditions for research use, privacy and attribution. Use only the released skeleton renderings and infant features. The analysis does not require identifiable home video. Keep all individual-level files outside version control.

Use the directory containing training_set and testing_set, the released subject_labels.csv and the 12-month RGB arrays from i3dfeatures/frame16/rgb. Supply the two weight files listed above. TorchVision will request VGG16 IMAGENET1K_V1 if absent. The final path must be a new private destination. The project references the infant arrays by local path, so keep them in place.

```sh
umask 077
python developmental/prepare.py /path/to/autism_data_anonymized /path/to/subject_labels.csv /path/to/i3dfeatures/frame16/rgb weights /private/path/new-project
PYTHON="$(command -v python)" bash run_developmental.sh /private/path/new-project
```

The second command writes a separate private run directory within the project. Its clinical subdirectory contains only aggregate tables and control outputs. To reproduce the historical figures 1 and 5, make that subdirectory available as clinical in a fresh analysis workspace and run `python plots.py`. Keep all unaggregated results private. The study used previously extracted caches. Fresh decoding of all sessions is computationally intensive and can take hours. The preparation adapter was checked against the fold assignments, retained infant files and one complete rendered session. Exact agreement following a fresh decode of all sessions has not been established.

The developmental modules construct scene and frame descriptors, analytic permutation moments, participant-level splits, paired class-stratified intervals, permutation decision bounds and transition counts. The two cohorts differ in age, recording type and outcome. Neither one is a prospective clinical evaluation of a diagnostic system.
