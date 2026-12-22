# Temporal order in video classification

Version 1.0 · Niaz M Doostyar

This directory contains the software for *Why shuffling video frames can overstate the predictive value of temporal order*. It tests the response of a fixed classifier to frame shuffling, then measures how much a matched classifier learns from the shuffled inputs. It also checks exactly when repeating identical frames changes decisions based on consecutive differences. The developmental analyses are retrospective methodological examples. This software has no clinical use.

The [MIT licence](LICENSE) covers the new code in this directory only. The rest of the repository, datasets, weights and third-party software retain their own terms. No participant records, videos, model weights, feature caches or private project settings are included. OpenAI Codex assisted with the implementation and tests. See the manuscript for the full research disclosure.

## Installation and offline demo

The study used macOS on Apple silicon, Python 3.14.10 and the CPU. The optional developmental workflow also uses FFmpeg 9.0.2. The public action download helper needs curl. No special accelerator is required. Installation can take 5–20 minutes on a current computer with binary wheels and broadband access. This is an estimate and excludes dataset transfers.

Run the following from this directory or from an extracted copy of Supplementary Software 1. Keep Python assertions enabled.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The offline demo normally takes seconds after installation. It enumerates permutations of length 2 through 8, verifies signed first and second moments and 1,152 block permutations, and tests frame repetition and classifier fitting on generated inputs. Expected balanced accuracies in the order recorded, fixed, centred and refitted are [1, 0.5, 1, 1] for the amplitude control and [1, 0.5, 0.5, 0.5] for the order control. The final output starts with PASS.

The journal software archive adds aggregate CSV tables and the local analysis plan. In that archive, `python verify.py` checks the supplied summaries and `python plots.py` redraws all five figures without downloading data. Use a fresh working copy for new experiments. The scripts write into the current directory and reuse existing feature caches.

## Public video benchmarks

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

The second command writes a separate private run directory within the project. Its clinical subdirectory contains only aggregate tables and control outputs. To reproduce figures 1 and 5, make that subdirectory available as clinical in a fresh analysis workspace and run `python plots.py`. Keep all unaggregated results private. The study used previously extracted caches. Fresh decoding of all sessions is computationally intensive and can take hours. The preparation adapter was checked against the fold assignments, retained infant files and one complete rendered session. Exact agreement following a fresh decode of all sessions has not been established.

The developmental modules construct scene and frame descriptors, analytic permutation moments, participant-level splits, paired class-stratified intervals, permutation decision bounds and transition counts. The two cohorts differ in age, recording type and outcome. Neither one is a prospective clinical evaluation of a diagnostic system.
