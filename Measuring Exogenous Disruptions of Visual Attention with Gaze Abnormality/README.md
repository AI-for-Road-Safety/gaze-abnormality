<p align="center">
  <h1 align="center">Measuring exogenous disruptions of visual attention with gaze abnormality</h1>
  <br/>
</p>

<p align="center">
    <a href="https://ddi2026.org/wp-content/uploads/2026/10/DDI2026-Book-of-Abstracts.pdf"><img alt="DDI 2026 Abstract" src="https://img.shields.io/badge/DDI%202026-Abstract-blue"></a>
    <a href="https://ddi2026.org/wp-content/uploads/2026/10/Exogenous-Disruptions-of-Visual-Attention-and-Gaze-Abnormality.pdf"><img alt="DDI 2026 Presentation" src="https://img.shields.io/badge/DDI%202026-Presentation-0A66C2"></a>
    <a href="https://github.com/AI-for-Road-Safety/gaze-abnormality"><img alt="GitHub" src="https://img.shields.io/badge/code-gaze--abnormality-brightgreen"></a>
    <a href="requirements.txt"><img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-yellow"></a>
</p>

This repository accompanies the DDI 2026 work on **exogenous disruptions of visual attention and gaze abnormality**. It operationalizes gaze abnormality as a self-supervised score: how much a driver's gaze under a given context differs from an expectation learned from previous observations of the same driver, or of other drivers in similar conditions.

Drivers negotiate roads with expected gaze patterns shaped by task demands and visual context. An exogenous disruption (a pedestrian suddenly jaywalking) can pull attention away from that expectation. The code trains anomaly models on baseline free-driving segments, scores disrupted segments, and tests whether disruption scores systematically outrank baseline scores across drivers.

<table>
<tr>
<td align="center" width="33%">
<strong>Training</strong><br/>
Leave-one-segment-out scoring of baseline vs. disruption with Anomaly Transformer, NCAD, and DIF.
</td>
<td align="center" width="33%">
<strong>Rank validation</strong><br/>
Ranking-based permutation tests of whether disruption scores beat baseline across participants.
</td>
<td align="center" width="33%">
<strong>Gaze visualization</strong><br/>
Descriptive metrics, contrast boxplots, Gaze Abnormality score timelines, and joint KDE contours.
</td>
</tr>
</table>

Expected gaze is learned from context-matched baseline driving. Observed gaze during an exogenous disruption is scored against that expectation. A larger contrast means the disrupted segment is more anomalous than baseline. The same pipeline supports left, right, and combined disruption working sets.

## Try the pipeline

Install dependencies, then run the main analysis steps from the project root.

```bash
pip install -r requirements.txt
```

```bash
python train.py
python visualise.py
python visualise.py contour --highlight-above 0.012
```

Useful options:

```bash
python train.py --side left
python train.py --model "Anomaly Transformer"
python train.py --subject 11 --run 3 --epochs 10 --patience 1
python visualise.py descriptive --subject 11 --run 3
python visualise.py contour --subject 11 --run 3 --highlight-above 0.002
```

## Dataset & setup

Public release ships one file: `data/gaze.csv`. It holds the labelled, analysis-ready gaze samples for every eligible subject/run (daylight + manual), including baseline and both exogenous disruptions, plus per-drive jaywalk timings. Raw HAROLD eye-tracking, vehicle logs, and schedule tables are not included.

| Item | Detail |
| --- | --- |
| Participants | 44 drivers (24 M, 20 F); N = 42 after data loss |
| Age | 25–63 years (M = 40.23, SD = 11.19) |
| Eye tracking | Tobii Glasses 3, 50 Hz |
| Simulator | High-fidelity, motion-based; urban UK road, manual driving, 30 mph |
| Baseline | 6 × 8 s (100 m) free-lane segments per working set |
| Exogenous disruption | Pedestrian jaywalk: left ~0.75 m/s (TTC ≈ 2 s), right ~1.5 m/s (TTC ≈ 4 s) |

Working sets used for contrast scoring (paper Cases 1–3):

- **Case 1 (left)**: 6 baseline + 1 left-side exogenous disruption
- **Case 2 (right)**: 6 baseline + 1 right-side exogenous disruption
- **Case 3 (left_right)**: 6 baseline + both left- and right-side exogenous disruptions

## Train contrast scores

`train.py` runs leave-one-segment-out contrast scoring. For each held-out segment, the remaining segments train the model; the held-out segment receives a mean reconstruction / anomaly score. Contrast is disruption score minus mean baseline score.

- [Anomaly Transformer](models/anomalytransformer.py): primary model with early stopping
- [NCAD](models/ncad.py): Neural Contextual Anomaly Detection
- [DIF](models/dif.py): Deep Isolation Forest

Outputs land under `output/contrast/<model>/S{sub}_R{run}_{left|right|left_right}/`.

## Validate rankings

`python visualise.py validation` reads the contrast JSON files and runs a ranking-based permutation test. For each participant, *W* is the proportion of baseline scores beaten by the disruption score. θ̂ is the mean of *W*, with a bootstrap CI and a one-sided randomization test against H₀: θ = 0.5.

```bash
python visualise.py validation
```

Writes `output/contrast/ranking_permutation.png` and `ranking_permutation.json`.

## Visualise results

`visualise.py` is the single entry point. Omit the command to run every step, or pick one:

- **descriptive** — mode, gaze dispersion, fixation duration, and saccade speed by condition
- **validation** — ranking-based permutation tests
- **plot** — stacked contrast boxplots and gain figures across models
- **line** — Gaze Abnormality score timelines through baseline and disruption segments
- **contour** — joint KDE contours; optionally highlight windows above a GA-score threshold

```bash
python visualise.py
python visualise.py plot
python visualise.py line
python visualise.py contour --highlight-above 0.012
```

## Citation

Our extended abstract is published at DDI 2026:

[DDI 2026 Book of Abstracts](https://ddi2026.org/wp-content/uploads/2026/10/DDI2026-Book-of-Abstracts.pdf)

The presentation slides are available here:

[Exogenous Disruptions of Visual Attention and Gaze Abnormality](https://ddi2026.org/wp-content/uploads/2026/10/Exogenous-Disruptions-of-Visual-Attention-and-Gaze-Abnormality.pdf)

```bibtex
@inproceedings{phan2026gaze,
    title     = {Exogenous Disruptions of Visual Attention and Gaze Abnormality},
    author    = {Phan, Huy and Gon{\c{c}}alves, Rafael and Pardo, Jorge and Shiferaw, Brook and Lee, Yee Thung and Kuo, Jonny and Lenn{\'e}, Mike and Merat, Natasha and Elhenawy, Mohammed and Glaser, Sebastien and Bhaskar, Ashish and Schroeter, Ronald},
    booktitle = {Driving Design Interaction (DDI) 2026},
    year      = {2026},
    url       = {https://ddi2026.org/wp-content/uploads/2026/10/DDI2026-Book-of-Abstracts.pdf}
}
```

## Acknowledgements

This research was supported by the Australian Government through the Department of Education’s National Industry PhD Program (project 36293) and Seeing Machines through the Chair in Empathic Machines project, including financial aid and research resources, and Australian Research Council Industrial Transformation Training Centre for Automated Vehicles in Rural and Remote Regions (IC230100001), Brisbane, QLD, 4000, Australia. The views expressed herein are those of the authors and are not necessarily those of the Australian Government or the Department of Education.

Data for this study were supported by the EPSRC HAROLD project (HAzards, Road Lighting and Driving, EP/S003576/1), with additional funding provided through the UKRI IAA Grant Scheme (IAA4176).