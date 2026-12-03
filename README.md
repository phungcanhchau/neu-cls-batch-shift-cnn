# Batch-Shift-Robust Classification of Hot-Rolled Steel Surface Defects with a Compact CNN

**Author:** Phung Canh Chau (Student No. 2025217014)
**Course:** Deep Learning, Department of Aerospace Engineering, Gyeongsang National University, 2026
**Professor:** Ko Jin-Hwan

A compact CNN (22 layers, 98,406 learnables) classifies the six hot-rolled steel defect classes of NEU-CLS
(crazing, inclusion, patches, pitted surface, rolled-in scale, scratches). Accuracy on a random split is almost
the same for a fragile and a robust model (98.6% vs 98.9%), but on a *contiguous* split, which mimics testing
on a later production batch, the baseline falls to 91.4 ± 4.2% and becomes unstable. Guided by an
illumination-reflectance model and by error analysis, two simple preprocessing steps are added: per-image
standardization (removes batch-dependent gain/offset) and CLAHE (helps low-contrast inclusions). The final model
is as accurate on the new batch as on a random split and supports automatic decisions for 97% of the images.

## Main results

| Result | Value |
|---|---|
| Generalization gap Delta (random − contiguous), baseline C0 → standardized C1 | 7.11 → 1.44 points |
| Contiguous accuracy, C0 / C1 (3 seeds) | 91.44 ± 4.19% / 97.44 ± 0.38% |
| Final model C9 (CLAHE + standardization), contiguous, 3 seeds | **99.44 ± 0.19%** |
| Final model C9, single run R3 of the -v1 network (`trainNetwork`) | 99.33% (2 errors out of 300) |
| Selective prediction, C9 (threshold 0.706 chosen on validation) | 97.0% coverage at 99.66% accuracy |

Single runs R1-R5 of the -v1 network. The network was built and analyzed in Deep Network Designer (-v1) (`results/figures/dnd_v1_layers.png`, `dnd_v1_analyze_crop.png`) and trained with `trainNetwork` (`src/v1_run_all.m`), the training function used by the -v1 app, with the training options of the report:

| Run | Method | Split | Accuracy | Errors | Inclusion recall |
|---|---|---|---|---|---|
| R1 | C0 baseline | contiguous | 92.00% | 24 | 84% |
| R2 | C1 standardization | contiguous | 98.33% | 5 | 90% |
| R3 | C9 CLAHE + standardization | contiguous | 99.33% | 2 | 96% |
| R4 | C0 baseline | random | 98.67% | 4 | 100% |
| R5 | C9 CLAHE + standardization | random | 99.00% | 3 | 98% |

## Requirements

MATLAB R2024b with Deep Learning Toolbox and Image Processing Toolbox. A GPU is optional (the multi-seed
scripts were run on one GPU; one -v1 run takes about 5 minutes).

## Data

The NEU-CLS dataset (K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for
hot-rolled steel strip surface defects," Appl. Surf. Sci., vol. 285, pp. 858-864, 2013) is **not redistributed**.
Download it from the authors and place the six class folders in `data/`:

```
data/Crazing/  data/Inclusion/  data/Patches/  data/Pitted/  data/Rolled/  data/Scratches/
```

(300 grayscale 200 x 200 images per class, e.g. `Cr_1.bmp ... Cr_300.bmp`). See [data/README.md](data/README.md).
All scripts locate the repository root from their own file location, so they can be run from any working
directory.

## Reproducing the results

Results are written to `results/` (`models/`, `predictions/`, `tables/`, `figures/`). Running a script
overwrites the corresponding files of the committed results.

**(a) Manual -v1 workflow (Deep Network Designer)**
1. Open `src/v1_setup_run.m`, set `METHOD` (`"C0"`, `"C1"`, `"C9"`) and `SPLIT` (`"contiguous"`, `"random"`)
   and run sections 1-3. Deep Network Designer opens with the network.
2. In the app: *Data > Import Image Classification Data*; training data `imdsTrain` with random reflection X and Y,
   validation data `imdsVal`.
3. Training options: adam, InitialLearnRate 0.001, MiniBatchSize 32, MaxEpochs 30, ValidationFrequency 20,
   piecewise schedule (DropFactor 0.2, DropPeriod 10), L2Regularization 0.0001, Shuffle every-epoch,
   OutputNetwork best-validation-loss. Train, then *Export > Export Trained Network and Results*.
4. Run `src/v1_evaluate.m` (figures, `net_v1_*.mat`, `pred_v1_*.csv`, `v1_summary.csv`).

**(b) Automatic runs R1-R5:** `run('src/v1_run_all.m')` reproduces the plan of the table above with
`trainNetwork` (same data, network, augmentation and options as the -v1 app). The runs R1-R5 of the report (and the networks in
`results/models/`) were trained this way.

**(c) Figures and tables of the report:** `run('src/make_figures.m')` redraws the figures of the report from the saved
networks (no training) and rewrites `table_brightness_by_subset.csv` and `table_selective_prediction.csv`.
`src/verify_saved_models.m` re-evaluates the five saved networks (inference only) and compares them with
`pred_v1_*.csv` and Table IX; `src/benchmark_inference.m` measures inference time.
Figures redrawn with `matlab -batch` are about 36 px larger per side than the committed ones (different figure
decorations/DPI); the committed PNGs are byte-identical to the images in the report.

**(d) Multi-seed experiments** (`experiments/`, `trainnet`, 3 seeds each, 10-40 minutes each on a GPU):
`expA_final.m` (Table V), `v3_robust.m` and `v4_c5_c6.m` (Table VII), `v5_improvements.m` (Table VIII),
`gradcam_analysis.m` (needs the networks saved by `v4_c5_c6.m`).

> GPU training is not deterministic, and `trainnet` and `trainNetwork` do not share random streams, so repeated
> runs can differ slightly from the numbers above (a few tenths of a point; the baseline C0 on the contiguous
> split varies by several points between seeds). Timing numbers depend on the machine: the committed
> `inference_benchmark.csv` was measured on an Intel Core i5-14600KF / RTX 4060.

## File guide

### `src/`

| File | Content |
|---|---|
| `readRaw.m` | ReadFcn for C0: grayscale, values in [0,1], no per-image normalization |
| `readStandardized.m` | ReadFcn for C1: per-image standardization `(x - mean) / std` |
| `readCLAHE.m` | ReadFcn for C9: CLAHE (`adapthisteq`) + per-image standardization (final model) |
| `v1_setup_run.m` | Prepares one run (preprocessing, split) and opens Deep Network Designer (-v1) with the CNN |
| `v1_evaluate.m` | Evaluates an exported network; saves confusion matrix, training curves, network, predictions, `v1_summary.csv` |
| `v1_run_all.m` | Runs R1-R5 automatically |
| `make_figures.m` | The figures of the report (fig1-fig6, confusion matrices, training curves) and the tables `table_brightness_by_subset.csv`, `table_selective_prediction.csv` |
| `selective_prediction.m` | Table X (reject option) from the scores stored in the `.mat` files (no inference) |
| `verify_saved_models.m` | Inference-only check of the five saved networks against Table IX and `pred_v1_*.csv` (`verify_saved_models.csv`) |
| `benchmark_inference.m` | Inference time of the C9 network (`inference_benchmark.csv`) |

### `experiments/`

| File | Content |
|---|---|
| `expA_final.m` | Experiment A: C0/C1 x {contiguous, interleaved, random} x 3 seeds -> `expA_results_*.csv` |
| `v3_robust.m` | Ablation C0-C4 (rotation, brightness/contrast augmentation) -> `v3_results_*.csv` |
| `v4_c5_c6.m` | Ablation C5-C7 (translation, gamma, 0-255 scale); saves `net_v4_*.mat` -> `v4_results_*.csv` |
| `v5_improvements.m` | C1 baseline, C8 max pooling, C9 CLAHE, C10 train+val -> `v5_results_*.csv` |
| `gradcam_analysis.m` | Error analysis of C1 (In_252-257) and Grad-CAM comparison -> `C1_misclassified_images.csv` |

### `results/`

| Folder | Content |
|---|---|
| `models/` | `net_v1_<method>_<split>.mat`: trained networks of R1-R5 (and test-file lists, scores) |
| `predictions/` | `pred_v1_*.csv`: per-image test predictions and confidence |
| `tables/` | `v1_summary.csv`, `table_*.csv`, `inference_benchmark.csv`, multi-seed CSVs |
| `figures/` | Figures of the report (byte-identical to the images in the report) and `dnd_v1_*.png` (Deep Network Designer screenshots) |

`expA_chart.png`-like outputs of the multi-seed scripts go to `results/figures/` when you run them.

Tags used in the CSV tables: `C0_raw`, `C1_standardized`, `C2_rot90`, `C3_brightness_contrast`, `C4_all`,
`C5_translate`, `C6_standardized_gamma`, `C7_scale255`, `C8_maxpool`, `C9_clahe`, `C10_trainval`.

Note: the `.mat` files of R1-R5 store the original absolute paths of the test images; the scripts here
re-map them to `data/`.

## File name mapping

Files were renamed from Vietnamese to English; code bodies are unchanged (only names, comments and printed strings
differ). 
| Original name | Name in this repository |
|---|---|
| `docGoc.m` | `src/readRaw.m` |
| `chuanHoaAnh.m` | `src/readStandardized.m` |
| `chuanHoaCLAHE.m` | `src/readCLAHE.m` |
| `v1_thinghiem.m` | `src/v1_setup_run.m` |
| `v1_danhgia.m` | `src/v1_evaluate.m` |
| `v1_chay_tat_ca.m` | `src/v1_run_all.m` |
| `ve_lai_hinh_v5.m` (figures of report v5; `hinh_EN.m` and `ve_lai_hinh.m` are older versions and were dropped) | `src/make_figures.m` |
| `do_toc_do.m` | `src/benchmark_inference.m` |
| `expA_final.m` | `experiments/expA_final.m` |
| `v3_robust.m`, `v4_c5_c6.m` | `experiments/v3_robust.m`, `experiments/v4_c5_c6.m` |
| `experiments_v5/v5_caitien.m` | `experiments/v5_improvements.m` |
| `gradcam_phantich.m` | `experiments/gradcam_analysis.m` |
| `expA_ketqua_chitiet.csv`, `expA_ketqua_tomtat.csv` | `results/tables/expA_results_detail.csv`, `expA_results_summary.csv` |
| `v3_ketqua_*.csv`, `v4_ketqua_*.csv`, `v5_ketqua_*.csv` (`chitiet` / `tomtat`) | `v3_results_*.csv`, `v4_results_*.csv`, `v5_results_*.csv` (`detail` / `summary`) |
| `C1_anh_doan_sai.csv` (columns `That, Doan, DoTinCay`, `SoLoi`) | `C1_misclassified_images.csv` (`True, Predicted, Confidence`, `Errors`) |
| `net_C0_goc.mat`, `net_C1_chuanhoa.mat` (written by `v4_c5_c6.m`) | `net_v4_C0_raw.mat`, `net_v4_C1_standardized.mat` (not committed) |
| configuration tags `C0_goc`, `C1_chuanhoa`, `C2_xoay90`, `C3_sangtuongphan`, `C4_tatca`, `C5_dichchuyen`, `C6_chuanhoa_gamma`, `C7_thang255` | `C0_raw`, `C1_standardized`, `C2_rot90`, `C3_brightness_contrast`, `C4_all`, `C5_translate`, `C6_standardized_gamma`, `C7_scale255` |
| `taoMang` (local function) | `buildLayers` |
| unchanged names | `v1_summary.csv`, `table_*.csv`, `inference_benchmark.csv`, `net_v1_*.mat`, `pred_v1_*.csv`, `v3_robust.m`, `v4_c5_c6.m` |

Not included (not used for any number or figure of the report): `diag_v3.m`, `nguong_tuchoi.m`, `main.m`, `main_v2.m`,
`verif_rev.m`, `c1_train_c9_random_3seeds.m` (prepared but never run).

## Where each number comes from

Report: `Final_Report_EN_final_v6` (English) / `Bao_cao_cuoi_ky_VI_final_v6` (Vietnamese).

| Report item | CSV / file | Script |
|---|---|---|
| Table V (protocol x C0/C1, 3 seeds), Fig. 3 (typed from Table V) | `expA_results_summary.csv`, `expA_results_detail.csv` | `experiments/expA_final.m` |
| Table VI (brightness per subset), Fig. 4 | `table_brightness_by_subset.csv` | `src/make_figures.m` |
| Table VII, rows C0, C1, C5, C6, C7 | `v4_results_summary.csv`, `v4_results_detail.csv` | `experiments/v4_c5_c6.m` |
| Table VII, rows C2, C3, C4 (and the recall range 72-92% of C2) | `v3_results_summary.csv`, `v3_results_detail.csv` | `experiments/v3_robust.m` |
| Section V-C pooled values (C0 90.7%, 85-96%, nine runs; C1 97.5%, 96.3-98.3%, twelve runs) | contiguous runs of `expA_`, `v3_`, `v4_`, `v5_results_detail.csv` (C0: expA, v3, v4; C1: expA, v3, v4, v5) | the four scripts above |
| Table VIII (C1, C8, C9, C10) | `v5_results_summary.csv`, `v5_results_detail.csv` | `experiments/v5_improvements.m` |
| Table IX (R1-R5), Fig. 5 | `v1_summary.csv`, `pred_v1_*.csv`, `net_v1_*.mat` (training curves: `info` in the .mat); re-checked by `verify_saved_models.csv` | `src/v1_run_all.m`, `src/v1_evaluate.m`, `src/verify_saved_models.m` |
| Table X, Fig. 8 (and In_252 / In_284 confidences 0.71 / 0.67) | `table_selective_prediction.csv`, `pred_v1_C9_contiguous.csv` | `src/selective_prediction.m`, `src/make_figures.m` |
| Figs. 6-7 (Grad-CAM) | `fig5_gradcam_*.png` | `src/make_figures.m` |
| Error analysis of C1 (In_252-257) | `C1_misclassified_images.csv` | `experiments/gradcam_analysis.m` |
| Forward pass 1.8-4.2 ms on the CPU, CLAHE 3.0-7.8 ms | `inference_benchmark.csv` (1.8 ms, 3.0 ms), `inference_benchmark_second_measurement.csv` (4.2 ms, 7.8 ms) | `src/benchmark_inference.m` |

Notes (please read):
- The multi-seed tables (V, VII, VIII) come from `trainnet` runs of the scripts in `experiments/`; the networks of those runs were
  **not saved**. The `v3_results_*.csv` files may differ from earlier runs of `v3_robust.m` that were overwritten; the report
  v6 uses the numbers of the CSV files in this repository.
- Rows C0, C1 and C5-C7 of Table VII come from one run set (`v4_c5_c6.m`); rows C2-C4 come from a separate run set
  (`v3_robust.m`) whose own C0 and C1 references reached 90.0 ± 5.6% and 97.7 ± 0.6% (`v3_results_summary.csv`). C2-C4 must
  be compared with these references: C2 (91.4 ± 1.6%) brings no gain over its own baseline (90.0 ± 5.6%), C3 (96.3 ± 0.7%)
  helps but stays below standardization (97.7 ± 0.6%), and C4 brings nothing (97.1 ± 0.8%). The report v6 states this in a
  note below Table VII and in Section V-C.
- C4 of the project v1 scripts is "C1 + rotation + brightness/contrast" (`C4_all`), as stated in the report v6.
  C10 was trained for 12 epochs without a validation set (learning rate x0.2 every 8 epochs); all other models use 30 epochs and
  the best-validation-loss network.
- R1-R5 were trained with `trainNetwork` via `src/v1_run_all.m` on the network designed and analyzed in Deep Network Designer
  (-v1); the screenshots (`dnd_v1_layers.png`, `dnd_v1_analyze*.png`) show the -v1 app.
- Tables IX and X come from the five networks in `results/models/` (`src/verify_saved_models.m` re-evaluates them on the CPU:
  accuracies 92.00, 98.33, 99.33, 98.67, 99.00% and 0 differences with `pred_v1_*.csv`).
- Timing (report v6: forward pass 1.8-4.2 ms and CLAHE 3.0-7.8 ms per image on the CPU, i.e. under 15 ms): `inference_benchmark.csv` is the first measurement (CPU 1.8 ms, GPU 1.6 ms, CLAHE 3.0 ms per image, RTX 4060 workstation).
  A later measurement on the same workstation, run with `matlab -batch`, gave CPU 4.2 ms, GPU 3.6 ms and 7.8 ms for the
  preprocessing (`inference_benchmark_second_measurement.csv`; the original file of that run was overwritten, its values were
  taken from the console output). Timings depend on system load.
- The statement "loss falls from about 1.6 to 0.2 within the first two epochs" refers to the validation loss at iteration 1
  (1.6) and the 20-iteration moving average of the training loss after two epochs (0.20), both stored in `info` of
  `net_v1_C9_contiguous.mat`.

## Citation

```bibtex
@misc{phung2026batchshift,
  author       = {Phung, Canh Chau},
  title        = {Batch-Shift-Robust Classification of Hot-Rolled Steel Surface Defects with a Compact CNN:
                  Evaluation Protocol, Physical Diagnosis and Contrast-Aware Preprocessing},
  year         = {2026},
  howpublished = {Final project report, Deep Learning, Gyeongsang National University},
  note         = {Code and results: neu-cls-batch-shift-cnn}
}
```

## License

MIT, see [LICENSE](LICENSE). The NEU-CLS dataset has its own terms; see Song and Yan (2013).
