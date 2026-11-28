# Does paired training still help when deepfake videos are compressed?

Code and results for the paper "Does Paired Training Still Help When Deepfake Videos Are Compressed? A Small-Scale Replication and Extension" (Abhishek Nikathil Sudarsanan, student ID 77256).

A linear classifier is trained on frozen CLIP ViT-L/14 face features with either paired real videos (the fakes' own source videos) or unpaired real videos (no shared source video or identity). Both are tested on identical FaceForensics++ test videos and on an 80-video DeepFakeDetection subset, unchanged (c23) and re-encoded with x264 at CRF 30 and CRF 40.

## Results

Video-level AUROC, mean over 5 seeds. Gap = paired minus unpaired. The interval is a 95% percentile bootstrap over test videos.

| Test set | Compression | Paired | Unpaired | Gap | 95% interval |
|---|---|---|---|---|---|
| FF++ test (92 videos) | c23 | 0.972 | 0.958 | +0.014 | [0.001, 0.030] |
| FF++ test | CRF 30 | 0.962 | 0.941 | +0.022 | [0.005, 0.039] |
| FF++ test | CRF 40 | 0.911 | 0.888 | +0.024 | [0.005, 0.044] |
| DFD subset (80 videos) | c23 | 0.798 | 0.800 | -0.002 | [-0.020, 0.015] |
| DFD subset | CRF 30 | 0.722 | 0.727 | -0.005 | [-0.027, 0.017] |
| DFD subset | CRF 40 | 0.662 | 0.657 | +0.005 | [-0.020, 0.031] |

The gaps in this table are differences of the mean AUROCs. `gap_bootstrap_ci.csv` stores the mean of the bootstrap gaps, which can differ in the third decimal.

## Files

| File | Content |
|---|---|
| `faceforensics_paired_training.ipynb` | Full notebook (Google Colab, T4 GPU) |
| `results_c23.csv` | Per-seed AUROC at c23 for all 200 DFD videos and the FF++ test split |
| `results_compression.csv` | Per-seed AUROC at c23, CRF 30 and CRF 40 on the 80-video DFD subset and the FF++ test split |
| `gap_bootstrap_ci.csv` | Gap and 95% bootstrap interval for each test set and compression level |
| `fig_auroc_by_compression.png` | Figure 1 of the paper |

## Data (not included)

The FaceForensics++ and DeepFakeDetection videos and all face images are not in this repository, because the FaceForensics++ Terms of Use do not allow redistribution. Request access at https://github.com/ondyari/FaceForensics. You then receive `download_ffpp.py`, which the notebook calls. The official split files (`train.json`, `val.json`, `test.json`) are downloaded by the notebook from the same repository.

## How to reproduce

Run the notebook in Google Colab with a T4 GPU, with `download_ffpp.py` uploaded to `/content`. The cells run in this order:

| Cells | Step |
|---|---|
| 0-7 | Download the first 300 original and the first 300 Deepfakes FF++ videos, and the first 100 DFD original and 100 DFD fake videos, all at c23 |
| 8-17 | Back up the videos to Google Drive, restore them, and check the GPU |
| 18-21 | Install `facenet-pytorch`, download the split files, extract 10 face crops per video with MTCNN (224 x 224, 1.3 margin) and write `faces_manifest.csv` |
| 22-30 | Visual checks of the crops, backup of the crops, and checks of the fake-to-real video mapping |
| 31-32 | CLIP ViT-L/14 features for all crops (`feats_c23.npy`) |
| 33 | Paired vs unpaired training over 5 seeds and evaluation at c23 |
| 34 | Identity leakage audit (all values are 0) |
| 35-36 | Re-encode the test videos with ffmpeg (libx264, CRF 30 and 40, preset veryfast, no audio) and crop the same frames with the same boxes |
| 37 | Features and evaluation at all three compression levels |
| 38 | Bootstrap intervals and the figure |

Settings: logistic regression with C = 1.0 and at most 2,000 iterations, no tuning, random seeds 0 to 4, first 40 real and 40 fake DFD videos (sorted by filename) for the compression experiment. The validation split is not used.

## Limitations

Frozen features and a linear classifier instead of fine-tuning, small data, one manipulation method, test-time compression applied on top of c23, and the first videos in the download order rather than random samples. See Section 6 of the paper.
