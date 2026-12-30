# DynamicMeshRecovery
Official Github repository for <b>Dynamic Mesh Recovery from Partial Point Cloud Sequence (ICCV 2023)</b> [[Paper]](https://openaccess.thecvf.com/content/ICCV2023/html/Jang_Dynamic_Mesh_Recovery_from_Partial_Point_Cloud_Sequence_ICCV_2023_paper.html) [[Video]](https://youtu.be/OgineYrkgRE?si=FK1sf5wmjFWmX90o)

<p align="center"><img src="assets/method_new.png" width="600"/></p>


## Installation
We use Anaconda3 for environment setup (Python 3.8, PyTorch 1.11, CUDA 11.3). All commands below are run from the repository root.
```
./installation/setup_env.sh
conda activate dmr
```
The SMPL layer comes from [human_body_prior](https://github.com/nghorbani/human_body_prior), which has its own [license](https://github.com/nghorbani/human_body_prior/blob/4c246d8a83ce16d3cff9c79dcf04d81fa440a6bc/LICENSE) (non-commercial research only, no redistribution). Please read it and install the package yourself. Use this version, since newer ones need a newer PyTorch.
```
pip install --no-deps git+https://github.com/nghorbani/human_body_prior@4c246d8a83ce16d3cff9c79dcf04d81fa440a6bc
```

## Dataset Preparation
The datasets and body models have their own licenses, so please download them from the official websites. We assume the following structure:
```
data/models/                 body models
raw_data/amass/              AMASS, <dataset>/<subject>/<motion>.npz
raw_data/InterHand2.6M/      annotations/{train,val,test}/InterHand2.6M_*_MANO_NeuralAnnot.json
raw_data/HanCo/              rgb/, calib/
raw_data/contra-hand/        clone of the HanCo authors' repository
raw_data/BerkeleyMHAD/       Calibration/, Kinect/, Mocap/
```

### Body models
- [SMPL](https://smpl.is.tue.mpg.de/): download `version 1.1.0 for Python 2.7 (female/male/neutral, 300 shape PCs)` and copy the three models.
- [MANO](https://mano.is.tue.mpg.de/): download `Models & Code` and copy both hands.
```
mkdir -p data/models
cp SMPL_python_v.1.1.0/smpl/models/basicmodel_*_lbs_10_207_0_v1.1.0.pkl data/models/
cp mano_v1_2/models/MANO_{RIGHT,LEFT}.pkl data/models/
```
The SMPL models are converted to `.npz` files in the same folder when they are first used.

### Human
**Full point clouds (step 1).** Download the `SMPL+H G` files of [AMASS](https://amass.is.tue.mpg.de/index.html) and extract them into `raw_data/amass`. We used every dataset except CNRS and WEIZMANN. MOYO was added to AMASS later and is not part of the paper either. CMU becomes the test split.
```
python data/preprocess_full_human.py --amass_dir raw_data/amass --out_dir data/human
```

**Partial point clouds (step 2).**
```
python data/preprocess_partial_human.py --amass_dir raw_data/amass --out_dir data/human_partial
```
> **Note.** This script is a re-implementation with Open3D, not the code used for the paper. For the paper we rendered CMU motions with [SURREAL](https://github.com/gulvarol/surreal) and converted the depth maps to point clouds following [VoteHMR](https://github.com/hanabi7/VoteHMR). We cannot redistribute our modified copy of SURREAL. The script uses the same clip lengths, strides, camera and number of points, but the motions, body shapes and split are not identical, so expect numbers different from the paper.

To use the original pipeline instead, run SURREAL with `stepsize = 12` and `clipsize = 50` in its `config`, one pass for each of the strides 50, 30 and 70, and depth and segmentation as output. Skip the sequences whose name starts with `ung` and clips shorter than 40 frames, and sample 5,000 points per frame from the depth map. The points then have to be moved back to the coordinate frame of the SMPL parameters. We used 2,759 clips, 200 of them for testing.

**Real scans (test only).** Download the calibration, Kinect and mocap data of [Berkeley MHAD](https://tele-immersion.citris-uc.org/berkeley_mhad). It has no SMPL annotation, so only the point clouds and joints are meaningful.
```
python data/preprocess_mhad.py --mhad_dir raw_data/BerkeleyMHAD --out_dir data/human_mhad_partial
```

### Hand
**Full point clouds (step 1).** Download the MANO annotations (NeuralAnnot) of [InterHand2.6M](https://mks0601.github.io/InterHand2.6M/), and the RGB images and calibration of [HanCo](https://lmb.informatik.uni-freiburg.de/resources/datasets/HanCo.en.html). The MANO parameters of HanCo are predicted by the [network of its authors](https://github.com/lmb-freiburg/contra-hand):
```
git clone https://github.com/lmb-freiburg/contra-hand raw_data/contra-hand
cd raw_data/contra-hand
curl https://lmb.informatik.uni-freiburg.de/data/HanCo/contra-hand-ckpt.zip -o contra-hand-ckpt.zip && unzip contra-hand-ckpt.zip
cp ../../data/models/MANO_RIGHT.pkl mano_models/
cd ../..

python data/preprocess_full_hand.py interhand --interhand_dir raw_data/InterHand2.6M/annotations
python data/preprocess_full_hand.py hanco --hanco_dir raw_data/HanCo --contra_hand_dir raw_data/contra-hand
```
**Partial point clouds (step 2).** The hand test split is rendered from five fixed cameras (`data/hand_views`).
```
python data/preprocess_partial_hand.py --hand_dir data/hand --out_dir data/hand_partial
```

### File format
Files are stored as `data/<dataset>/{train,test}/<name>/<subject>/*.npz`. To train on your own data, name the folder `human*` or `hand*`, ending with `partial` if it has partial point clouds. An example is given [here](./data/human_partial_example.npz).
```
*.npz
├── body_pose [T, P]
├── body_shape [T, B]  <== [1, B] expanded
├── joints [T, J, 3]
├── points [T, N, 3]
├── partial_points [T, N', 3]   (partial datasets only)
└── trans [T, 3]
```

## Training
Batch sizes are set for 24GB VRAM GPUs. The number of epochs and the learning rate schedule of the paper are used unless `--nepoch`, `--firstdecay` and `--seconddecay` are given. Checkpoints are saved in `output/<model>/<dataset>/<exp_name>/lightning_logs/version_*/checkpoints`.
### 1. Train kinematic prior from full point cloud sequence
`[DATASET_NAME]` is `human` or `hand`.
```
python train.py --dataset [DATASET_NAME] --nbatch 32 --Ttot 40 --inputpc_size 1024 --pretrained_mode 0 --br_initial 0.4 --num_workers [NUM_WORKERS] --exp_name [EXPERIMENT_NAME]
```
### 2. Train to recover full mesh from partial point cloud sequence
`[DATASET_NAME]` is `human_partial` or `hand_partial`. Set <i>pretrained_pth</i> as the checkpoint saved in step 1. Add `--noise_sigma 0.01` for the hand.
```
python train.py --dataset [DATASET_NAME] --nbatch 24 --Ttot 40 --inputpc_size 1024 --pretrained_mode 1 --lrate 1e-4 --br_initial 0.4 --pretrained_pth [PRETRAINED_PRIOR_PTH] --exp_name [EXPERIMENT_NAME]
```
## Pretrained Checkpoints
The human and hand models are available on [Hugging Face](https://huggingface.co/Hojun0208/DynamicMeshRecovery). They contain the networks of both steps, so they can be used for evaluation and also as <i>pretrained_pth</i> of step 2. The body models are not included.
```
pip install huggingface_hub
huggingface-cli download Hojun0208/DynamicMeshRecovery dmr_human.ckpt dmr_hand.ckpt --local-dir checkpoints
```
## Evaluation
Set <i>pretrained_pth</i> as the checkpoint saved in step 2, or as `checkpoints/dmr_human.ckpt` for `human_partial` and `checkpoints/dmr_hand.ckpt` for `hand_partial`. The errors on the test split are printed. `joint_error` is the mean joint distance (m, or 0.1 m for the hand, whose data is scaled by 10) and `rotation_error` is the mean joint rotation error (rad). A few results are also rendered as GIFs, which takes a few minutes; lower `--log_gif_num` to speed it up.
```
python train.py --dataset [DATASET_NAME] --nbatch 32 --Ttot 40 --inputpc_size 1024 --pretrained_mode 2 --random_crop 0 --pretrained_pth [PRETRAINED_FOLLOWER_PTH] --exp_name [EXPERIMENT_NAME]
```

## Third-party code
`src/dataset/manopth` is a modified copy of [manopth](https://github.com/hassony2/manopth) (GPL-3.0, see its [LICENSE](./src/dataset/manopth/LICENSE)). The licenses of the other code we adapted are listed in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

## Bibtex
```bibtex
@InProceedings{Jang_2023_ICCV,
    author    = {Jang, Hojun and Kim, Minkwan and Bae, Jinseok and Kim, Young Min},
    title     = {Dynamic Mesh Recovery from Partial Point Cloud Sequence},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2023},
    pages     = {15074-15084}
}
```