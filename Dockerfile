FROM python:3.11-slim

WORKDIR /submission

RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu126 \
        torch==2.13.0+cu126 \
        torchvision==0.28.0+cu126 \
        xformers==0.0.35

COPY requirements.txt /submission/requirements.txt
RUN pip install --no-cache-dir \
        -r /submission/requirements.txt

COPY model.py /submission/model.py
COPY data_loading.py /submission/data_loading.py
COPY image_transforms.py /submission/image_transforms.py
COPY feature_normalization.py /submission/feature_normalization.py
COPY utils.py /submission/utils.py

COPY submission_assets/dinos/ /submission/submission_assets/dinos/

# To submit a different method, change these two lines to that method's
# submission_<method>.py and its checkpoint filename (see README.md):
#   resnet18 -> submission_resnet18.py  / models/resnet18.pt
#   adabn    -> submission_adabn.py     / models/resnet18_adabn_tent.pt
#   tent     -> submission_tent.py      / models/resnet18_adabn_tent.pt
#   coral    -> submission_coral.py     / models/resnet18_coral.pt
#   dann     -> submission_dann.py      / models/resnet18_dann.pt
#   ttt-mae  -> submission_mae_ttt.py   / models/mae_ttt.pt
# Select the ViT-B16 logistic regression submission with
# --build-arg SUBMISSION_FILE=submission_dinov2_linear.py.
COPY submissions/submission_dinov2_linear.py /submission/submission.py
COPY models/DeepCellMorpho/pre_trained_DINOv2_ViT_B16.pth /submission/models/pre_trained_DINOv2_ViT_B16.pth

COPY artifacts/dinov2_vitb16_train_features/train_features.npy /submission/training_data/train_features.npy
COPY artifacts/dinov2_vitb16_train_features/train_labels.npy /submission/training_data/train_labels.npy
COPY artifacts/dinov2_vitb16_train_features/train_data_metadata.npz /submission/training_data/train_data_metadata.npz

