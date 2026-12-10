# Dogs vs Cats CNN Classifier
This repository was prepared as part of the Akbank Deep Learning Bootcamp. It uses the Kaggle Dogs vs Cats competition data to classify images of cats and dogs with two deep learning models: a CNN trained from scratch and a MobileNetV2 trained with transfer learning.

# Results
Validation set: 5,000 images (20% of the 25,000 labeled images).

| Model | Accuracy | F1 (macro) | AUC |
|---|---|---|---|
| First version CNN | 77.80% | 0.7775 | – |
| **CNN (5 blocks, from scratch)** | **96.88%** | 0.9688 | 0.9961 |
| **MobileNetV2 (transfer learning)** | **98.98%** | 0.9898 | 0.9995 |

CNN confusion matrix: 2,444 of 2,500 cats and 2,400 of 2,500 dogs were classified correctly.

# Notebook Walkthrough
1. **Setup and data:** The competition's `train.zip` (25,000 labeled) and `test1.zip` (12,500 unlabeled) files are extracted. If 2 GPUs are available, both are used with `MirroredStrategy`.
2. **Data pipeline:** With `tf.data`, images are resized to 224×224 and cached. Augmentation (flip, rotation, zoom) is applied in batches on the GPU.
3. **CNN, layer by layer:** 5 blocks; each block has 2× (Conv 3×3 → BatchNorm → ReLU) followed by MaxPooling. The number of filters grows 32 → 64 → 128 → 256 → 256. Then GlobalAveragePooling → Dropout → Dense(256) → Dropout → Dense(1, sigmoid). About 2.4 million parameters in total.
4. **Training:** Adam (learning rate 5e-4, gradient clipping), label smoothing, L2 regularization. EarlyStopping, ReduceLROnPlateau and the best-model checkpoint all monitor `val_loss`; the best weights are restored after training.
5. **Training curves:** Loss and accuracy plots.
6. **Evaluation:** Accuracy, precision, recall, F1, AUC and the confusion matrix.
7. **Grad-CAM:** Shows which parts of the image the model looks at when deciding, with one correctly and one incorrectly classified example.
8. **Transfer learning:** A small classifier is added on top of a frozen MobileNetV2 pretrained on ImageNet.
9. **Comparison:** The metrics of both models side by side.

# Improvements Over the First Version
- **Bug fixes:** Grad-CAM now uses the score of the predicted class, and the heatmap is resized to the image size. MobileNetV2 receives inputs in its expected [-1, 1] range. Training, the checkpoint and the reported metrics all use the same (best `val_loss`) model. The cache stores uint8 images (a quarter of the space of float32).
- **Bigger CNN:** 5 blocks with BatchNorm. Accuracy went from 77.8% to 96.9%.
- **Speed:** Cached `tf.data` pipeline, batched augmentation and training on 2 GPUs.
- **Stability:** Training runs in float32 (half precision produced `NaN` losses). Gradient clipping and `TerminateOnNaN` add extra safety.
- **Transfer learning:** MobileNetV2 was added to reach close to 99% accuracy on the same data.
- **Simplification:** The KerasTuner hyperparameter search, which was slow and gave unstable results, was removed. The explanations were rewritten in plain language.

# How to Run
Run the notebook on Kaggle with **GPU T4 x2** and internet enabled, with the Dogs vs Cats competition data attached (you need to accept the competition rules). Full training takes about 70 minutes. To try the code quickly, set `QUICK_RUN = True` in the first cell.

# Future Work
- Unfreeze the top layers of MobileNetV2 and fine-tune them with a low learning rate.
- Try stronger backbones such as EfficientNet or ConvNeXt.
- Serve the model through a web interface with Streamlit or Gradio.

# Links
Kaggle notebook: https://www.kaggle.com/code/erayognzdemir/dogs-vs-cats-improved
