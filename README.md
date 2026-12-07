# Game Item Image Classification: VGG16 vs GoogLeNet vs ResNet50

Trains three CNN architectures from scratch in PyTorch to classify CS:GO weapon images into 33 weapon types, and compares how well each one trains under the same settings. Coursework for COMP 456 at Athabasca University; the [course report](456Report.docx) is included.

## Dataset

| Split | Classes | Images | Per class |
| --- | ---: | ---: | ---: |
| [Train](Train/) | 33 | 827 | 9 – 36 |
| [Test](Test/) | 33 | 66 | 2 |

Images are 512 × 384 PNG renders of in-game weapon skins, one folder per weapon type (`Train/<class>/`, `Test/<class>/`), and are resized to 224 × 224 and ImageNet-normalised before training. The images are game assets owned by Valve and are included only so the experiment can be reproduced.

## Method

- Models: [VGG16](vgg16.py), [GoogLeNet](googlenet.py) and [ResNet50](resnet50.py), each implemented in this repository and trained from random initialisation.
- Training ([main.py](main.py)): SGD (learning rate 0.001, momentum 0.9), batch size 16, up to 30 epochs; after a 5-epoch warm-up, training stops when test accuracy has not improved by 0.001 for 5 epochs.
- Evaluation: train and test accuracy per epoch, plus confusion matrices for the best model.

## Results

ResNet50 learned the task, reaching 100% accuracy on the 66 test images, while VGG16 and GoogLeNet stayed near chance (about 3% for 33 classes) under the same optimiser settings. The residual connections are the most likely reason ResNet50 trained where the two plain deep networks did not.

| Training curves | Test confusion matrix (ResNet50) |
| --- | --- |
| ![Train and test accuracy](TrainTestCurve.png) | ![Test confusion matrix](TestConfusionMatrix.png) |

More figures: [training process](TrainingProcess.png), [train confusion matrix](TrainConfusionMatrix.png).

## Limitations

- **No independent holdout.** Early stopping and the choice of best model both use the test set, so the 100% figure is an optimistic estimate rather than a measure of generalisation. A separate validation split is the fix.
- **Small, clean test set.** 66 images, 2 per class, all clean renders rather than gameplay footage.
- **Report vs code.** The report describes ImageNet-pretrained models, 34 classes, a balanced dataset, data augmentation and gameplay screenshots. The code and data here train from scratch on 33 classes of item renders, with 9 to 36 training images per class and no augmentation. This README follows the code.

## Running it

```bash
pip install torch torchvision matplotlib pandas seaborn scikit-learn
python main.py
```

Run from this folder so `./Train` and `./Test` resolve. A GPU is strongly recommended.
