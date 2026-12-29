# Helmet Detection — Advanced Computer Vision (YOLOv5 + ResNet50)

> **Context:** Second pass at the SafeGuard Corp helmet-compliance problem, this time as an **Advanced Computer Vision** two-stage pipeline rather than a single-model classifier. The [first version](https://github.com/ADESHINAAJ/helmet-detection-cnn) framed helmet detection as a single-stage image classification problem (VGG-16 transfer learning + augmentation on 631 face-crop images). This version reframes it as **object detection followed by classification** — locate the person in the frame with a general-purpose detector, crop to them, and then classify the crop as *with helmet* or *without helmet*. That is a much more realistic model of how a real safety-monitoring system would work in the field: a CCTV frame is a full scene, not a pre-cropped face, so any deployable system has to *find the worker first*. Along the way the study surfaces a genuinely interesting data problem — the "without helmet" images in this dataset are already face crops, which confounds the label with the image domain — and the notebook is explicit about the implication for real-world deployment. I use this project any time the conversation involves two-stage vision pipelines, pretrained detectors, transfer learning, or being honest about dataset-conditioned artefacts.

---

## The problem

SafeGuard Corp operates hazardous workplaces (construction sites, industrial plants) where head injuries from falling objects are a leading cause of fatalities. Helmet compliance is enforced by manual observation, which is inconsistent at scale. They want a computer-vision system that, given a CCTV frame, can find each worker, decide whether that worker is wearing a helmet, and flag violations. The task therefore has two stages: **object detection** (find the person) followed by **binary image classification** (helmet / no-helmet on the crop).

The dataset holds **631 labelled images** (311 with a helmet, 320 without), not the 640 quoted in the brief: 551 for training (271 with, 280 without) and 80 for validation (40 with, 40 without). After the detection stage, 446 crops are used for training, 65 for validation and 50 for testing. The dataset is small, so generalisation — not raw ceiling accuracy — is the real challenge.

---

## What I built

An advanced two-stage computer-vision pipeline:

- **Stage 1 — Person detection with YOLOv5s.** COCO-pretrained YOLOv5s (7.2M parameters, ~140 FPS on GPU) is loaded from `torch.hub` and run on every input image. A confidence threshold of 0.60 filters weak detections; a helper (`crop_person_images`) crops each detected person and passes the crop downstream. The 224×224 crop is the standardised input contract for Stage 2.
- **Stage 2 — Binary classification with ResNet50 (ImageNet-pretrained, last 10 layers trainable).** Four variants: (1) a sigmoid output directly on the pooled features, (2) a small MLP head (128 → 64 → sigmoid), (3) the MLP head with dropout, a lower learning rate and data augmentation (rotation, shift, shear, zoom), and (4) the same as (3) with SGD and a smaller batch.
- **Programmatic best-model selection on validation F1.** The four model variants are compared on validation F1; the winner (Model 3 — MLP head, dropout and augmentation) is chosen by `idxmax`, then evaluated on the held-out test set.
- **An honest dataset-quality investigation.** Running Stage 1 across the full "without helmet" folder revealed that **0 of 280 training thumbnails yielded a person detection at the 0.60 confidence threshold** — because those images are already face crops. The notebook treats this as a first-class finding, not a footnote, because it has direct consequences for what a real deployment would look like.

---

## Technical choices (and why)

- **Two-stage pipeline (detect → classify) rather than a single end-to-end classifier.** A single-stage classifier is only useful if the input is already a person crop. In real CCTV a frame is a scene; the classifier has to be *placed after* a detector or it has no useful input. Building the two-stage pipeline explicitly matches the deployment scenario.
- **YOLOv5s (COCO-pretrained), not a fine-tuned detector.** The dataset has no bounding-box annotations, so fine-tuning a detector is off the table. COCO's `person` class is exactly what we want to localise; using YOLOv5 out of the box gives a strong baseline with no annotation cost.
- **Confidence threshold at 0.60.** High enough to eliminate false-positive detections (background text mistaken for a person, for example), low enough to keep the well-lit workplace shots. The choice is documented in the notebook rather than hidden in defaults.
- **ResNet50 for the classification backbone, not a from-scratch CNN.** With only about 550 training images in total, training a CNN from scratch would overfit before it converged. ResNet50's ImageNet features are close enough to workplace imagery to transfer well, and 224×224 is its native input size.
- **Four variants, not just one.** Model 1 against Model 2 measures the value of a small non-linear head. Model 3 adds dropout, augmentation and a lower learning rate together, so it shows that the combination works, not which part did.
- **Programmatic best-model selection on validation F1.** The winner is picked by `idxmax` on the validation-F1 column, then reported on the test set — the selection process never sees test data.
- **Honest reporting of the "0 of 280 person detections in the without-helmet folder" finding.** This is a real dataset-quality issue and it is spelled out in the notebook, not glossed over. In a shipped deployment the "without helmet" training data would have to be re-collected from real workplace scenes, not from face-crop thumbnails, or the model's real-world performance will not match the validation number.

---

## The outcome

The winning model — **Model 3: ResNet50 features + MLP head + data augmentation** — delivered on validation:

- **Accuracy:** 98.46%
- **Recall:** 100.00% (every actual helmet-wearing worker caught)
- **Precision:** 96.15%
- **F1 Score:** 98.04%

On the held-out test set (50 crops, taken from the same pool as the training data): **98.0% accuracy, F1 0.977**, with all 28 no-helmet crops caught and 1 of 22 helmeted workers wrongly flagged.

For safety, **the error that matters most is a worker without a helmet being passed as compliant**. On validation that happened once in 40 images (the 96% precision figure), and on the test set it did not happen. Flagging a compliant worker by mistake is only a nuisance alert.

**The main caveat:** "with helmet" images are crops from full work scenes, while "without helmet" images are ready-made face thumbnails. The model may be separating the two kinds of image rather than helmets from bare heads, so these scores say little about performance on a real camera.

The other honest number: the "without helmet" folder is largely face crops, which the person-detector cannot localise (0/280 person boxes at the 0.60 threshold). The reported metrics are therefore on the classification stage *given* a valid crop; the end-to-end system would need retraining on real workplace scenes for the "without helmet" class before deployment.

---

## What failed or what I tried

- **YOLOv5 on the "without helmet" images.** The person detector returns *nothing* on 280 of 280 training thumbnails from that folder at the 0.60 confidence threshold, because there is no body, no pose and almost no context in a face crop for a detector trained on whole scenes to lock onto. The "with helmet" folder loses images too: 70 of 271 training images and 15 of 40 validation images produced no detection.
- **Models 1 and 2 collapsed.** Without dropout or augmentation, both reached 98–100% training accuracy but swung wildly on validation. At the final epoch Model 1 found only 16% of helmets and Model 2 only 12% (F1 0.28 and 0.21).
- **Model 4 (SGD, batch size 16).** A close second on validation: 96.9% accuracy and F1 0.96, against 98.5% and 0.98 for Model 3. On 65 images that gap is a single prediction.
- **No early stopping.** Every model is scored at its last epoch, and validation accuracy moved sharply between epochs. Saving the best checkpoint and repeating over several seeds would give a more reliable comparison.
- **Preprocessing mismatch.** Inputs are scaled to [0, 1], but ResNet50's ImageNet weights expect channel-wise mean subtraction. Using `resnet50.preprocess_input` is the first thing to change.

---

## Production and scale thinking

- **Deployment architecture.** Two-stage inference. Stage 1 (YOLOv5s) runs on every incoming CCTV frame at whatever rate the camera streams. Each detected person crop is passed to Stage 2 (ResNet50 + MLP head), which decides helmet / no-helmet. Alerts are emitted only on high-confidence *no-helmet* classifications from a valid person crop.
- **Where the training data needs to change before deployment.** The "without helmet" class in the training dataset is composed of face crops, so the detector cannot see it. Before shipping, the training data must be re-collected from real workplace scenes with people who are not wearing helmets, so that the detector-classifier pipeline is trained end-to-end on the same input distribution it will see in production.
- **Latency and hardware.** YOLOv5s runs ~140 FPS on a T4 GPU. On CPU the ONNX-exported variant of the same model is a reasonable target for edge deployment on cameras with a small on-device accelerator; CPU latency for the ResNet50 stage was not measured and needs testing on the target hardware.
- **Confidence threshold tuning as a business lever.** The 0.60 detection threshold and the 0.5 classification threshold are both operating-point choices. In a compliance product, missing a violation costs more than a false alarm (which is easy for a supervisor to dismiss), so both thresholds would be tuned toward higher sensitivity in production, with the false-positive rate managed by requiring N consecutive frames of "no-helmet" before an alert fires.
- **Monitoring.** Track the person-detection *rate* (fraction of frames producing at least one person box) alongside the classifier outputs. A sudden drop in detection rate is a camera-quality or camera-angle drift, not a compliance drop, and would otherwise show up as a mysterious improvement in "compliance".
- **Retraining cadence.** Monthly on accumulated corrections. False positives (workers flagged as no-helmet when they are wearing one) and false negatives (missed no-helmet workers) are the two feedback channels; both feed straight into the next training set.

---

## Repository structure

```
helmet-detection-advanced-cv/
├── README.md                             (this file)
├── notebooks/
│   ├── Helmet_Detection_FullCode.ipynb   # End-to-end pipeline
│   └── Helmet_Detection_FullCode.html    # Rendered HTML export
├── requirements.txt
└── .gitignore
```

---

## Reproducing

Minimum versions are listed in `requirements.txt`. YOLOv5s downloads on first run via `torch.hub`; ResNet50 downloads on first run via `tf.keras.applications`. Point the notebook at a `HelmetDetectionDataset/` folder containing `Training/` and `Validation/` subfolders (each with `WorkersWithHelmet/` and `WorkersWithoutHelmet/` subfolders) and run top to bottom.

---

## Links

- **GitHub:** https://github.com/ADESHINAAJ/helmet-detection-advanced-cv
- **Companion project (VGG-16 single-stage version):** https://github.com/ADESHINAAJ/helmet-detection-cnn

---

## Interview one-liner

> "I built a two-stage computer-vision pipeline for helmet compliance — YOLOv5s (COCO-pretrained) locates workers in a scene, then a ResNet50 + MLP head with data augmentation classifies each crop as helmet / no-helmet. On the validation set the winning model hit 98.5% accuracy, 100% recall, and 98% F1 — on just 65 images, so I treat the number with caution. The most interesting finding of the study was actually a data one: the training dataset's 'without helmet' images are pre-cropped faces, so the detector can't see them, and the notebook is explicit about what a real deployment would have to re-collect before shipping."
