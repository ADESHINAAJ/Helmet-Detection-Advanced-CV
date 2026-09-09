# Helmet Detection — Advanced Computer Vision (YOLOv5 + ResNet50)

> **Context:** Second pass at the SafeGuard Corp helmet-compliance problem, this time as an **Advanced Computer Vision** two-stage pipeline rather than a single-model classifier. The [first version](https://github.com/ADESHINAAJ/helmet-detection-cnn) framed helmet detection as a single-stage image classification problem (VGG-16 transfer learning + augmentation on 631 face-crop images). This version reframes it as **object detection followed by classification** — locate the person in the frame with a general-purpose detector, crop to them, and then classify the crop as *with helmet* or *without helmet*. That is a much more realistic model of how a real safety-monitoring system would work in the field: a CCTV frame is a full scene, not a pre-cropped face, so any deployable system has to *find the worker first*. Along the way the study surfaces a genuinely interesting data problem — the "without helmet" images in this dataset are already face crops, which confounds the label with the image domain — and the notebook is explicit about the implication for real-world deployment. I use this project any time the conversation involves two-stage vision pipelines, pretrained detectors, transfer learning, or being honest about dataset-conditioned artefacts.

---

## The problem

SafeGuard Corp operates hazardous workplaces (construction sites, industrial plants) where head injuries from falling objects are a leading cause of fatalities. Helmet compliance is enforced by manual observation, which is inconsistent at scale. They want a computer-vision system that, given a CCTV frame, can find each worker, decide whether that worker is wearing a helmet, and flag violations. The task therefore has two stages: **object detection** (find the person) followed by **binary image classification** (helmet / no-helmet on the crop).

The dataset for the study is **640 labelled images**, 320 per class, split into training (271 with helmet, 280 without) and validation (40 with helmet, 49 without). Small dataset, so generalisation — not raw ceiling accuracy — is the real challenge.

---

## What I built

An advanced two-stage computer-vision pipeline:

- **Stage 1 — Person detection with YOLOv5s.** COCO-pretrained YOLOv5s (7.2M parameters, ~140 FPS on GPU) is loaded from `torch.hub` and run on every input image. A confidence threshold of 0.60 filters weak detections; a helper (`crop_person_images`) crops each detected person and passes the crop downstream. The 224×224 crop is the standardised input contract for Stage 2.
- **Stage 2 — Binary classification with ResNet50 (ImageNet-pretrained).** ResNet50's feature vector is fed into three head variants: (1) a bare sigmoid head on top of the frozen feature vector, (2) a small MLP head (Dense 128 ReLU → sigmoid) trained on top of the same features, and (3) the MLP head with light data augmentation (rotation, flip, zoom, brightness).
- **Programmatic best-model selection on validation F1.** The three model variants are compared on validation F1; the winner (Model 3 — MLP head with data augmentation) is chosen by `idxmax`, then evaluated on the held-out test set.
- **An honest dataset-quality investigation.** Running Stage 1 across the full "without helmet" folder revealed that **0 of 280 training thumbnails yielded a person detection at the 0.60 confidence threshold** — because those images are already face crops. The notebook treats this as a first-class finding, not a footnote, because it has direct consequences for what a real deployment would look like.

---

## Technical choices (and why)

- **Two-stage pipeline (detect → classify) rather than a single end-to-end classifier.** A single-stage classifier is only useful if the input is already a person crop. In real CCTV a frame is a scene; the classifier has to be *placed after* a detector or it has no useful input. Building the two-stage pipeline explicitly matches the deployment scenario.
- **YOLOv5s (COCO-pretrained), not a fine-tuned detector.** The dataset has no bounding-box annotations, so fine-tuning a detector is off the table. COCO's `person` class is exactly what we want to localise; using YOLOv5 out of the box gives a strong baseline with no annotation cost.
- **Confidence threshold at 0.60.** High enough to eliminate false-positive detections (background text mistaken for a person, for example), low enough to keep the well-lit workplace shots. The choice is documented in the notebook rather than hidden in defaults.
- **ResNet50 for the classification backbone, not a from-scratch CNN.** With only ~550 training images per class, training a CNN from scratch would overfit before it converged. ResNet50's ImageNet features are close enough to workplace imagery to transfer well, and 224×224 is its native input size.
- **Three head variants (bare sigmoid, MLP, MLP + augmentation), not just one.** The value of a bake-off is that it isolates *which* choice moved the number. Bare sigmoid vs MLP head measures the value of a small non-linear head; MLP vs MLP+augmentation measures whether augmentation is worth it. Augmentation was.
- **Programmatic best-model selection on validation F1.** The winner is picked by `idxmax` on the validation-F1 column, then reported on the test set — the selection process never sees test data.
- **Honest reporting of the "0 of 280 person detections in the without-helmet folder" finding.** This is a real dataset-quality issue and it is spelled out in the notebook, not glossed over. In a shipped deployment the "without helmet" training data would have to be re-collected from real workplace scenes, not from face-crop thumbnails, or the model's real-world performance will not match the validation number.

---

## The outcome

The winning model — **Model 3: ResNet50 features + MLP head + data augmentation** — delivered on validation:

- **Accuracy:** 98.46%
- **Recall:** 100.00% (every actual helmet-wearing worker caught)
- **Precision:** 96.15%
- **F1 Score:** 98.04%

For a compliance / safety use-case, **recall on the "with helmet" class is the load-bearing metric** — you cannot miss a compliant worker and mistakenly flag them as a violation, because that erodes trust in the system fast. Getting recall to 100% at 96% precision is exactly the trade-off a safety product needs.

The other honest number: the "without helmet" folder is largely face crops, which the person-detector cannot localise (0/280 person boxes at the 0.60 threshold). The reported metrics are therefore on the classification stage *given* a valid crop; the end-to-end system would need retraining on real workplace scenes for the "without helmet" class before deployment.

---

## What failed or what I tried

- **YOLOv5 on the "without helmet" images.** The person detector returns *nothing* on 280 of 280 training thumbnails from that folder at the 0.60 confidence threshold, because there is no body, no pose and almost no context in a face crop for a detector trained on whole scenes to lock onto. This is a genuine dataset-shape problem, not a threshold problem — lowering the threshold produces false positives on backgrounds rather than more real detections. Reported explicitly.
- **Bare sigmoid head on ResNet50 features.** Trained without a hidden layer, this variant hit the ceiling quickly but was more brittle across epochs — big val-loss spikes when it overfit. Adding the MLP head with a 128-neuron hidden layer stabilised training.
- **Training without augmentation.** Model 2 (MLP head, no augmentation) hit high validation accuracy at some epochs but oscillated wildly (val_loss swinging between 0.1 and 25). Adding light augmentation (Model 3) produced consistent val_loss curves and the winning result.
- **Model 1 (bare sigmoid) at later epochs.** Reached 100% training accuracy but validation accuracy collapsed to 61–68% in the final epochs — textbook overfitting once the model exhausted signal in the small training set. Early stopping would have caught it in production.
- **A single end-to-end classifier without the detection stage.** Trained as a comparison exercise and rejected as a deployment candidate for the reason above — a real CCTV frame is not a face crop.

---

## Production and scale thinking

- **Deployment architecture.** Two-stage inference. Stage 1 (YOLOv5s) runs on every incoming CCTV frame at whatever rate the camera streams. Each detected person crop is passed to Stage 2 (ResNet50 + MLP head), which decides helmet / no-helmet. Alerts are emitted only on high-confidence *no-helmet* classifications from a valid person crop.
- **Where the training data needs to change before deployment.** The "without helmet" class in the training dataset is composed of face crops, so the detector cannot see it. Before shipping, the training data must be re-collected from real workplace scenes with people who are not wearing helmets, so that the detector-classifier pipeline is trained end-to-end on the same input distribution it will see in production.
- **Latency and hardware.** YOLOv5s runs ~140 FPS on a T4 GPU. On CPU the ONNX-exported variant of the same model is a reasonable target for edge deployment on cameras with a small on-device accelerator; ResNet50 classification of a 224×224 crop is comfortably under 100 ms on CPU.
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

Requirements pinned in `requirements.txt`. YOLOv5s downloads on first run via `torch.hub`; ResNet50 downloads on first run via `tf.keras.applications`. Point the notebook at a `HelmetDetectionDataset/` folder containing `Training/` and `Validation/` subfolders (each with `WithHelmet/` and `WithoutHelmet/` subfolders) and run top to bottom.

---

## Links

- **GitHub:** https://github.com/ADESHINAAJ/helmet-detection-advanced-cv
- **Companion project (VGG-16 single-stage version):** https://github.com/ADESHINAAJ/helmet-detection-cnn

---

## Interview one-liner

> "I built a two-stage computer-vision pipeline for helmet compliance — YOLOv5s (COCO-pretrained) locates workers in a scene, then a ResNet50 + MLP head with data augmentation classifies each crop as helmet / no-helmet. On the validation set the winning model hit 98.4% accuracy, 100% recall, and 98% F1 — with recall the load-bearing metric because a compliance product cannot mis-flag a compliant worker. The most interesting finding of the study was actually a data one: the training dataset's 'without helmet' images are pre-cropped faces, so the detector can't see them, and the notebook is explicit about what a real deployment would have to re-collect before shipping."
