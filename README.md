## FastViT-based Photo Culling Prototype

This project explores an on-device photo quality classifier for AI-assisted photo culling. Instead of relying only on handcrafted blur metrics such as Laplacian variance, the system fine-tunes a FastViT-T8 backbone to classify photos as sharp or blurry, then applies threshold-based decision logic to produce practical culling outputs: **KEEP**, **REJECT**, and **REVIEW**.

### Model

FastViT-T8 was fine-tuned on a sharp/blurry image dataset. The blurry class combines both defocused-blurred and motion-blurred images.

Classes:

* `sharp`
* `blurry`

The initial model was evaluated as a standard binary classifier.

Initial test result:

* Accuracy: **91.43%**
* Blurry recall: **87%**
* Sharp recall: **100%**

The model successfully learned blur-related visual signals, but error analysis showed that some blurry images were still classified as sharp. This motivated a more conservative thresholding strategy and a three-way decision system.

### Threshold Tuning

For photo culling, false sharp predictions are more costly than false blurry predictions, because blurry images should not be confidently placed into the keep set. Therefore, the final workflow uses a conservative sharp threshold.

Best current configuration:

* Model: **FastViT-T8**
* Sharp threshold: **0.85**

Held-out test result with threshold 0.85:

* Test accuracy: **94%**
* Blurry recall: **99%**
* False sharp predictions: **1 / 70 blurry images**

This threshold is suitable for a photo culling workflow where blurry images should be filtered out aggressively, while uncertain cases can be sent to human review.

### Three-way Culling Decision

The classifier output is converted into three practical decisions:

* **KEEP**: high confidence sharp image
* **REJECT**: likely blurry image
* **REVIEW**: uncertain or borderline image

Current decision logic:

```python
if sharp_prob >= 0.85:
    decision = "KEEP"
elif sharp_prob <= 0.40:
    decision = "REJECT"
else:
    decision = "REVIEW"
```

### Batch Culling Results

The prototype was also tested as a batch photo culling tool. It scans an input folder, predicts each image, saves a CSV report, and copies images into separate `KEEP`, `REJECT`, and `REVIEW` folders.

Batch evaluation results:

| Input Folder             | Total Images | KEEP | REVIEW | REJECT |
| ------------------------ | -----------: | ---: | -----: | -----: |
| Sharp images             |          350 |  300 |     41 |      9 |
| Motion-blurred images    |          350 |    9 |     41 |    300 |
| Defocused-blurred images |          350 |    4 |     26 |    320 |

These results show that the threshold-based workflow behaves like a practical culling assistant: most sharp images are kept, most blurry images are rejected, and ambiguous images are routed to review.

### Current Pipeline

1. Prepare sharp/blurry image dataset
2. Fine-tune FastViT-T8
3. Evaluate binary classification performance
4. Inspect false predictions
5. Tune sharp probability threshold
6. Convert classifier output into KEEP / REJECT / REVIEW decisions
7. Run batch prediction on image folders
8. Export CSV results and sorted output folders

### Future Work

* Add more real-world photography examples
* Improve hard negative coverage, especially blurry images with strong edges or high contrast
* Add patch-based inference for better local sharpness detection
* Compare against Laplacian blur scoring
* Export the model to CoreML for iOS on-device inference
* Build a simple Swift/iOS demo for local photo culling

![alt text](image.png)
![alt text](image-1.png)
<<<<<<< HEAD
<img width="719" height="902" alt="image" src="https://github.com/user-attachments/assets/94fb1143-de01-4677-b5e6-a715814646eb" />
=======
![alt text](image-2.png)


## CoreML Export and Verification

The fine-tuned PyTorch model was exported to CoreML as an `.mlpackage` for future iOS on-device inference.

The exported CoreML model was verified against the original PyTorch checkpoint on 90 sample images from three folders: sharp, motion-blurred, and defocused-blurred.

Verification results:

| Folder | Samples | Mean Sharp Probability Difference | Max Sharp Probability Difference | Decision Match Rate |
|---|---:|---:|---:|---:|
| Sharp | 30 | 0.0099 | 0.0398 | 30 / 30 |
| Motion-blurred | 30 | 0.0181 | 0.0955 | 30 / 30 |
| Defocused-blurred | 30 | 0.0130 | 0.0605 | 30 / 30 |
| Overall | 90 | 0.0137 | 0.0955 | 90 / 90 |

Although the CoreML probabilities are not bit-identical to PyTorch due to numerical precision and backend implementation differences, the final KEEP / REJECT / REVIEW decisions matched on all tested samples. This confirms that the exported CoreML model is suitable for the next stage of iOS integration.

## CoreML Demo

<img width="406" height="873" alt="image" src="https://github.com/user-attachments/assets/c307fcce-32d4-4099-9b72-671ea08b9e7c" />
<img width="822" height="1758" alt="phone_reject" src="https://github.com/user-attachments/assets/ba4b6753-2e4f-453e-93e0-f675da72f92e" />
<img width="804" height="1742" alt="phone" src="https://github.com/user-attachments/assets/369a4575-6339-4a26-a3b5-e1efe1cf11ad" />
