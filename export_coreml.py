from pathlib import Path

import torch
import timm
import coremltools as ct


MODEL_PATH = Path("models/fastvit_blur_classifier_best.pt")
OUTPUT_PATH = Path("models/FastViTPhotoCulling.mlpackage")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")

    model_name = checkpoint["model_name"]
    classes = checkpoint["classes"]

    print(f"Loading model: {model_name}")
    print(f"Classes: {classes}")

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=len(classes),
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    example_input = torch.rand(1, 3, 224, 224)

    print("Tracing PyTorch model...")
    traced_model = torch.jit.trace(model, example_input)

    print("Converting to CoreML...")

    mlmodel = ct.convert(
        traced_model,
        inputs=[
            ct.TensorType(
                name="input",
                shape=example_input.shape,
            )
        ],
        outputs=[
            ct.TensorType(name="logits")
        ],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
    )

    mlmodel.short_description = "FastViT-T8 photo culling classifier"
    mlmodel.input_description["input"] = (
        "Image tensor with shape [1, 3, 224, 224], normalized using ImageNet mean/std."
    )
    mlmodel.output_description["logits"] = "Raw logits for classes: blurry, sharp."

    mlmodel.user_defined_metadata["classes"] = ",".join(classes)
    mlmodel.user_defined_metadata["decision_logic"] = (
        "softmax(logits); if sharp_prob >= 0.85: KEEP; "
        "elif sharp_prob <= 0.40: REJECT; else: REVIEW"
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving CoreML model to: {OUTPUT_PATH}")
    mlmodel.save(str(OUTPUT_PATH))

    print("Done.")


if __name__ == "__main__":
    main()