# Third-party components and model terms

Local AI Image Studio uses independently distributed software and pretrained
models. Its MIT license does not relicense any of these components.

Models are prepared by the user from the upstream repositories; no weights or
executables are included in this repository. Their original terms apply:

- [Stable Diffusion 1.5 model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) — CreativeML OpenRAIL-M.
- [Stable Diffusion XL 1.0 model card](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) — CreativeML Open RAIL++-M.
- [Stable Diffusion 3.5 Medium model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) — Stability AI Community License; review the model's conditions, including commercial use.
- [Stable Diffusion 3.5 Large model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) — Stability AI Community License; review the upstream terms.
- [Stable Diffusion 3.5 Large Turbo model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-turbo) — Stability AI Community License; review the upstream terms.
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and the associated Vulkan portable executable/model files — optional; refer to upstream terms.
- [rembg](https://github.com/danielgatis/rembg) and its U2-Net human segmentation model — automatic mask generation; refer to the software and model's respective terms.

Major Python libraries: [PyTorch](https://pytorch.org/), [Gradio](https://github.com/gradio-app/gradio),
[Diffusers](https://github.com/huggingface/diffusers), [Transformers](https://github.com/huggingface/transformers),
[Accelerate](https://github.com/huggingface/accelerate), [Pillow](https://github.com/python-pillow/Pillow),
[ONNX Runtime](https://github.com/microsoft/onnxruntime), and [ReportLab](https://www.reportlab.com/).
See the pinned requirements for installed dependencies and consult their upstream
license notices when redistributing them.

Respect the applicable model terms and rights of people and creators whose
images you use. This document is a guide to upstream references, not a replacement
for their license text.
