# Nets in this folder that others trained

| File | What it is | From | Licence | What was changed |
| --- | --- | --- | --- | --- |
| `one_vision_things.mlpackage` | the finder | [D-FINE](https://github.com/Peterande/D-FINE), small, trained by its authors on Objects365 and COCO | Apache 2.0 | converted to Core ML, half precision, one fixed size |
| `one_vision_names.mlpackage`, `one_vision_names.pieces/` | the naming net | the picture half of [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224), base, 224 | Apache 2.0 | converted to Core ML, half precision; the text half is not used live, its answers to our words are in `one_vision_names.npz` |

The licence is in `LICENSE-APACHE-2.0.txt`. All other nets here were trained for this project.
