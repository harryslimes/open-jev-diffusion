# Invalid cuDNN backend experiment

The `results/raw/gemma-speed-vision-v1/cudnn` experiment did not activate
cuDNN vision attention. The v1 hook wrapped `vision_tower.forward`, but vLLM
calls `vision_tower.encoder` directly. It is a repeat of default exact-graph
execution, not evidence for cuDNN performance or numerical equivalence.
Raw records are preserved; their `vision_attention` metadata reports the
requested setting, not the effective kernel. The `default` results are valid.
See corrected `encoder.forward.v2` and `gemma-speed-vision-v2` results.
