# Vision-Language Models for Traffic-Scenario Analysis – Results

Results, diagrams and findings from a THI team project (Oct 2025 – Feb 2026) and the follow-up paper research (Feb – Jul 2026) at **Technische Hochschule Ingolstadt**. We used **Qwen2-VL-7B** to analyse thermal intersection recordings (ROS 2 rosbags) and fine-tuned it with **4-bit QLoRA** on the **UrbanIng-V2X** cooperative-perception dataset to count road users.

> This repository shares results only. The project code and fine-tuned weights stay private, and the dataset is not redistributed (see [Data & licence](#data--licence)).

## Key results

| Metric | Pretrained | Fine-tuned (QLoRA, rank 32) | Change |
|---|---|---|---|
| Counting MAE (270 held-out frames) | 0.49 | **0.17** | **−65 %** |
| Exact-count accuracy | 51.48 % | **84.08 %** | +32.6 pts |
| Trainable parameters | – | 80.7 M (0.96 % of 7 B) | – |
| Clips segmented by traffic density | – | 1,002 in ~15–20 min | no manual labels |

![Counting error before vs after fine-tuning](results/mae_before_after.svg)

![Counting accuracy before vs after fine-tuning](results/accuracy_before_after.svg)

## Pipeline

```mermaid
flowchart TB
  A[(Thermal intersection<br/>recordings, ROS 2)] --> B[Frame extraction<br/>3-second clips]
  B --> C[Qwen2-VL-7B<br/>base inference]
  C --> D{Density segmentation}
  D --> D1[Dense clips<br/>587]
  D --> D2[Sparse clips<br/>415]
  C --> E[Frame-level counting<br/>cars, trucks, vans,<br/>pedestrians, bicycles → CSV]
  E --> F[Error analysis<br/>dense scenes, occlusion,<br/>3D spatial reasoning]
  F --> G[4-bit QLoRA fine-tuning<br/>8 rank / LR ablations]
  U[(UrbanIng-V2X<br/>image-text pairs)] --> G
  G --> H[Evaluation<br/>MAE + accuracy<br/>270 held-out frames]
  H --> I[Interactive video Q&A<br/>consistency + latency tests]
```

## Clip segmentation

The base model sorted 1,002 three-second clips into dense and sparse traffic without manual labelling, which gave the team balanced material for counting and fine-tuning.

![Traffic-density split](results/clip_density_split.svg)

## Per-clip results

| Clip | Frames | MAE before | MAE after | Accuracy before | Accuracy after |
|---|---|---|---|---|---|
| 01 | 90 | 0.58 | **0.00** | 42.22 % | **100.00 %** |
| 03 | 90 | 0.27 | **0.14** | 73.33 % | **85.56 %** |
| 04 | 90 | 0.61 | **0.36** | 38.89 % | **66.67 %** |
| **Average** | **270** | **0.49** | **0.17** | **51.48 %** | **84.08 %** |

Clip 04, the densest scene, improved least. Heavy occlusion remains the main source of error after fine-tuning.

## Fine-tuning setup

```mermaid
flowchart TB
  M[Qwen2-VL-7B-Instruct] --> Q[4-bit quantisation<br/>bitsandbytes]
  Q --> L[LoRA adapters<br/>rank 32 · alpha 64 · dropout 0.05]
  L --> T[Training<br/>LR 2e-4 · batch 4 · grad-accum 2<br/>3 epochs · early stopping<br/>answer-only loss masking]
  T --> V[90 / 10 train-validation split]
```

**Ablation grid (8 runs).** Each sweep varied one hyperparameter and held the other fixed:

| Sweep | Fixed | Values tested |
|---|---|---|
| LoRA rank | LR = 2e-4 | 8 · 16 · **32** · 64 |
| Learning rate | rank = 32 | 5e-5 · 1e-4 · **2e-4** · 5e-4 |

The best setting was rank 32 with LR 2e-4.

## Findings

- **The base model is weak at counting in dense scenes.** Occlusion and 3D spatial reasoning caused most errors. This analysis moved the team from prompt-only inference to fine-tuning.
- **Parameter-efficient fine-tuning is enough.** Training under 1 % of the weights cut counting error by 65 %.
- **Answers were consistent across repeated runs.** The interactive Q&A tool returned the same answer each time for the same clip and prompt.
- **Latency is high (~80 s per clip on our hardware), and prompt length drives it.** A model this size is not suitable for real-time use without further optimisation.

## My contributions

- Researched Qwen2-VL-7B in depth (vision encoder, M-RoPE, licence, documented limitations). The resulting analysis of its counting behaviour pushed the team toward fine-tuning.
- Built the density-segmentation and frame-level counting pipelines (CSV with bounding boxes and positions).
- Built the interactive video Q&A tool and ran the consistency and latency tests.
- Worked with the team on QLoRA fine-tuning and evaluation.
- Now co-writing a research paper on VLM-based counting with my professor, building on this work.

**Tools:** PyTorch · Hugging Face Transformers · PEFT / LoRA · bitsandbytes · OpenCV · Pandas · TensorBoard

## Team

Team Project course at THI, supervised by Lecturer Marion Neumier. Members in alphabetical order: Abdullah Naim, Akshat Arage, Muhammad Shariq Khan, Pavankumar Ginkala, Sai Ram Muddu, Smit Bhenjaliya.

## Data & licence

- **Dataset:** UrbanIng-V2X (Sekaran et al., 2025, [arXiv:2510.23478](https://arxiv.org/abs/2510.23478)), licensed CC BY-NC-ND 4.0. This repository contains none of the dataset's images or video, only aggregate metrics.
- **Model:** [Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) (Apache 2.0).
- The charts and text in this repository may be reused with attribution.
