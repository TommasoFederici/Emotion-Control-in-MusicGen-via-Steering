# Emotion Control in MusicGen via Activation Steering

**Authors:** Lucia Fornetti & Tommaso Federici

This repository contains the official code for the project **"Emotion control in MusicGen via Activation Steering"**.
The project implements a lightweight framework to control high-level emotional attributes (e.g., "Happy" vs "Sad") in **MusicGen** using **Activation Steering**, eliminating the need for expensive fine-tuning.

**Main result:** in a blind listening test, listeners rated the steered tracks as clearly happier or sadder than the originals (see [Results](#-results)).

Full write-up: [report (PDF)](report_federici_fornetti.pdf)

**Who did what**

- **Tommaso Federici:** steering pipeline, from the extraction of the vectors to their injection during generation, including the multi-block strategy and the decay of the steering strength.
- **Lucia Fornetti:** prompt datasets, CLAP evaluation and blind listening test.
- **Together:** analysis of the results and report.

## 🎵 Key Features

* **Zero Fine-Tuning:** Emotional control is performed entirely at inference time by injecting steering vectors into the model's internal activations.
* **Multi-Block Strategy:** We inject distinct vectors into specific Transformer blocks to separately control rhythmic features (Mid-Block, vector from Layer 12) and timbral features (Deep-Block, vector from Layer 27).
* **Alpha Decay:** Implementation of a steering coefficient decay mechanism ($\gamma = 0.998$) to maintain audio structural coherence and prevent artifacts.

## 🧠 Methodology in Brief

The system intervenes directly on the residual stream of the Transformer during autoregressive generation. Through *Silhouette Score* analysis, we identified two optimal intervention points:

1.  **Mid-Block (Layers 11-14):** Controls low-level features such as tempo and brightness.
2.  **Deep-Block (Layers 27-29):** Controls timbral and textural features.

The steering intensity decays over time according to the formula $\alpha(t) = \alpha_0 \cdot \gamma^t$ to ensure natural transitions and prevent signal saturation.

## 📊 Results

**Blind listening test.** 43 listeners classified 15 shuffled tracks (5 pieces, each in original, happy and sad versions) as happy (+1), neutral (0) or sad (-1).

| Version | Average score | Change from original |
|---|---:|---:|
| Original | 0.098 | |
| Steered towards happy | 0.474 | +0.377 |
| Steered towards sad | -0.409 | -0.507 |

**CLAP score.** On 20 neutral prompts, the automatic valence score moved by +0.23 with happy steering and by -0.13 with sad steering: same direction, weaker effect than the one people heard.

The five pieces in the listening test were selected among the best generated examples, so the test shows what the method can do rather than its average behavior.

## 🎧 Audio Samples

The original, happy and sad versions used in the blind listening test are in [`server_blind_evaluation/blind_evaluation_test_audio/`](server_blind_evaluation/blind_evaluation_test_audio/).

## 📂 Repository Structure

* `report_federici_fornetti.pdf`: Official project report containing technical details and experimental results.

* `Emotion_Control_ActivationSteering_demo_code_colab.ipynb`: **Main Notebook**. It contains all the code required to load the model, extract (or load) vectors, and generate steered music. Ready to use on Google Colab.
* `core_colab_melody.py`: Contains the core logic of the project, including the custom classes for hooking the MusicGen model and implementing the steering mechanism.
* `data/`:
    * `Happy_Sad/`: Datasets of prompts used for vector extraction (`extraction.csv`) and testing (`inference.csv`).
    * `vectors/`: Contains pre-computed tensors (`steering_vectors.pt`) for the Happy/Sad directions, allowing for immediate inference without re-running the extraction phase.
* `server_blind_evaluation/`: Python/HTML code used to conduct the *blind listening test* described in the report for human validation.

## 🚀 Quick Start

The easiest way to test the framework is using the provided notebook:

1.  Open `Emotion_Control_ActivationSteering_demo_code_colab.ipynb` (Google Colab with a T4 GPU is recommended).
2.  Install the required dependencies (run the first cell).
3.  Load the pre-computed vectors from `data/vectors/steering_vectors.pt` or run the extraction phase on your own prompts.
4.  Run the generation after setting the steering strength of each block in `ALPHA_CONF` and its decay in `DECAY_FACTOR`.
