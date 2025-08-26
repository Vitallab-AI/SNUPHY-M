# OOOPHY-M: A Masked Representation Learning  to  Interpret Cardiac Functions  Using Multiple Physiological Signals
This repository contains the implementation of **OOOPHY-M**, a multimodal masked autoencoder framework designed to model cardiovascular function using electrocardiography (ECG), photoplethysmography (PPG), and arterial blood pressure (ABP) signals.  
Unlike prior SSL studies that rely on unimodal signals, OOOPHY-M learns joint representations across distinct but clinically relevant physiological modalities.

---
## [Overview]
OOOPHY-M is a self-supervised learning framework for physiological signal modeling, with a focus on cardiovascular function. The framework is designed to reflect real-world clinical constraints by integrating multiple complementary signals (ECG, PPG, ABP) and learning robust representations through various masking strategies.

Key features include:
- **Multimodal Representation Learning**: OOOPHY-M jointly models multiple physiological signals, enabling richer representations of cardiovascular function than unimodal approaches.
  
- **Masking Strategies Designed for Real-World Clinical Scenarios**: We introduce inter-, intra-, and signal-masking techniques that simulate real-world signal loss and asynchrony, helping the model learn to handle missing or incomplete data.

- **Shared encoder and Signal-Specific Decoders** : In combination with the shared encoder, signal-specific decoders allow the model to flexibly handle variable-length inputs and preserve signal-specific semantics, enabling robust performance even when certain signals are missing.
  
- **Real-World Evaluation**: The model’s performance was validated across five clinical prediction tasks using non-invasive signals obtained from real clinical environments, demonstrating its practical utility.


### [Architecture]
<p align="left">
    <img src="assets/OOOPHY-M_architecture.png" width="900">
</p>  

### [Datasets]
We used a combination of internal and public datasets for training and evaluation.

- **Internal dataset**  
  Used for pretraining the OOOPHY-M model. This dataset contains synchronized ECG, PPG, and ABP signals collected from real-world clinical patients. Due to privacy concerns, it cannot be publicly released.

- **VitalDB (Open dataset)**  
  Used for evaluating downstream tasks during linear probing.  
  ➤ [https://vitaldb.net](https://vitaldb.net)

- **MIMIC-III Waveform Database (Open dataset)**  
  Also used for external evaluation during linear probing.  
  ➤ [https://physionet.org/content/mimic3wdb/1.0/](https://physionet.org/content/mimic3wdb-matched/1.0/)

All public datasets were processed to match the sampling rates and preprocessing pipeline used during pretraining.

### [Requirements]
To install the required packages, run:

```bash
pip install -r requirements.txt
```
All experiments were run in Python 3.11.9.


### [Training and Evaluation]
#### 1. Pretraining
- **Multimodal SSL (OOOPHY-M):**  
  Run `OOOPHY_M_main.py` to pretrain the model using ECG, PPG, and ABP with various masking strategies.
  
- **Single-modality SSL:**  
  Run `Single_ssl_main.py` to pretrain using only one signal (ECG or PPG) with inter-masking.

#### 2. Linear Evaluation
- **Downstream task evaluation:**  
  Run `linear_probing.py` to evaluate the pretrained encoder on downstream tasks.


### [Result-Reconstruction]
<p align="left">
    <img src="assets/Reconstruction_result_sample.png" width="600">
</p>  

