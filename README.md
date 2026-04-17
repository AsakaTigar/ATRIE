# ATRIE: Adaptive Tuning for Robust Inference and Emotion in Persona-Driven Speech Synthesis (ICMR 2026)

<p align= center>
  <img src=\https://github.com/CXH-Research/assets/logo.png\ width=\200\ style=\border-radius: 50%\>
</p>

[**Paper**](https://arxiv.org/...) | [**Project Page**](https://...) | [**HuggingFace**](https://...) | [**Video Demo**](https://...)

This is the official repository for **ATRIE**, a high-fidelity character voice synthesis framework presented at **ICMR 2026**. ATRIE bridges the gap between semantic persona understanding and acoustic realization via a **Persona-Prosody Dual-Track (P2-DT)** architecture.

---

## 🌟 Key Contributions
- **Disentangled Track Architecture**: Separates static timbre (Scalar Quantization) from dynamic prosody (Hierarchical Flow-Matching).
- **Knowledge Distillation from 14B LLM**: Inherits high-level persona understanding from large-scale language models into a efficient real-time controller.
- **Extreme Character Consistency**: Achieves state-of-the-art Speaker Verification EER (0.04) while maintaining rich emotional expressiveness.

---

## 🛠️ Getting Started

### 1. Environment Setup
`ash
conda create -n atrie python=3.10
conda activate atrie
pip install -r requirements.txt
`

### 2. Download Pretrained Weights
We provide distilled weights for the Persona-LLM and the P2-DT generator on Hugging Face.
`ash
python scripts/download_weights.py --output weights/
`

### 3. Inference Example
`python
from src.pipeline import PersonaTTSPipeline

# Load the pipeline
pipeline = PersonaTTSPipeline(checkpoint=\weights/atrie_v1.pth\)

# Generate voice based on persona and emotion
audio = pipeline.generate(
    text=\高性能ですから、任せてください！\,
    persona=\Atri - A high-performance android girl with pride and clinical efficiency.\,
    emotion=\proud/energetic\
)
audio.save(\output.wav\)
`

---

## 🎧 Audio Samples (Assets)
You can find representative samples in the ssets/ directory:
- [Atri - New Year Greeting](assets/gpt_sovits_00_20260125_144735.wav)
- [Atri - Determined Tone](assets/gpt_sovits_03_20260125_154707.wav)

---

## 📜 License
This project is licensed under the [Apache License 2.0](LICENSE).

## 📝 Citation
If you find our work useful, please cite our paper:
`ibtex
@inproceedings{li2026atrie,
  title={ATRIE: Adaptive Tuning for Robust Inference and Emotion in Persona-Driven Speech Synthesis},
  author={Li, Aoduo and Lv, Haoran and Li, Shengmin and Qin, Sihao and Xu, Hongjian},
  booktitle={Proceedings of the 2026 International Conference on Multimedia Retrieval (ICMR)},
  year={2026}
}
`
