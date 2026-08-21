# ATRIE: Adaptive Tuning for Robust Inference and Emotion in Persona-Driven Speech Synthesis

This repository accompanies **ATRIE**, a character voice-synthesis study on robust persona preservation and emotional expression. It provides the paper source, compiled manuscript, figures, and representative audio assets.

> **Repository scope.** This release is a paper-artifact repository. It does not currently distribute training code, an inference pipeline, pretrained checkpoints, or a model-download script. The source files included here are sufficient to inspect and rebuild the manuscript once a compatible LaTeX environment is installed.

## Quick access

| Resource | Location |
|---|---|
| Compiled manuscript | [`paper/main.pdf`](paper/main.pdf) |
| LaTeX entry point | [`paper/main.tex`](paper/main.tex) |
| Paper sections | [`paper/sections/`](paper/sections/) |
| Bibliography | [`paper/refs.bib`](paper/refs.bib) |
| Build notes | [`paper/README.md`](paper/README.md) |
| Figures and diagram assets | [`paper/`](paper/) |
| Audio examples | [`assets/`](assets/) |

## Paper summary

ATRIE uses a **Persona-Prosody Dual-Track (P2-DT)** design that separates relatively stable timbre attributes from dynamic prosodic expression. The manuscript describes the system, its evaluation protocol, and its reported results for character-oriented speech synthesis and cross-modal retrieval. Please consult the paper source and bibliography for the exact experimental settings, baselines, and limitations.

## Repository layout

```text
assets/                 Representative audio samples
paper/
  main.tex              ACM ICMR manuscript entry point
  sections/             Manuscript sections
  refs.bib              Bibliography source
  main.pdf              Versioned compiled manuscript
  README.md             Build and maintenance notes
requirements.txt        Historical Python dependency list for the broader project
src/                    Minimal Python package placeholder
```

## Build the manuscript

The paper source targets the ACM `acmart` class. Install a TeX distribution that includes `acmart`, `latexmk`, and BibTeX, then run:

```bash
cd paper
latexmk -pdf main.tex
```

The repository keeps `paper/main.pdf` as the versioned manuscript artifact. Generated auxiliary files are ignored; see [`paper/README.md`](paper/README.md) for clean-build and troubleshooting notes.

## Audio samples

| Sample | File |
|---|---|
| New Year greeting | [`assets/gpt_sovits_00_20260125_144735.wav`](assets/gpt_sovits_00_20260125_144735.wav) |
| Determined tone | [`assets/gpt_sovits_03_20260125_154707.wav`](assets/gpt_sovits_03_20260125_154707.wav) |
| Additional samples | [`assets/`](assets/) |

## Citation

If you use this repository or its manuscript, cite the associated work as follows:

```bibtex
@inproceedings{li2026atrie,
  title={ATRIE: Adaptive Tuning for Robust Inference and Emotion in Persona-Driven Speech Synthesis},
  author={Li, Aoduo and Lv, Haoran and Li, Shengmin and Qin, Sihao and Xu, Hongjian},
  booktitle={Proceedings of the 2026 International Conference on Multimedia Retrieval (ICMR)},
  year={2026}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
