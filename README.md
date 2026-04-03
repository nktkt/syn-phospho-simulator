# Synthetic Phosphorylation Circuit Simulator

An interactive simulator for synthetic phosphorylation signaling networks in human cells, based on [Yang et al., *Science* (2025) 387:74-81](https://www.science.org/doi/10.1126/science.adm8485).

## Overview

This project provides four integrated tools for modeling and exploring programmable phosphorylation circuits:

| Tab | Tool | Description |
|-----|------|-------------|
| 1 | **ODE Simulator** | Dynamic simulation of phosphorylation cascades using Michaelis-Menten kinetics |
| 2 | **Circuit Designer** | Modular composition of biological components (kinases, phosphatases, scaffolds) into custom circuits |
| 3 | **Paper Model (Equilibrium)** | Faithful reproduction of the paper's thermodynamic equilibrium model with fitted parameters |
| 4 | **Dynamic TNF Model** | ODE-based TNF-alpha sensing T cell cytokine controller |

## Paper Model

Tab 3 reproduces the biophysical model from the paper's [official codebase](https://github.com/Emergent-Behaviors-in-Biology/syn-phospho-circuits). The model computes **steady-state** phosphorylation levels by solving polynomial equations derived from thermodynamic binding equilibria — not dynamic ODEs.

### Implemented Models

- **Substrate Only** — Background phosphorylation (analytical)
- **Push** — Kinase-only phosphorylation (quadratic polynomial)
- **Push-Pull** — Kinase + phosphatase cycle (cubic polynomial)
- **Two-Layer Cascade** — Signal amplification through cascaded push-pull cycles

### Fitted Parameters from the Paper

All kinetic parameters are taken directly from the paper's experimentally fitted values:

| Parameter | log10 | Linear | Description |
|-----------|-------|--------|-------------|
| vbgp | -2.78 | 0.0017 | Background phosphorylation rate |
| kinase_wt | 0.46 | 2.9 | WT kinase activity |
| pptase_wt | 0.91 | 8.1 | WT phosphatase activity |
| L+A zipper Kd | 0.23 | 1.7 MOCU | Strong recruitment |
| E+A zipper Kd | 3.12 | 1,308 MOCU | Medium recruitment |
| E+E zipper Kd | 4.05 | 11,107 MOCU | Weak recruitment |

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
├── app.py                    # Streamlit web UI (4 tabs)
├── requirements.txt
└── src/
    ├── simulator.py          # ODE engine (scipy solve_ivp, Michaelis-Menten)
    ├── circuit_designer.py   # Modular circuit design system + presets
    ├── thermo_model.py       # Paper's thermodynamic equilibrium model
    └── tnf_model.py          # Dynamic TNF-alpha sensing circuit (ODE)
```

## References

- Yang, X. et al. "Engineering synthetic phosphorylation signaling networks in human cells." *Science* 387, 74-81 (2025). [DOI: 10.1126/science.adm8485](https://www.science.org/doi/10.1126/science.adm8485)
- [Original code repository](https://github.com/Emergent-Behaviors-in-Biology/syn-phospho-circuits)

## License

MIT
