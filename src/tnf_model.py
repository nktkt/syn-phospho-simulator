"""
Reproduction of the TNF-alpha sensing circuit mathematical model.

Based on Yang et al., "Engineering synthetic phosphorylation signaling networks
in human cells", Science (2025) 387:74-81.

This module builds a detailed ODE model of the synthetic phosphorylation circuit
that senses TNF-alpha and controls cytokine secretion in T cells.

The model includes:
  - Receptor activation by TNF-alpha
  - Two-layer kinase amplification cascade
  - Transcription factor activation via phosphorylation
  - Gene expression with Hill-function regulation
  - Negative feedback for homeostatic control
  - Signal termination via phosphatases
"""

import numpy as np
from src.simulator import PhosphoNetwork, MichaelisMenten, HillFunction


def build_tnf_sensing_model(
    tnf_amplitude: float = 80.0,
    tnf_onset: float = 10.0,
    tnf_duration: float = 190.0,
    receptor_total: float = 50.0,
    kinase1_total: float = 100.0,
    kinase2_total: float = 100.0,
    tf_total: float = 100.0,
    feedback_strength: float = 1.0,
) -> PhosphoNetwork:
    """
    Build the TNF-alpha sensing phosphorylation circuit.

    Parameters
    ----------
    tnf_amplitude : float
        Peak TNF-alpha concentration (nM)
    tnf_onset : float
        Time of TNF-alpha stimulus onset (s)
    tnf_duration : float
        Duration of TNF-alpha stimulus (s)
    receptor_total : float
        Total receptor concentration (nM)
    kinase1_total, kinase2_total : float
        Total kinase concentrations in each layer (nM)
    tf_total : float
        Total transcription factor concentration (nM)
    feedback_strength : float
        Strength of negative feedback (multiplier)

    Returns
    -------
    PhosphoNetwork
        Configured network ready for simulation.
    """
    net = PhosphoNetwork()

    # --- External signal: TNF-alpha ---
    tnf_idx = net.add_species("TNFa", 0.0)
    t_off = tnf_onset + tnf_duration
    net.add_signal(tnf_idx, lambda t, _a=tnf_amplitude, _on=tnf_onset, _off=t_off:
                   _a if _on <= t <= _off else 0.0)

    # --- Background phosphatase (constitutive) ---
    bg_phos = net.add_species("bgPhosphatase", 50.0)

    # --- Feedback phosphatase (activated by output) ---
    fb_phos = net.add_species("fbPhosphatase", 30.0 * feedback_strength)

    # --- Layer 1: TNF Receptor ---
    receptor_unphos, receptor_phos = net.add_kinase_substrate_pair(
        substrate_name="TNFR",
        kinase_idx=tnf_idx,
        phosphatase_idx=bg_phos,
        total_conc=receptor_total,
        kinase_params=MichaelisMenten(vmax=2.0, km=15.0),
        phosphatase_params=MichaelisMenten(vmax=0.8, km=12.0),
    )

    # --- Layer 2: Amplification Kinase 1 ---
    k1_unphos, k1_phos = net.add_kinase_substrate_pair(
        substrate_name="Kinase1",
        kinase_idx=receptor_phos,
        phosphatase_idx=bg_phos,
        total_conc=kinase1_total,
        kinase_params=MichaelisMenten(vmax=3.0, km=8.0),
        phosphatase_params=MichaelisMenten(vmax=0.5, km=10.0),
    )

    # --- Layer 3: Amplification Kinase 2 ---
    k2_unphos, k2_phos = net.add_kinase_substrate_pair(
        substrate_name="Kinase2",
        kinase_idx=k1_phos,
        phosphatase_idx=bg_phos,
        total_conc=kinase2_total,
        kinase_params=MichaelisMenten(vmax=3.0, km=8.0),
        phosphatase_params=MichaelisMenten(vmax=0.5, km=10.0),
    )

    # --- Layer 4: Synthetic Transcription Factor ---
    tf_unphos, tf_phos = net.add_kinase_substrate_pair(
        substrate_name="synTF",
        kinase_idx=k2_phos,
        phosphatase_idx=bg_phos,
        total_conc=tf_total,
        kinase_params=MichaelisMenten(vmax=2.5, km=10.0),
        phosphatase_params=MichaelisMenten(vmax=0.6, km=10.0),
    )

    # --- Gene expression output: IL-10 ---
    il10_idx = net.add_gene_expression(
        regulator_idx=tf_phos,
        output_name="IL10",
        hill=HillFunction(vmax=2.0, k_half=40.0, n=2.5),
        basal_rate=0.01,
        degradation=0.02,
    )

    # --- Negative feedback: feedback phosphatase acts on Kinase1 ---
    from src.simulator import PhosphorylationReaction
    net.reactions.append(PhosphorylationReaction(
        substrate_idx=k1_phos,
        enzyme_idx=fb_phos,
        product_idx=k1_unphos,
        kinetics=MichaelisMenten(vmax=1.5 * feedback_strength, km=10.0),
        is_phosphorylation=False,
    ))

    return net


def run_tnf_model(
    t_end: float = 400.0,
    dt: float = 0.5,
    **model_params,
) -> dict:
    """Build and simulate the TNF-alpha model, returning results."""
    net = build_tnf_sensing_model(**model_params)
    results = net.simulate((0, t_end), dt=dt)
    return results


def run_dose_response(
    doses: list[float] | None = None,
    t_end: float = 400.0,
) -> dict[float, dict]:
    """Run the model at multiple TNF-alpha doses."""
    if doses is None:
        doses = [0, 5, 10, 20, 40, 80, 160]
    all_results = {}
    for dose in doses:
        all_results[dose] = run_tnf_model(t_end=t_end, tnf_amplitude=dose)
    return all_results


def run_feedback_comparison(
    t_end: float = 400.0,
) -> dict[str, dict]:
    """Compare circuits with and without negative feedback."""
    return {
        "no_feedback": run_tnf_model(t_end=t_end, feedback_strength=0.0),
        "weak_feedback": run_tnf_model(t_end=t_end, feedback_strength=0.5),
        "normal_feedback": run_tnf_model(t_end=t_end, feedback_strength=1.0),
        "strong_feedback": run_tnf_model(t_end=t_end, feedback_strength=2.0),
    }
