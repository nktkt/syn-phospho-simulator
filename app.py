"""
Streamlit WebUI for Synthetic Phosphorylation Signaling Network Simulator.

Four integrated tools:
  1. ODE Simulator - Simulate phosphorylation network dynamics
  2. Circuit Designer - Visually compose modular signaling circuits
  3. Paper Model - Thermodynamic equilibrium model (faithful reproduction)
  4. Dynamic TNF Model - ODE-based TNF-alpha sensing circuit
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.simulator import PhosphoNetwork, MichaelisMenten, HillFunction
from src.circuit_designer import (
    CircuitDesigner, MODULE_LIBRARY, ModuleType,
    preset_simple_cascade, preset_negative_feedback, preset_tnf_tcell_controller,
)
from src.tnf_model import (
    build_tnf_sensing_model, run_tnf_model,
    run_dose_response, run_feedback_comparison,
)
from src.thermo_model import (
    predict_substrate_only, predict_push, predict_pushpull, predict_twolayer,
    PushPullParams, dose_response_kinase, dose_response_substrate,
    kinase_phosphatase_ratio_response,
    compare_kinase_variants, compare_phosphatase_variants, compare_zipper_affinities,
    FITTED_PARAMS_PUSHPULL,
)

st.set_page_config(
    page_title="Phospho-Circuit Simulator",
    page_icon="🧬",
    layout="wide",
)

st.title("Synthetic Phosphorylation Signaling Network Simulator")
st.caption(
    'Based on Yang et al., "Engineering synthetic phosphorylation signaling '
    'networks in human cells", *Science* (2025) 387:74-81  \n'
    'Code: [Emergent-Behaviors-in-Biology/syn-phospho-circuits]'
    '(https://github.com/Emergent-Behaviors-in-Biology/syn-phospho-circuits)'
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. ODE Simulator",
    "2. Circuit Designer",
    "3. Paper Model (Equilibrium)",
    "4. Dynamic TNF Model",
])


# ============================================================
# Tab 1: ODE Simulator
# ============================================================
with tab1:
    st.header("ODE Phosphorylation Simulator")
    st.markdown(
        "Build a custom phosphorylation cascade and simulate its dynamics. "
        "Configure the number of layers, kinetic parameters, and input signal."
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Parameters")
        n_layers = st.slider("Cascade layers", 1, 5, 3, key="sim_layers")
        t_end = st.slider("Simulation time (s)", 50, 1000, 300, key="sim_tend")
        dt = st.selectbox("Time step (s)", [0.1, 0.5, 1.0], index=1, key="sim_dt")

        st.markdown("---")
        st.markdown("**Input Signal**")
        sig_type = st.selectbox("Waveform", ["step", "pulse", "ramp", "oscillation"],
                                key="sim_sig")
        sig_amp = st.slider("Amplitude (nM)", 10.0, 200.0, 100.0, key="sim_amp")
        sig_t_on = st.slider("Onset time (s)", 0.0, 100.0, 10.0, key="sim_ton")

        st.markdown("---")
        st.markdown("**Kinetic Parameters**")
        kinase_vmax = st.slider("Kinase Vmax", 0.1, 10.0, 2.0, key="sim_kvmax")
        kinase_km = st.slider("Kinase Km (nM)", 1.0, 50.0, 10.0, key="sim_kkm")
        phos_vmax = st.slider("Phosphatase Vmax", 0.1, 5.0, 0.5, key="sim_pvmax")
        phos_km = st.slider("Phosphatase Km (nM)", 1.0, 50.0, 10.0, key="sim_pkm")

        add_gene_output = st.checkbox("Add gene expression output", value=True,
                                       key="sim_gene")

    with col2:
        if st.button("Run Simulation", key="sim_run", type="primary"):
            net = PhosphoNetwork()

            # Input signal
            sig_idx = net.add_species("Signal", 0.0)
            if sig_type == "step":
                net.add_signal(sig_idx, lambda t, _a=sig_amp, _t=sig_t_on:
                               _a if t >= _t else 0.0)
            elif sig_type == "pulse":
                net.add_signal(sig_idx, lambda t, _a=sig_amp, _t=sig_t_on:
                               _a if _t <= t <= _t + 50 else 0.0)
            elif sig_type == "ramp":
                net.add_signal(sig_idx, lambda t, _a=sig_amp, _t=sig_t_on:
                               0.0 if t < _t else _a * min((t - _t) / 50.0, 1.0))
            elif sig_type == "oscillation":
                net.add_signal(sig_idx, lambda t, _a=sig_amp:
                               _a * 0.5 * (1 + np.sin(2 * np.pi * t / 60.0)))

            bg_phos = net.add_species("bgPhos", 50.0)

            # Build cascade layers
            prev_kinase_idx = sig_idx
            layer_phospho_indices = []
            for i in range(n_layers):
                unphos, phos = net.add_kinase_substrate_pair(
                    substrate_name=f"Layer{i+1}",
                    kinase_idx=prev_kinase_idx,
                    phosphatase_idx=bg_phos,
                    total_conc=100.0,
                    kinase_params=MichaelisMenten(vmax=kinase_vmax, km=kinase_km),
                    phosphatase_params=MichaelisMenten(vmax=phos_vmax, km=phos_km),
                )
                layer_phospho_indices.append(phos)
                prev_kinase_idx = phos

            # Gene expression output
            if add_gene_output:
                net.add_gene_expression(
                    regulator_idx=layer_phospho_indices[-1],
                    output_name="GFP",
                    hill=HillFunction(vmax=1.5, k_half=50.0, n=2.0),
                    degradation=0.01,
                )

            results = net.simulate((0, t_end), dt=dt)

            if results["success"]:
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                    subplot_titles=("Input Signal",
                                                    "Phosphorylation & Output"),
                                    vertical_spacing=0.08)

                fig.add_trace(go.Scatter(
                    x=results["t"], y=results["Signal"],
                    name="Signal", line=dict(color="black", dash="dash"),
                ), row=1, col=1)

                colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
                for i in range(n_layers):
                    name = f"pLayer{i+1}"
                    if name in results:
                        fig.add_trace(go.Scatter(
                            x=results["t"], y=results[name],
                            name=name, line=dict(color=colors[i % len(colors)]),
                        ), row=2, col=1)

                if add_gene_output and "GFP" in results:
                    fig.add_trace(go.Scatter(
                        x=results["t"], y=results["GFP"],
                        name="GFP", line=dict(color="#e377c2", width=3),
                    ), row=2, col=1)

                fig.update_layout(height=600, showlegend=True,
                                  legend=dict(x=1.02, y=1))
                fig.update_xaxes(title_text="Time (s)", row=2, col=1)
                fig.update_yaxes(title_text="Conc (nM)", row=1, col=1)
                fig.update_yaxes(title_text="Conc (nM)", row=2, col=1)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error(f"Simulation failed: {results['message']}")


# ============================================================
# Tab 2: Circuit Designer
# ============================================================
with tab2:
    st.header("Modular Circuit Designer")
    st.markdown(
        "Compose biological modules to design custom phosphorylation circuits. "
        "Choose a preset or build your own from the module library."
    )

    preset_col, custom_col = st.columns([1, 2])

    with preset_col:
        st.subheader("Presets")
        preset = st.selectbox("Load preset circuit", [
            "(custom)",
            "Simple Kinase Cascade",
            "Negative Feedback Cascade",
            "TNF-alpha T Cell Controller",
        ], key="cd_preset")

        if preset != "(custom)":
            if preset == "Simple Kinase Cascade":
                designer = preset_simple_cascade()
            elif preset == "Negative Feedback Cascade":
                designer = preset_negative_feedback()
            else:
                designer = preset_tnf_tcell_controller()

            st.text(designer.get_design_summary())

            sim_time = st.slider("Simulation time (s)", 50, 800, 400, key="cd_time")

            if st.button("Simulate Circuit", key="cd_sim", type="primary"):
                net = designer.build_network()
                results = net.simulate((0, sim_time), dt=0.5)

                if results["success"]:
                    fig = go.Figure()
                    # Plot phosphorylated species and outputs
                    skip = {"t", "success", "message"}
                    colors = [
                        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
                        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
                    ]
                    ci = 0
                    for name, vals in results.items():
                        if name in skip:
                            continue
                        if name.startswith("p") or name in ["GFP", "IL10", "IL2"]:
                            fig.add_trace(go.Scatter(
                                x=results["t"], y=vals,
                                name=name,
                                line=dict(color=colors[ci % len(colors)]),
                            ))
                            ci += 1

                    fig.update_layout(
                        height=500,
                        xaxis_title="Time (s)",
                        yaxis_title="Concentration (nM)",
                        title=f"Circuit: {designer.design.name}",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error(f"Simulation failed: {results['message']}")

        st.markdown("---")
        st.subheader("Module Library")
        for mod_type, mods in CircuitDesigner().list_modules().items():
            with st.expander(f"{mod_type.upper()} ({len(mods)})"):
                for m in mods:
                    st.markdown(f"**{m.name}** — {m.description}")

    with custom_col:
        st.subheader("Custom Circuit Builder")

        if "custom_designer" not in st.session_state:
            st.session_state.custom_designer = CircuitDesigner()
            st.session_state.custom_designer.new_circuit("My Circuit")

        cd = st.session_state.custom_designer

        circuit_name = st.text_input("Circuit name", "My Circuit", key="cd_name")
        cd.design.name = circuit_name

        # Add modules
        st.markdown("**Add Module**")
        mcol1, mcol2, mcol3 = st.columns([2, 2, 1])
        with mcol1:
            lib_name = st.selectbox("Module", list(MODULE_LIBRARY.keys()), key="cd_mod")
        with mcol2:
            inst_name = st.text_input("Instance name (optional)", key="cd_inst")
        with mcol3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Add", key="cd_add"):
                name = cd.add_module(lib_name, inst_name if inst_name else None)
                st.success(f"Added: {name}")

        # Current modules
        if cd.design.modules:
            st.markdown("**Current Modules:**")
            mod_names = list(cd.design.modules.keys())
            for m in mod_names:
                mod = cd.design.modules[m]
                st.text(f"  [{mod.module_type.value}] {m}")

            # Wiring
            st.markdown("**Wire Modules**")
            wcol1, wcol2, wcol3, wcol4 = st.columns([2, 2, 2, 1])
            with wcol1:
                src = st.selectbox("Source", mod_names, key="cd_wsrc")
            with wcol2:
                tgt = st.selectbox("Target", mod_names, key="cd_wtgt")
            with wcol3:
                wtype = st.selectbox("Type",
                    ["phosphorylate", "dephosphorylate", "activate", "inhibit"],
                    key="cd_wtype")
            with wcol4:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Wire", key="cd_wire"):
                    cd.wire(src, tgt, wtype)
                    st.success(f"Wired: {src} --{wtype}--> {tgt}")

            # Signal
            st.markdown("**Input Signal**")
            scol1, scol2, scol3 = st.columns(3)
            with scol1:
                sig_name = st.text_input("Signal name", "ligand", key="cd_sname")
            with scol2:
                sig_wf = st.selectbox("Waveform",
                    ["step", "pulse", "ramp", "oscillation"], key="cd_swf")
            with scol3:
                sig_amp2 = st.slider("Amplitude", 10.0, 200.0, 100.0, key="cd_samp")

            if st.button("Set Signal", key="cd_ssig"):
                cd.set_input_signal(sig_name, sig_wf, sig_amp2, t_on=10.0, t_off=200.0)
                st.success("Signal configured")

            # Simulate custom circuit
            custom_time = st.slider("Simulation time (s)", 50, 800, 300, key="cd_ctime")
            if st.button("Simulate Custom Circuit", key="cd_csim", type="primary"):
                try:
                    net = cd.build_network()
                    results = net.simulate((0, custom_time), dt=0.5)
                    if results["success"]:
                        fig = go.Figure()
                        skip = {"t", "success", "message"}
                        ci = 0
                        colors = [
                            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
                            "#9467bd", "#8c564b", "#e377c2",
                        ]
                        for name, vals in results.items():
                            if name in skip:
                                continue
                            if (name.startswith("p") or
                                name in ["GFP", "IL10", "IL2", sig_name]):
                                fig.add_trace(go.Scatter(
                                    x=results["t"], y=vals, name=name,
                                    line=dict(color=colors[ci % len(colors)]),
                                ))
                                ci += 1
                        fig.update_layout(
                            height=500,
                            xaxis_title="Time (s)",
                            yaxis_title="Concentration (nM)",
                            title=f"Custom: {circuit_name}",
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.error(f"Simulation failed: {results['message']}")
                except Exception as e:
                    st.error(f"Error: {e}")

            # Summary
            with st.expander("Circuit Summary"):
                st.text(cd.get_design_summary())


# ============================================================
# Tab 3: Paper Model (Thermodynamic Equilibrium)
# ============================================================
with tab3:
    st.header("Paper Model — Thermodynamic Equilibrium")
    st.markdown("""
    **Faithful reproduction** of the biophysical model from Yang et al. (2025).

    The paper uses a **steady-state thermodynamic model** (NOT dynamic ODEs).
    Each phosphorylation cycle is solved as polynomial root-finding based on
    binding equilibria and enzymatic activity. Parameters are fitted to
    experimental single-cell flow cytometry data.

    Source: [syn-phospho-circuits](https://github.com/Emergent-Behaviors-in-Biology/syn-phospho-circuits)
    """)

    paper_analysis = st.selectbox("Analysis", [
        "Push-Pull Dose Response",
        "Kinase Variants",
        "Phosphatase Variants",
        "Zipper Affinity Comparison",
        "Kinase/Phosphatase Ratio",
        "Two-Layer Cascade",
        "Custom Parameters",
    ], key="paper_analysis")

    if paper_analysis == "Push-Pull Dose Response":
        st.subheader("Push-Pull: Phosphorylation vs Kinase Concentration")
        st.markdown("Using fitted parameters: WT kinase, WT phosphatase, L+A zippers.")

        pcol1, pcol2 = st.columns([1, 2])
        with pcol1:
            pp_ET = st.slider("Phosphatase (MOCU)", 100, 10000, 1000, key="pp_et")
            pp_ST = st.slider("Substrate (MOCU)", 100, 10000, 1000, key="pp_st")
            pp_model = st.selectbox("Model", ["Push-Pull", "Push only"], key="pp_model")

        with pcol2:
            kinase_range = np.logspace(0, 5, 300)
            params = PushPullParams()

            if pp_model == "Push-Pull":
                _, frac = dose_response_kinase(kinase_range, pp_ET, pp_ST, params)
            else:
                ST_arr = np.full_like(kinase_range, pp_ST)
                SpT = predict_push(kinase_range, ST_arr,
                                   params.vbgp, params.vWSp, params.alphaWS)
                frac = SpT / pp_ST

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=kinase_range, y=frac,
                name="Phosphorylation fraction",
                line=dict(color="#1f77b4", width=2),
            ))
            fig.update_layout(
                height=450, xaxis_type="log",
                xaxis_title="Kinase (MOCU)",
                yaxis_title="Phosphorylated fraction (SpT/ST)",
                title=f"{pp_model}: ET={pp_ET}, ST={pp_ST}",
            )
            st.plotly_chart(fig, use_container_width=True)

    elif paper_analysis == "Kinase Variants":
        st.subheader("Kinase Variant Comparison")
        st.markdown(
            "Compare WT, weak (375, 419), dead, and non-binding kinase variants. "
            "Parameters from paper's fitted values."
        )

        kv_ET = st.slider("Phosphatase (MOCU)", 100, 10000, 1000, key="kv_et")
        kv_ST = st.slider("Substrate (MOCU)", 100, 10000, 1000, key="kv_st")

        variants = compare_kinase_variants(ET=kv_ET, ST=kv_ST)
        colors_kv = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

        fig = go.Figure()
        for (name, (kr, frac)), color in zip(variants.items(), colors_kv):
            fig.add_trace(go.Scatter(
                x=kr, y=frac, name=name,
                line=dict(color=color, width=2),
            ))
        fig.update_layout(
            height=500, xaxis_type="log",
            xaxis_title="Kinase (MOCU)",
            yaxis_title="Phosphorylated fraction",
            title="Kinase Variant Dose-Response",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif paper_analysis == "Phosphatase Variants":
        st.subheader("Phosphatase Variant Comparison")

        pv_ET = st.slider("Phosphatase (MOCU)", 100, 10000, 1000, key="pv_et")
        pv_ST = st.slider("Substrate (MOCU)", 100, 10000, 1000, key="pv_st")

        variants = compare_phosphatase_variants(ET=pv_ET, ST=pv_ST)
        colors_pv = ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd"]

        fig = go.Figure()
        for (name, (kr, frac)), color in zip(variants.items(), colors_pv):
            fig.add_trace(go.Scatter(
                x=kr, y=frac, name=name,
                line=dict(color=color, width=2),
            ))
        fig.update_layout(
            height=500, xaxis_type="log",
            xaxis_title="Kinase (MOCU)",
            yaxis_title="Phosphorylated fraction",
            title="Phosphatase Variant Dose-Response",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif paper_analysis == "Zipper Affinity Comparison":
        st.subheader("Leucine Zipper Affinity Comparison")
        st.markdown(
            "Recruitment strength is controlled by leucine zipper pairs. "
            "L+A (strong), E+A (medium), E+E (weak), non-binding."
        )

        za_ET = st.slider("Phosphatase (MOCU)", 100, 10000, 1000, key="za_et")
        za_ST = st.slider("Substrate (MOCU)", 100, 10000, 1000, key="za_st")

        variants = compare_zipper_affinities(ET=za_ET, ST=za_ST)
        colors_za = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

        fig = go.Figure()
        for (name, (kr, frac)), color in zip(variants.items(), colors_za):
            fig.add_trace(go.Scatter(
                x=kr, y=frac, name=name,
                line=dict(color=color, width=2),
            ))
        fig.update_layout(
            height=500, xaxis_type="log",
            xaxis_title="Kinase (MOCU)",
            yaxis_title="Phosphorylated fraction",
            title="Zipper Affinity: Recruitment Strength Tunes Response",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif paper_analysis == "Kinase/Phosphatase Ratio":
        st.subheader("Phosphorylation vs Kinase/Phosphatase Ratio")
        st.markdown("The push-pull circuit acts as a ratiometric sensor.")

        kr_ET = st.slider("Phosphatase (MOCU)", 100, 10000, 1000, key="kr_et")
        kr_ST = st.slider("Substrate (MOCU)", 100, 10000, 1000, key="kr_st")

        ratio_range, frac = kinase_phosphatase_ratio_response(ET=kr_ET, ST=kr_ST)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=ratio_range, y=frac,
            line=dict(color="#2ca02c", width=2),
        ))
        fig.add_vline(x=1.0, line_dash="dash", line_color="gray",
                      annotation_text="Kinase = Phosphatase")
        fig.update_layout(
            height=450, xaxis_type="log",
            xaxis_title="Kinase / Phosphatase ratio",
            yaxis_title="Phosphorylated fraction",
            title="Ratiometric Response",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif paper_analysis == "Two-Layer Cascade":
        st.subheader("Two-Layer Phosphorylation Cascade")
        st.markdown(
            "Layer 1 (push-pull) phosphorylates kinase2, which then "
            "phosphorylates substrate2 (push). Signal amplification through cascading."
        )

        tl_col1, tl_col2 = st.columns([1, 2])
        with tl_col1:
            tl_ET = st.slider("L1 Phosphatase (MOCU)", 100, 10000, 1000, key="tl_et")
            tl_K2T = st.slider("L1 Substrate / L2 Kinase (MOCU)", 100, 10000, 1000, key="tl_k2t")
            tl_S2T = st.slider("L2 Substrate (MOCU)", 100, 10000, 1000, key="tl_s2t")

        with tl_col2:
            kinase_range = np.logspace(0, 5, 200)
            ET_arr = np.full_like(kinase_range, tl_ET)
            K2T_arr = np.full_like(kinase_range, tl_K2T)
            S2T_arr = np.full_like(kinase_range, tl_S2T)

            params = PushPullParams()
            S1pT, S2pT = predict_twolayer(
                kinase_range, ET_arr, K2T_arr, S2T_arr,
                params.vbgp, params.vWSp, params.alphaWS,
                params.vESu, params.alphaES,
                vK2Sp=10**(0.463), alphaK2S=10**(0.232),
            )

            fig = make_subplots(rows=1, cols=2,
                                subplot_titles=("Layer 1: pKinase2",
                                                "Layer 2: pSubstrate2"))

            fig.add_trace(go.Scatter(
                x=kinase_range, y=S1pT / tl_K2T,
                name="pKinase2 / K2T",
                line=dict(color="#1f77b4", width=2),
            ), row=1, col=1)

            fig.add_trace(go.Scatter(
                x=kinase_range, y=S2pT / tl_S2T,
                name="pSubstrate2 / S2T",
                line=dict(color="#d62728", width=2),
            ), row=1, col=2)

            fig.update_layout(height=450)
            for c in [1, 2]:
                fig.update_xaxes(title_text="Kinase (MOCU)", type="log", row=1, col=c)
                fig.update_yaxes(title_text="Phosphorylated fraction", row=1, col=c)
            st.plotly_chart(fig, use_container_width=True)

    elif paper_analysis == "Custom Parameters":
        st.subheader("Custom Parameter Explorer")
        st.markdown("Adjust all model parameters manually (log10 scale).")

        cp_col1, cp_col2 = st.columns([1, 2])
        with cp_col1:
            log_vbgp = st.slider("log10(vbgp) bg phospho", -5.0, 0.0, -2.78, key="cp_vbgp")
            log_vWSp = st.slider("log10(vWSp) kinase activity", -6.0, 3.0, 0.46, key="cp_vwsp")
            log_alphaWS = st.slider("log10(alphaWS) kinase Kd", -1.0, 6.0, 0.23, key="cp_aws")
            log_vESu = st.slider("log10(vESu) phosphatase activity", -4.0, 3.0, 0.91, key="cp_vesu")
            log_alphaES = st.slider("log10(alphaES) phosphatase Kd", -1.0, 6.0, 0.23, key="cp_aes")
            cp_ET = st.slider("Phosphatase (MOCU)", 100, 10000, 1000, key="cp_et")
            cp_ST = st.slider("Substrate (MOCU)", 100, 10000, 1000, key="cp_st")

        with cp_col2:
            custom_params = PushPullParams(
                vbgp=10**log_vbgp,
                vWSp=10**log_vWSp,
                alphaWS=10**log_alphaWS,
                vESu=10**log_vESu,
                alphaES=10**log_alphaES,
            )
            kinase_range = np.logspace(0, 5, 300)
            _, frac = dose_response_kinase(kinase_range, cp_ET, cp_ST, custom_params)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=kinase_range, y=frac,
                line=dict(color="#2ca02c", width=2),
            ))
            fig.update_layout(
                height=450, xaxis_type="log",
                xaxis_title="Kinase (MOCU)",
                yaxis_title="Phosphorylated fraction",
                title="Custom Push-Pull Response",
            )
            st.plotly_chart(fig, use_container_width=True)

    # Paper model details
    with st.expander("Model Details & Fitted Parameters"):
        st.markdown("""
        ### Thermodynamic Equilibrium Model

        The model solves for steady-state phosphorylation by finding roots of polynomials
        derived from mass-action binding equilibria.

        **Push-Pull cycle:**
        ```
        Writer (W) + Substrate (S) ⇌ W:S → W + pS    (phosphorylation)
        Eraser (E) + pS ⇌ E:pS → E + S               (dephosphorylation)
        ```

        **Key equations:**
        - Binding: Kd = [W][S] / [W:S]
        - Steady state: SpT/ST = (vWSp * pWSu + vbgp) / (vWSp * pWSu + vbgp + vESu * pESu + 1)

        ### Fitted Parameters (from paper)
        | Parameter | Value (log10) | Linear | Description |
        |-----------|--------------|--------|-------------|
        | vbgp | -2.78 | 0.0017 | Background phospho rate |
        | kinase_wt | 0.46 | 2.9 | WT kinase activity |
        | pptase_wt | 0.91 | 8.1 | WT phosphatase activity |
        | L+A zipper | 0.23 | 1.7 | Strong recruitment Kd |
        | E+A zipper | 3.12 | 1308 | Medium recruitment Kd |
        | E+E zipper | 4.05 | 11107 | Weak recruitment Kd |

        MOCU = Molecules of Equivalent Calibrated Units (fluorescence-calibrated).
        """)


# ============================================================
# Tab 4: Dynamic TNF-alpha Model (ODE)
# ============================================================
with tab4:
    st.header("Dynamic TNF-alpha Model (ODE)")
    st.markdown("""
    ODE-based dynamic simulation of a TNF-alpha sensing circuit.
    Unlike the paper's equilibrium model (Tab 3), this shows **time-dependent behavior**
    including transient responses, adaptation, and feedback dynamics.

    **Architecture:**
    ```
    TNF-alpha -> TNFR -> Kinase1 -> Kinase2 -> synTF -> IL-10
                           ^                             |
                           +---- negative feedback ------+
    ```
    *Note: Kinetic parameters are illustrative, not from the paper.*
    """)

    analysis = st.selectbox("Analysis type", [
        "Time Course",
        "Dose Response",
        "Feedback Comparison",
    ], key="tnf_analysis")

    if analysis == "Time Course":
        st.subheader("Time Course Simulation")
        pcol1, pcol2 = st.columns([1, 2])
        with pcol1:
            tnf_amp = st.slider("TNF-alpha (nM)", 0.0, 200.0, 80.0, key="tnf_amp")
            tnf_onset = st.slider("Onset (s)", 0.0, 100.0, 10.0, key="tnf_onset")
            tnf_dur = st.slider("Duration (s)", 10.0, 500.0, 190.0, key="tnf_dur")
            fb = st.slider("Feedback strength", 0.0, 3.0, 1.0, key="tnf_fb")
            t_end_tnf = st.slider("Total time (s)", 100, 1000, 400, key="tnf_tend")

        with pcol2:
            if st.button("Run Time Course", key="tnf_tc_run", type="primary"):
                results = run_tnf_model(
                    t_end=t_end_tnf, tnf_amplitude=tnf_amp,
                    tnf_onset=tnf_onset, tnf_duration=tnf_dur,
                    feedback_strength=fb,
                )

                fig = make_subplots(
                    rows=3, cols=1, shared_xaxes=True,
                    subplot_titles=("TNF-alpha Input", "Phosphorylation Cascade",
                                    "IL-10 Output"),
                    vertical_spacing=0.08,
                )

                fig.add_trace(go.Scatter(
                    x=results["t"], y=results["TNFa"],
                    name="TNF-alpha", line=dict(color="black", dash="dash"),
                ), row=1, col=1)

                cascade_species = [
                    ("pTNFR", "#1f77b4"),
                    ("pKinase1", "#ff7f0e"),
                    ("pKinase2", "#2ca02c"),
                    ("psynTF", "#d62728"),
                ]
                for name, color in cascade_species:
                    if name in results:
                        fig.add_trace(go.Scatter(
                            x=results["t"], y=results[name],
                            name=name, line=dict(color=color),
                        ), row=2, col=1)

                if "IL10" in results:
                    fig.add_trace(go.Scatter(
                        x=results["t"], y=results["IL10"],
                        name="IL-10", line=dict(color="#e377c2", width=3),
                    ), row=3, col=1)

                fig.update_layout(height=700, showlegend=True)
                fig.update_xaxes(title_text="Time (s)", row=3, col=1)
                for r in [1, 2, 3]:
                    fig.update_yaxes(title_text="nM", row=r, col=1)
                st.plotly_chart(fig, use_container_width=True)

    elif analysis == "Dose Response":
        st.subheader("TNF-alpha Dose Response")

        doses_str = st.text_input(
            "Doses (comma-separated nM)",
            "0, 5, 10, 20, 40, 60, 80, 120, 160, 200",
            key="tnf_doses",
        )

        if st.button("Run Dose Response", key="tnf_dr_run", type="primary"):
            doses = [float(x.strip()) for x in doses_str.split(",")]
            all_results = run_dose_response(doses=doses, t_end=500)

            ss_il10 = []
            for dose in doses:
                r = all_results[dose]
                if "IL10" in r:
                    vals = r["IL10"]
                    n = len(vals)
                    ss = np.mean(vals[int(0.8 * n):])
                    ss_il10.append(ss)
                else:
                    ss_il10.append(0)

            fig = make_subplots(rows=1, cols=2,
                                subplot_titles=("Dose-Response Curve",
                                                "Time Courses by Dose"))

            fig.add_trace(go.Scatter(
                x=doses, y=ss_il10, mode="lines+markers",
                name="Steady-state IL-10",
                line=dict(color="#e377c2", width=2), marker=dict(size=8),
            ), row=1, col=1)

            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
                      "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
                      "#bcbd22", "#17becf"]
            for i, dose in enumerate(doses):
                r = all_results[dose]
                if "IL10" in r:
                    fig.add_trace(go.Scatter(
                        x=r["t"], y=r["IL10"], name=f"{dose} nM",
                        line=dict(color=colors[i % len(colors)]),
                    ), row=1, col=2)

            fig.update_layout(height=450)
            fig.update_xaxes(title_text="TNF-alpha (nM)", row=1, col=1)
            fig.update_yaxes(title_text="IL-10 (nM)", row=1, col=1)
            fig.update_xaxes(title_text="Time (s)", row=1, col=2)
            fig.update_yaxes(title_text="IL-10 (nM)", row=1, col=2)
            st.plotly_chart(fig, use_container_width=True)

    elif analysis == "Feedback Comparison":
        st.subheader("Negative Feedback Comparison")

        if st.button("Run Feedback Comparison", key="tnf_fb_run", type="primary"):
            fb_results = run_feedback_comparison(t_end=500)

            fig = make_subplots(
                rows=2, cols=1, shared_xaxes=True,
                subplot_titles=("Phosphorylated synTF", "IL-10 Expression"),
                vertical_spacing=0.1,
            )

            colors_fb = {"no_feedback": "#d62728", "weak_feedback": "#ff7f0e",
                         "normal_feedback": "#2ca02c", "strong_feedback": "#1f77b4"}
            labels = {"no_feedback": "No feedback", "weak_feedback": "Weak (0.5x)",
                      "normal_feedback": "Normal (1.0x)", "strong_feedback": "Strong (2.0x)"}

            for key, r in fb_results.items():
                if "psynTF" in r:
                    fig.add_trace(go.Scatter(
                        x=r["t"], y=r["psynTF"], name=labels[key],
                        line=dict(color=colors_fb[key]),
                    ), row=1, col=1)
                if "IL10" in r:
                    fig.add_trace(go.Scatter(
                        x=r["t"], y=r["IL10"], name=labels[key],
                        line=dict(color=colors_fb[key]), showlegend=False,
                    ), row=2, col=1)

            fig.update_layout(height=600, showlegend=True)
            fig.update_xaxes(title_text="Time (s)", row=2, col=1)
            fig.update_yaxes(title_text="nM", row=1, col=1)
            fig.update_yaxes(title_text="nM", row=2, col=1)
            st.plotly_chart(fig, use_container_width=True)
