"""
Modular circuit design tool for synthetic phosphorylation networks.

Provides pre-built biological modules (kinases, phosphatases, receptors, etc.)
that can be wired together to create signaling circuits.
"""

from dataclasses import dataclass, field
from enum import Enum
from src.simulator import PhosphoNetwork, MichaelisMenten, HillFunction


class ModuleType(Enum):
    RECEPTOR = "receptor"
    KINASE = "kinase"
    PHOSPHATASE = "phosphatase"
    SCAFFOLD = "scaffold"
    TRANSCRIPTION_FACTOR = "transcription_factor"
    OUTPUT_GENE = "output_gene"


@dataclass
class BiologicalModule:
    """A reusable biological module for circuit design."""
    name: str
    module_type: ModuleType
    description: str
    default_concentration: float = 100.0  # nM
    kinase_vmax: float = 1.0
    kinase_km: float = 10.0
    phosphatase_vmax: float = 0.5
    phosphatase_km: float = 10.0


# Pre-built module library
MODULE_LIBRARY = {
    # Receptors
    "TNFR": BiologicalModule(
        "TNFR", ModuleType.RECEPTOR,
        "TNF receptor - senses TNF-alpha and activates downstream kinase",
        default_concentration=50.0,
        kinase_vmax=2.0, kinase_km=15.0,
    ),
    "EGFR": BiologicalModule(
        "EGFR", ModuleType.RECEPTOR,
        "EGF receptor - senses EGF and activates downstream signaling",
        default_concentration=50.0,
        kinase_vmax=3.0, kinase_km=20.0,
    ),
    "generic_receptor": BiologicalModule(
        "generic_receptor", ModuleType.RECEPTOR,
        "Generic receptor that senses an extracellular ligand",
        default_concentration=50.0,
    ),
    # Kinases
    "synKinase_fast": BiologicalModule(
        "synKinase_fast", ModuleType.KINASE,
        "Fast synthetic kinase - high vmax, low Km",
        default_concentration=100.0,
        kinase_vmax=5.0, kinase_km=5.0,
    ),
    "synKinase_slow": BiologicalModule(
        "synKinase_slow", ModuleType.KINASE,
        "Slow synthetic kinase - moderate activity",
        default_concentration=100.0,
        kinase_vmax=0.5, kinase_km=20.0,
    ),
    "synKinase_ultrasensitive": BiologicalModule(
        "synKinase_ultrasensitive", ModuleType.KINASE,
        "Ultrasensitive kinase with steep response curve",
        default_concentration=100.0,
        kinase_vmax=3.0, kinase_km=8.0,
    ),
    # Phosphatases
    "synPhosphatase_fast": BiologicalModule(
        "synPhosphatase_fast", ModuleType.PHOSPHATASE,
        "Fast synthetic phosphatase for quick signal termination",
        default_concentration=80.0,
        phosphatase_vmax=3.0, phosphatase_km=5.0,
    ),
    "synPhosphatase_slow": BiologicalModule(
        "synPhosphatase_slow", ModuleType.PHOSPHATASE,
        "Slow synthetic phosphatase for sustained signals",
        default_concentration=80.0,
        phosphatase_vmax=0.2, phosphatase_km=15.0,
    ),
    # Scaffold / adaptor
    "SH2_scaffold": BiologicalModule(
        "SH2_scaffold", ModuleType.SCAFFOLD,
        "SH2 domain scaffold - recruits kinase to phosphorylated substrate",
        default_concentration=50.0,
        kinase_vmax=2.0, kinase_km=10.0,
    ),
    # Transcription factors
    "synTF": BiologicalModule(
        "synTF", ModuleType.TRANSCRIPTION_FACTOR,
        "Synthetic transcription factor activated by phosphorylation",
        default_concentration=100.0,
    ),
    # Output genes
    "reporter_GFP": BiologicalModule(
        "reporter_GFP", ModuleType.OUTPUT_GENE,
        "GFP reporter gene",
    ),
    "cytokine_IL2": BiologicalModule(
        "cytokine_IL2", ModuleType.OUTPUT_GENE,
        "IL-2 cytokine output",
    ),
    "cytokine_IL10": BiologicalModule(
        "cytokine_IL10", ModuleType.OUTPUT_GENE,
        "IL-10 anti-inflammatory cytokine output",
    ),
}


@dataclass
class Wire:
    """A connection between two modules."""
    source: str       # Source module name
    target: str       # Target module name
    wire_type: str    # "phosphorylate", "dephosphorylate", "activate", "inhibit"
    strength: float = 1.0  # Relative strength multiplier


@dataclass
class CircuitDesign:
    """A complete circuit design ready for simulation."""
    name: str
    modules: dict[str, BiologicalModule] = field(default_factory=dict)
    wires: list[Wire] = field(default_factory=list)
    signal_name: str = ""
    signal_waveform: str = "step"  # "step", "pulse", "ramp", "oscillation"
    signal_amplitude: float = 100.0
    signal_params: dict = field(default_factory=dict)


class CircuitDesigner:
    """
    Interactive circuit designer that composes modules into a PhosphoNetwork.
    """

    def __init__(self):
        self.design = CircuitDesign(name="untitled")

    def new_circuit(self, name: str):
        self.design = CircuitDesign(name=name)

    def list_modules(self) -> dict[str, list[BiologicalModule]]:
        by_type: dict[str, list[BiologicalModule]] = {}
        for mod in MODULE_LIBRARY.values():
            key = mod.module_type.value
            by_type.setdefault(key, []).append(mod)
        return by_type

    def add_module(self, library_name: str, instance_name: str | None = None) -> str:
        if library_name not in MODULE_LIBRARY:
            raise ValueError(f"Unknown module: {library_name}. "
                             f"Available: {list(MODULE_LIBRARY.keys())}")
        mod = MODULE_LIBRARY[library_name]
        name = instance_name or library_name
        self.design.modules[name] = BiologicalModule(
            name=name,
            module_type=mod.module_type,
            description=mod.description,
            default_concentration=mod.default_concentration,
            kinase_vmax=mod.kinase_vmax,
            kinase_km=mod.kinase_km,
            phosphatase_vmax=mod.phosphatase_vmax,
            phosphatase_km=mod.phosphatase_km,
        )
        return name

    def wire(self, source: str, target: str, wire_type: str = "phosphorylate",
             strength: float = 1.0):
        # Allow signal name as source
        if (source not in self.design.modules
                and source != self.design.signal_name):
            raise ValueError(f"Source module '{source}' not in circuit")
        if (target not in self.design.modules
                and target != self.design.signal_name):
            raise ValueError(f"Target module '{target}' not in circuit")
        self.design.wires.append(Wire(source, target, wire_type, strength))

    def set_input_signal(self, name: str = "ligand", waveform: str = "step",
                         amplitude: float = 100.0, **params):
        self.design.signal_name = name
        self.design.signal_waveform = waveform
        self.design.signal_amplitude = amplitude
        self.design.signal_params = params

    def _make_waveform(self):
        amp = self.design.signal_amplitude
        wf = self.design.signal_waveform
        params = self.design.signal_params

        if wf == "step":
            t_on = params.get("t_on", 10.0)
            return lambda t, _a=amp, _t=t_on: _a if t >= _t else 0.0

        elif wf == "pulse":
            t_on = params.get("t_on", 10.0)
            t_off = params.get("t_off", 60.0)
            return lambda t, _a=amp, _on=t_on, _off=t_off: (
                _a if _on <= t <= _off else 0.0
            )

        elif wf == "ramp":
            t_start = params.get("t_start", 10.0)
            t_end = params.get("t_end", 60.0)
            return lambda t, _a=amp, _s=t_start, _e=t_end: (
                0.0 if t < _s else
                _a * min((t - _s) / (_e - _s), 1.0)
            )

        elif wf == "oscillation":
            period = params.get("period", 60.0)
            import numpy as np
            return lambda t, _a=amp, _p=period: (
                _a * 0.5 * (1 + np.sin(2 * np.pi * t / _p))
            )

        else:
            return lambda t, _a=amp: _a

    def build_network(self) -> PhosphoNetwork:
        """Convert the circuit design into a simulatable PhosphoNetwork."""
        net = PhosphoNetwork()
        species_map: dict[str, int] = {}
        phospho_map: dict[str, int] = {}

        # Step 1: Create species for each module
        for name, mod in self.design.modules.items():
            if mod.module_type == ModuleType.OUTPUT_GENE:
                continue  # handled later via gene expression
            idx = net.add_species(name, mod.default_concentration)
            species_map[name] = idx

        # Step 2: Add input signal
        if self.design.signal_name:
            sig_idx = net.add_species(self.design.signal_name, 0.0)
            species_map[self.design.signal_name] = sig_idx
            net.add_signal(sig_idx, self._make_waveform())

        # Default module for signal sources not in the module library
        _default_mod = BiologicalModule(
            "signal", ModuleType.RECEPTOR, "signal",
            kinase_vmax=2.0, kinase_km=10.0,
            phosphatase_vmax=0.5, phosphatase_km=10.0,
        )

        # Step 3: Process wires to create reactions
        for wire in self.design.wires:
            src_mod = self.design.modules.get(wire.source, _default_mod)
            tgt_mod = self.design.modules.get(wire.target, _default_mod)

            if wire.wire_type == "phosphorylate":
                kinase_idx = species_map[wire.source]
                # Find or create phosphatase for the target
                phosphatase_idx = self._find_phosphatase_for(
                    wire.target, species_map, net
                )
                kinase_params = MichaelisMenten(
                    vmax=src_mod.kinase_vmax * wire.strength,
                    km=src_mod.kinase_km,
                )
                phosphatase_params = MichaelisMenten(
                    vmax=tgt_mod.phosphatase_vmax,
                    km=tgt_mod.phosphatase_km,
                )
                unphos, phos = net.add_kinase_substrate_pair(
                    substrate_name=wire.target,
                    kinase_idx=kinase_idx,
                    phosphatase_idx=phosphatase_idx,
                    total_conc=tgt_mod.default_concentration,
                    kinase_params=kinase_params,
                    phosphatase_params=phosphatase_params,
                )
                # Update maps - use the wire target's phospho form
                phospho_key = f"p{wire.target}"
                species_map[phospho_key] = phos
                phospho_map[wire.target] = phos

            elif wire.wire_type == "dephosphorylate":
                # The source acts as phosphatase for the target
                if wire.target in phospho_map:
                    # Already has a phospho pair, add extra dephosphorylation
                    phospho_idx = phospho_map[wire.target]
                    dephos_idx = species_map[wire.source]
                    target_unphos_name = wire.target
                    # Find unphospho index
                    for pair in net._conservation_pairs:
                        if pair[1] == phospho_idx:
                            unphos_idx = pair[0]
                            break
                    else:
                        unphos_idx = species_map.get(wire.target, 0)
                    net.reactions.append(
                        __import__('src.simulator', fromlist=['PhosphorylationReaction'])
                        .PhosphorylationReaction(
                            substrate_idx=phospho_idx,
                            enzyme_idx=dephos_idx,
                            product_idx=unphos_idx,
                            kinetics=MichaelisMenten(
                                vmax=src_mod.phosphatase_vmax * wire.strength,
                                km=src_mod.phosphatase_km,
                            ),
                            is_phosphorylation=False,
                        )
                    )

            elif wire.wire_type == "activate":
                # Source's phosphorylated form activates target gene expression
                regulator_idx = phospho_map.get(wire.source, species_map.get(wire.source, 0))
                if tgt_mod.module_type == ModuleType.OUTPUT_GENE:
                    net.add_gene_expression(
                        regulator_idx=regulator_idx,
                        output_name=wire.target,
                        hill=HillFunction(vmax=wire.strength, k_half=50.0, n=2.0),
                        degradation=0.01,
                    )

            elif wire.wire_type == "inhibit":
                # Negative regulation - implemented as enhanced dephosphorylation
                if wire.target in phospho_map:
                    phospho_idx = phospho_map[wire.target]
                    inhibitor_idx = species_map.get(wire.source, 0)
                    for pair in net._conservation_pairs:
                        if pair[1] == phospho_idx:
                            unphos_idx = pair[0]
                            break
                    else:
                        unphos_idx = 0
                    from src.simulator import PhosphorylationReaction
                    net.reactions.append(PhosphorylationReaction(
                        substrate_idx=phospho_idx,
                        enzyme_idx=inhibitor_idx,
                        product_idx=unphos_idx,
                        kinetics=MichaelisMenten(
                            vmax=2.0 * wire.strength,
                            km=10.0,
                        ),
                        is_phosphorylation=False,
                    ))

        return net

    def _find_phosphatase_for(self, target: str, species_map: dict,
                              net: PhosphoNetwork) -> int:
        """Find an existing phosphatase wired to the target, or create a default."""
        for wire in self.design.wires:
            if wire.target == target and wire.wire_type == "dephosphorylate":
                return species_map.get(wire.source, 0)
        # Create a default background phosphatase
        name = f"bgPhos_{target}"
        if name not in species_map:
            idx = net.add_species(name, 50.0)
            species_map[name] = idx
            return idx
        return species_map[name]

    def get_design_summary(self) -> str:
        lines = [f"=== Circuit: {self.design.name} ==="]
        lines.append(f"\nModules ({len(self.design.modules)}):")
        for name, mod in self.design.modules.items():
            lines.append(f"  [{mod.module_type.value}] {name}: {mod.description}")
        lines.append(f"\nWires ({len(self.design.wires)}):")
        for w in self.design.wires:
            lines.append(f"  {w.source} --{w.wire_type}--> {w.target} (x{w.strength})")
        if self.design.signal_name:
            lines.append(f"\nInput: {self.design.signal_name} ({self.design.signal_waveform})")
        return "\n".join(lines)


# --- Preset circuit designs ---

def preset_simple_cascade() -> CircuitDesigner:
    """A simple 3-layer kinase cascade (MAPK-like)."""
    d = CircuitDesigner()
    d.new_circuit("Simple Kinase Cascade")
    d.add_module("generic_receptor", "Receptor")
    d.add_module("synKinase_fast", "Kinase1")
    d.add_module("synKinase_slow", "Kinase2")
    d.add_module("synTF", "TF")
    d.add_module("reporter_GFP", "GFP")
    d.add_module("synPhosphatase_slow", "Phos1")
    d.add_module("synPhosphatase_slow", "Phos2")
    d.add_module("synPhosphatase_fast", "Phos3")

    d.set_input_signal("ligand", "step", amplitude=100.0, t_on=10.0)
    d.wire("ligand", "Receptor", "phosphorylate", strength=1.0)
    d.wire("Phos1", "Receptor", "dephosphorylate")
    d.wire("Receptor", "Kinase1", "phosphorylate")
    d.wire("Phos2", "Kinase1", "dephosphorylate")
    d.wire("Kinase1", "Kinase2", "phosphorylate")
    d.wire("Phos3", "Kinase2", "dephosphorylate")
    d.wire("Kinase2", "TF", "phosphorylate")
    d.wire("TF", "GFP", "activate")
    return d


def preset_negative_feedback() -> CircuitDesigner:
    """Cascade with negative feedback for adaptation."""
    d = CircuitDesigner()
    d.new_circuit("Negative Feedback Cascade")
    d.add_module("generic_receptor", "Receptor")
    d.add_module("synKinase_fast", "Kinase")
    d.add_module("synTF", "TF")
    d.add_module("reporter_GFP", "GFP")
    d.add_module("synPhosphatase_slow", "BasalPhos")
    d.add_module("synPhosphatase_fast", "FeedbackPhos")

    d.set_input_signal("ligand", "step", amplitude=100.0, t_on=10.0)
    d.wire("ligand", "Receptor", "phosphorylate")
    d.wire("BasalPhos", "Receptor", "dephosphorylate")
    d.wire("Receptor", "Kinase", "phosphorylate")
    d.wire("BasalPhos", "Kinase", "dephosphorylate")
    d.wire("Kinase", "TF", "phosphorylate")
    d.wire("TF", "GFP", "activate")
    # Negative feedback: phosphorylated kinase enhances receptor dephosphorylation
    d.wire("Kinase", "Receptor", "inhibit")
    return d


def preset_tnf_tcell_controller() -> CircuitDesigner:
    """
    TNF-alpha sensing T cell cytokine controller.
    Based on the application example in Yang et al. (2025).
    """
    d = CircuitDesigner()
    d.new_circuit("TNF-alpha T Cell Controller")

    # Receptor layer
    d.add_module("TNFR", "TNFR")

    # Signal amplification cascade
    d.add_module("synKinase_ultrasensitive", "AmpKinase1")
    d.add_module("synKinase_fast", "AmpKinase2")

    # Signal integration
    d.add_module("SH2_scaffold", "Scaffold")
    d.add_module("synTF", "synTF")

    # Phosphatases (signal termination)
    d.add_module("synPhosphatase_slow", "Phos_basal")
    d.add_module("synPhosphatase_fast", "Phos_feedback")

    # Output
    d.add_module("cytokine_IL10", "IL10")

    # Input signal: TNF-alpha
    d.set_input_signal("TNFa", "pulse", amplitude=80.0, t_on=10.0, t_off=200.0)

    # Wiring
    d.wire("TNFa", "TNFR", "phosphorylate")
    d.wire("Phos_basal", "TNFR", "dephosphorylate")

    d.wire("TNFR", "AmpKinase1", "phosphorylate")
    d.wire("Phos_basal", "AmpKinase1", "dephosphorylate")

    d.wire("AmpKinase1", "AmpKinase2", "phosphorylate")
    d.wire("Phos_basal", "AmpKinase2", "dephosphorylate")

    d.wire("AmpKinase2", "synTF", "phosphorylate")
    d.wire("Phos_basal", "synTF", "dephosphorylate")

    d.wire("synTF", "IL10", "activate", strength=1.5)

    # Negative feedback: output suppresses upstream amplification
    d.wire("Phos_feedback", "AmpKinase1", "dephosphorylate")

    return d
