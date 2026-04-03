"""
ODE-based phosphorylation signaling network simulator.

Models phosphorylation/dephosphorylation reactions using Michaelis-Menten kinetics.
Based on the framework described in:
  Yang et al., "Engineering synthetic phosphorylation signaling networks in human cells"
  Science (2025) 387:74-81
"""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class MichaelisMenten:
    """Michaelis-Menten kinetic parameters."""
    vmax: float  # Maximum reaction rate (nM/s)
    km: float    # Michaelis constant (nM)

    def rate(self, substrate: float, enzyme: float) -> float:
        return self.vmax * enzyme * substrate / (self.km + substrate)


@dataclass
class PhosphorylationReaction:
    """A single phosphorylation or dephosphorylation reaction."""
    substrate_idx: int
    enzyme_idx: int
    product_idx: int
    kinetics: MichaelisMenten
    is_phosphorylation: bool = True


@dataclass
class HillFunction:
    """Hill function for cooperative binding / gene regulation."""
    vmax: float
    k_half: float  # Half-maximal concentration
    n: float        # Hill coefficient

    def rate(self, x: float) -> float:
        xn = max(x, 0) ** self.n
        return self.vmax * xn / (self.k_half ** self.n + xn)


@dataclass
class Species:
    """A molecular species in the network."""
    name: str
    initial_concentration: float = 0.0  # nM
    is_phosphorylated_form: bool = False
    degradation_rate: float = 0.0  # 1/s


@dataclass
class ExternalSignal:
    """Time-varying external input signal."""
    target_idx: int
    waveform: Callable[[float], float]  # t -> concentration


@dataclass
class GeneExpression:
    """Gene expression regulated by a phosphorylated species."""
    regulator_idx: int  # Index of the regulating (phosphorylated) species
    output_idx: int     # Index of the output protein species
    hill: HillFunction
    basal_rate: float = 0.0  # Basal expression rate (nM/s)


class PhosphoNetwork:
    """
    Phosphorylation signaling network simulator.

    Builds and simulates a system of ODEs representing phosphorylation cascades,
    feedback loops, and gene expression outputs.
    """

    def __init__(self):
        self.species: list[Species] = []
        self.reactions: list[PhosphorylationReaction] = []
        self.signals: list[ExternalSignal] = []
        self.gene_expressions: list[GeneExpression] = []
        self._conservation_pairs: list[tuple[int, int]] = []

    def add_species(self, name: str, initial_conc: float = 0.0,
                    is_phospho: bool = False, degradation: float = 0.0) -> int:
        idx = len(self.species)
        self.species.append(Species(name, initial_conc, is_phospho, degradation))
        return idx

    def add_kinase_substrate_pair(
        self,
        substrate_name: str,
        kinase_idx: int,
        phosphatase_idx: int,
        total_conc: float = 100.0,
        kinase_params: MichaelisMenten | None = None,
        phosphatase_params: MichaelisMenten | None = None,
    ) -> tuple[int, int]:
        """
        Add a substrate that can be phosphorylated by a kinase and
        dephosphorylated by a phosphatase. Enforces conservation law.

        Returns (unphospho_idx, phospho_idx).
        """
        if kinase_params is None:
            kinase_params = MichaelisMenten(vmax=1.0, km=10.0)
        if phosphatase_params is None:
            phosphatase_params = MichaelisMenten(vmax=0.5, km=10.0)

        unphospho = self.add_species(substrate_name, total_conc, is_phospho=False)
        phospho = self.add_species(f"p{substrate_name}", 0.0, is_phospho=True)

        self.reactions.append(PhosphorylationReaction(
            substrate_idx=unphospho,
            enzyme_idx=kinase_idx,
            product_idx=phospho,
            kinetics=kinase_params,
            is_phosphorylation=True,
        ))
        self.reactions.append(PhosphorylationReaction(
            substrate_idx=phospho,
            enzyme_idx=phosphatase_idx,
            product_idx=unphospho,
            kinetics=phosphatase_params,
            is_phosphorylation=False,
        ))

        self._conservation_pairs.append((unphospho, phospho))
        return unphospho, phospho

    def add_signal(self, target_idx: int, waveform: Callable[[float], float]):
        self.signals.append(ExternalSignal(target_idx, waveform))

    def add_gene_expression(
        self,
        regulator_idx: int,
        output_name: str,
        hill: HillFunction | None = None,
        basal_rate: float = 0.0,
        degradation: float = 0.01,
    ) -> int:
        if hill is None:
            hill = HillFunction(vmax=1.0, k_half=50.0, n=2.0)
        output_idx = self.add_species(output_name, 0.0, degradation=degradation)
        self.gene_expressions.append(GeneExpression(
            regulator_idx=regulator_idx,
            output_idx=output_idx,
            hill=hill,
            basal_rate=basal_rate,
        ))
        return output_idx

    def _build_odes(self):
        n = len(self.species)
        signal_map = {s.target_idx: s for s in self.signals}

        def dydt(t, y):
            dy = np.zeros(n)

            # Apply external signals (override concentration)
            for sig in self.signals:
                y[sig.target_idx] = sig.waveform(t)

            # Phosphorylation / dephosphorylation reactions
            for rxn in self.reactions:
                substrate = max(y[rxn.substrate_idx], 0)
                enzyme = max(y[rxn.enzyme_idx], 0)
                rate = rxn.kinetics.rate(substrate, enzyme)
                dy[rxn.substrate_idx] -= rate
                dy[rxn.product_idx] += rate

            # Gene expression
            for ge in self.gene_expressions:
                regulator = max(y[ge.regulator_idx], 0)
                production = ge.basal_rate + ge.hill.rate(regulator)
                dy[ge.output_idx] += production

            # Degradation
            for i, sp in enumerate(self.species):
                if sp.degradation_rate > 0:
                    dy[i] -= sp.degradation_rate * max(y[i], 0)

            # External signals: zero out derivative (concentration is forced)
            for sig in self.signals:
                dy[sig.target_idx] = 0.0

            return dy

        return dydt

    def simulate(self, t_span: tuple[float, float], dt: float = 0.1,
                 method: str = "RK45") -> dict:
        t_eval = np.arange(t_span[0], t_span[1], dt)
        y0 = np.array([sp.initial_concentration for sp in self.species])

        dydt = self._build_odes()
        sol = solve_ivp(dydt, t_span, y0, t_eval=t_eval, method=method,
                        max_step=dt, rtol=1e-6, atol=1e-9)

        results = {
            "t": sol.t,
            "success": sol.success,
            "message": sol.message,
        }
        for i, sp in enumerate(self.species):
            results[sp.name] = sol.y[i]

        return results

    def get_species_names(self) -> list[str]:
        return [sp.name for sp in self.species]

    def summary(self) -> str:
        lines = ["=== Phosphorylation Network Summary ==="]
        lines.append(f"Species ({len(self.species)}):")
        for i, sp in enumerate(self.species):
            tag = " [P]" if sp.is_phosphorylated_form else ""
            lines.append(f"  [{i}] {sp.name}{tag}  (init={sp.initial_conc:.1f} nM)")
        lines.append(f"\nReactions ({len(self.reactions)}):")
        for rxn in self.reactions:
            arrow = "→P" if rxn.is_phosphorylation else "→dP"
            sub = self.species[rxn.substrate_idx].name
            enz = self.species[rxn.enzyme_idx].name
            prod = self.species[rxn.product_idx].name
            lines.append(f"  {sub} --[{enz}]{arrow}--> {prod}")
        lines.append(f"\nSignals: {len(self.signals)}")
        lines.append(f"Gene expressions: {len(self.gene_expressions)}")
        return "\n".join(lines)
