"""Association interface; no ownership heuristics implemented."""
from typing import Protocol
from .results import AssociationDecision, ComponentResult, PlateProposal, RunContext, VehicleDetection


class VehiclePlateAssociator(Protocol):
    def associate(self, vehicles: tuple[VehicleDetection, ...], plates: tuple[PlateProposal, ...],
                  context: RunContext) -> ComponentResult[tuple[AssociationDecision, ...]]:
        """Permit unassigned and ambiguous proposals; never manufacture ownership."""
        ...
