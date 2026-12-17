"""Deterministic Bidirectional Markovian Gauge Prefetcher & Half-Open DMA Scheduler."""

from .cuntz_birkhoff import (
    apply_cuntz_defect,
    birkhoff_contract_4,
    cuntz_defect_matrix,
)
from .dma_scheduler import (
    DmaReservation,
    HalfOpenDmaRing,
    conflicts_half_open,
    nested_period_compatible,
)
from .dual_tangent import (
    DualInt,
    project_lookahead_logits,
    top_k_experts,
)
from .sector import (
    Sector,
    classify_sector,
    count_sectors,
    det_cx_norm,
    pack_trit,
    pack_trits4,
    walsh4,
)

__all__ = [
    "DualInt",
    "DmaReservation",
    "HalfOpenDmaRing",
    "Sector",
    "apply_cuntz_defect",
    "birkhoff_contract_4",
    "classify_sector",
    "conflicts_half_open",
    "count_sectors",
    "cuntz_defect_matrix",
    "det_cx_norm",
    "nested_period_compatible",
    "pack_trit",
    "pack_trits4",
    "project_lookahead_logits",
    "top_k_experts",
    "walsh4",
]
