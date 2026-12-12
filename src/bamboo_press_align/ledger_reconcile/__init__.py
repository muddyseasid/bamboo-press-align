"""Scoped ledger reconciliation: system-determined correction scope and audit evidence."""

from bamboo_press_align.ledger_reconcile.contracts import (
    CORRECTED_COMPONENTS,
    EVIDENCE_SCHEMA,
    METHOD_FRONTIER_PARENT_RESTORE,
    METHOD_SCOPED_CHECKPOINT_REPLAY,
    CorrectionPlan,
    ReconciliationEvidence,
    ReconciliationScope,
    ReconciliationScopeItem,
)
from bamboo_press_align.ledger_reconcile.service import (
    LedgerReconcileService,
    compute_evidence_digest,
    verify_evidence_record,
)

#: Conventional alias for callers that name the subsystem after the business action.
ReconciliationService = LedgerReconcileService

__all__ = [
    "CORRECTED_COMPONENTS",
    "EVIDENCE_SCHEMA",
    "METHOD_FRONTIER_PARENT_RESTORE",
    "METHOD_SCOPED_CHECKPOINT_REPLAY",
    "CorrectionPlan",
    "LedgerReconcileService",
    "ReconciliationEvidence",
    "ReconciliationScope",
    "ReconciliationScopeItem",
    "ReconciliationService",
    "compute_evidence_digest",
    "verify_evidence_record",
]
