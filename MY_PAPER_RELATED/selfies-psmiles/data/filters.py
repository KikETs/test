from __future__ import annotations

from dataclasses import dataclass

from common.repr_utils import selfies_roundtrip_ok
from data.canonical_labeler import CanonicalLabel


@dataclass(frozen=True)
class FilterResult:
    keep: bool
    reason: str | None


# NOTE:
# Linear homopolymer filtering is implemented as auditable heuristics in v1.
# If chemistry backends are available, this can be replaced with stricter graph checks.
def apply_scope_filters(
    label: CanonicalLabel,
    *,
    max_token_length: int = 512,
    require_selfies_validity: bool = True,
) -> FilterResult:
    if "." in label.canonical_target_psmiles:
        return FilterResult(False, "disconnected_components")

    if len(label.base_tokens) < 2:
        return FilterResult(False, "base_too_short")

    if len(label.base_tokens) > int(max_token_length):
        return FilterResult(False, "sequence_too_long")

    a, b = label.endpoint_pair
    if a == b:
        return FilterResult(False, "endpoint_pair_duplicate")

    if require_selfies_validity:
        ok, _, decoded = selfies_roundtrip_ok(label.canonical_target_psmiles)
        if not ok:
            return FilterResult(False, "selfies_roundtrip_invalid")
        # STRICT GRAPH CHECKS (added 2026-11-18). The original round-trip test only checked
        # that encoding/decoding raised no exception; it never compared structures.
        g_in = graph_key(label.canonical_psmiles)
        g_target = graph_key(label.canonical_target_psmiles)
        g_dec = graph_key(decoded)
        if g_in is None or g_target is None or g_dec is None:
            return FilterResult(False, "rdkit_parse_failed")
        if g_target != g_in:
            return FilterResult(False, "reconstruction_graph_mismatch")
        if g_dec != g_target:
            return FilterResult(False, "roundtrip_graph_mismatch")

    return FilterResult(True, None)


def graph_key(psmiles: str | None) -> str | None:
    """Canonical RDKit SMILES with endpoints as dummy atoms; None if RDKit cannot parse."""
    if not psmiles:
        return None
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(psmiles).replace("[*]", "*"))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)
