import pytest
import game.jigsaw as mod

CASES = [
    ("jgs_rotated_bounds", (1,)),
    ("jgs_swept_snap", (1,)),
    ("jgs_texture_barrier", (1,)),
    ("jgs_adjacency_complete", (1,)),
    ("jgs_atlas_refcount", (1,)),
    ("jgs_save_order", (1,)),
    ("jgs_jigsaw_graph", (1,)),
    ("load_jigsaw", (1,)),
    ("build_jigsaw", (1,)),
    ("snap_jigsaw", (1,)),
    ("validate_jigsaw", (1,)),
    ("metrics_jigsaw", (1,)),
    ("audit_jigsaw", (1,)),
    ("fallback_jigsaw", (1,)),
    ("determinism_jigsaw", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
