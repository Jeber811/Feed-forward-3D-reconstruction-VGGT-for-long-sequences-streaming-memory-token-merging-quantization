"""Anchor-protected token merging (ablation, off by default): env CAP_MERGE_PROTECT_MEM=1.

FastVGGT's token_merge_bipartite2d marks every token of image 0 as a merge destination, so the first frame is
never merged away. Chunked inference (ChunkWrapper) puts the memory frames (overlap + keyframes) first in each
chunk, and the chunk's Sim(3) fit uses exactly those frames. With CAP_MERGE_PROTECT_MEM=1 the first n_mem images
of every chunk get the same treatment as image 0 (all tokens are destinations, none are merged away).

Implementation: a copy of FastVGGT's token_merge_bipartite2d with one added line (the first N_DST[0] images are
marked as destinations right before the src/dst split). The third-party code itself is unchanged (THIRD_PARTY.lock).
The copy replaces the function both in merging.merge (pi3 path, pi3_merge_) and vggt.layers.attention (FastVGGT
path), so install() must run before the model is built. ChunkWrapper sets N_DST[0] = max(1, n_mem) per chunk.
"""
import inspect

N_DST = [1]  # number of leading images per forward that are never merged (1 = FastVGGT default)
_ANCHOR = "        rand_idx = idx_buffer_seq.reshape(1, -1, 1).argsort(dim=1)\n"
_ADDED = "        idx_buffer_seq[: tokens_per_img * max(1, min(_N_DST[0], num_imgs))] = -1  # protect memory frames\n"


def install():
    import merging.merge as mm
    import vggt.layers.attention as att

    src = inspect.getsource(mm.token_merge_bipartite2d)
    assert src.count(_ANCHOR) == 1, "FastVGGT merge code changed: protect_mem anchor not found"
    ns = dict(mm.__dict__)
    ns["_N_DST"] = N_DST
    exec(compile(src.replace(_ANCHOR, _ADDED + _ANCHOR), mm.__file__ + " [protect_mem]", "exec"), ns)
    fn = ns["token_merge_bipartite2d"]
    mm.token_merge_bipartite2d = fn
    att.token_merge_bipartite2d = fn
    print("[M] protect_mem: memory frames of each chunk are excluded from token merging", flush=True)
    return fn
