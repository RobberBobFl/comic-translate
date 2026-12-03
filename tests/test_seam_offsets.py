import msgpack

from app.controllers.webtoons import WebtoonController


def make_ctrl(default_bounds, offsets=None):
    """Build a controller with fixed default chunk bounds and offsets."""
    c = WebtoonController(None)
    c._default_chunk_bounds = [tuple(b) for b in default_bounds]
    c._chunk_boundary_offsets = list(offsets) if offsets is not None else None
    return c


def test_chunk_ranges_sum_equals_total():
    # Default bounds: cuts at 6000 and 12000 on a 18000px image -> 3 chunks.
    bounds = [(0, 6000), (6000, 12000), (12000, 18000)]
    c = make_ctrl(bounds, [0, 0])
    ranges = c.compute_chunk_ranges(18000, [0, 0])
    assert ranges == bounds
    # Sum of chunk heights equals the total height (no loss / duplication).
    total = sum(e - s for s, e in ranges)
    assert total == 18000


def test_single_boundary_shifts_two_chunks():
    bounds = [(0, 6000), (6000, 12000), (12000, 18000)]
    c = make_ctrl(bounds, [0, 0])
    ranges = c.compute_chunk_ranges(18000, [200, 0])
    # Boundary 0 moved down 200px: chunk 0 grows, chunk 1 shrinks.
    assert ranges[0] == (0, 6200)
    assert ranges[1] == (6200, 12000)
    assert ranges[2] == (12000, 18000)
    assert sum(e - s for s, e in ranges) == 18000


def test_multiple_independent_boundaries():
    # 4 chunks (18000px), cuts at 6000, 12000.
    bounds = [(0, 6000), (6000, 12000), (12000, 18000)]
    c = make_ctrl(bounds, [0, 0])
    ranges = c.compute_chunk_ranges(18000, [150, -250])
    assert ranges[0] == (0, 6150)       # +150
    assert ranges[1] == (6150, 11750)    # 6000-150-250 = 5600 tall
    assert ranges[2] == (11750, 18000)   # -250
    assert sum(e - s for s, e in ranges) == 18000


def test_clamp_keeps_chunks_at_least_min():
    bounds = [(0, 6000), (6000, 12000), (12000, 18000)]
    c = make_ctrl(bounds, [0, 0])
    # Asking for +5000 must be clamped so chunk 1 keeps >= MIN_CHUNK_H (500).
    ranges = c.compute_chunk_ranges(18000, [5000, 0])
    heights = [e - s for s, e in ranges]
    assert all(h >= WebtoonController.MIN_CHUNK_H for h in heights)
    # And the boundary cannot pass the next default cut (chunk 1 still exists).
    assert ranges[1][0] < ranges[1][1]
    assert sum(e - s for s, e in ranges) == 18000


def test_rebuild_partition_no_loss_or_duplication():
    rng = __import__("numpy").random.default_rng(7)
    n_chunks = 5
    chunk_h = 6000
    default_bounds = [(i * chunk_h, (i + 1) * chunk_h) for i in range(n_chunks)]
    total = n_chunks * chunk_h
    c = make_ctrl(default_bounds, [0] * (n_chunks - 1))
    offsets = [int(rng.integers(-300, 300)) for _ in range(n_chunks - 1)]
    ranges = c.compute_chunk_ranges(total, offsets)

    # Build a synthetic stitched image tagged per-row by chunk index.
    np = __import__("numpy")
    pages = [np.full((chunk_h, 4), i + 1, dtype=np.uint8) for i in range(n_chunks)]
    stitched = np.concatenate(pages, axis=0)
    assert stitched.shape[0] == total

    slices = [stitched[s:e] for s, e in ranges]
    # Perfect partition: no gaps, no overlaps, total preserved.
    assert sum(e - s for s, e in ranges) == total
    reassembled = np.concatenate(slices, axis=0)
    assert np.array_equal(reassembled, stitched)
    assert len(slices) == n_chunks


def test_persistence_roundtrip_via_manifest():
    bounds = [(0, 6000), (6000, 12000), (12000, 18000)]
    c = make_ctrl(bounds, [120, -40])
    manifest = {
        "webtoon_default_chunk_bounds": c._default_chunk_bounds,
        "webtoon_chunk_boundary_offsets": c._chunk_boundary_offsets,
    }
    blob = msgpack.packb(manifest, use_bin_type=True)
    restored = msgpack.unpackb(blob, raw=False)

    c2 = WebtoonController(None)
    c2._default_chunk_bounds = restored["webtoon_default_chunk_bounds"]
    c2._chunk_boundary_offsets = restored["webtoon_chunk_boundary_offsets"]

    assert c2._chunk_boundary_offsets == [120, -40]
    # Restored controller produces identical chunk ranges.
    assert c2.compute_chunk_ranges(18000, c2._chunk_boundary_offsets) == \
        c.compute_chunk_ranges(18000, c._chunk_boundary_offsets)
