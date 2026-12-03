"""Regression test for scene_block_metadata multi-chunk mapping.

Verifies that _build_user_prompt uses global blk_list indices (not chunk-local
indices) when looking up scene_block_metadata entries. Without the fix, chunk 2+
would incorrectly receive metadata from chunk 1.
"""

from modules.translation.llm.base import BaseLLMTranslation
from modules.utils.textblock import TextBlock


def _make_blk(text, xyxy=None):
    blk = TextBlock()
    blk.text = text
    if xyxy:
        blk.xyxy = xyxy
    return blk


def _build_prompt(chunk, metadata, global_offset=0):
    """Call _build_user_prompt with minimal mocks."""
    translator = type("Dummy", (), {
        "source_lang": "Japanese",
        "target_lang": "English",
        "custom_system_prompt": "",
        "_format_context": staticmethod(lambda ctx: ""),
    })()
    method = BaseLLMTranslation._build_user_prompt
    return method(translator, chunk, "", [], None, metadata, global_offset=global_offset)


def test_single_chunk_metadata_mapping():
    """All blocks in one chunk — keys should be block_0..block_N."""
    blocks = [_make_blk("A"), _make_blk("B"), _make_blk("C")]
    metadata = {
        "block_0": {"speaker": "speaker_A"},
        "block_1": {"speaker": "speaker_B"},
        "block_2": {"speaker": "speaker_C"},
    }
    prompt = _build_prompt(blocks, metadata, global_offset=0)
    assert "Speaker: speaker_A" in prompt
    assert "Speaker: speaker_B" in prompt
    assert "Speaker: speaker_C" in prompt


def test_two_chunks_metadata_mapping():
    """Two chunks — chunk 2 must use block_3..block_5, not block_0..block_2."""
    all_blocks = [_make_blk("A"), _make_blk("B"), _make_blk("C"),
                  _make_blk("D"), _make_blk("E"), _make_blk("F")]
    metadata = {
        "block_0": {"speaker": "speaker_A"},
        "block_1": {"speaker": "speaker_B"},
        "block_2": {"speaker": "speaker_C"},
        "block_3": {"speaker": "speaker_D"},
        "block_4": {"speaker": "speaker_E"},
        "block_5": {"speaker": "speaker_F"},
    }
    chunk1 = all_blocks[0:3]
    chunk2 = all_blocks[3:6]

    prompt1 = _build_prompt(chunk1, metadata, global_offset=0)
    assert "Speaker: speaker_A" in prompt1
    assert "Speaker: speaker_B" in prompt1
    assert "Speaker: speaker_C" in prompt1

    prompt2 = _build_prompt(chunk2, metadata, global_offset=3)
    # Critical: chunk 2 must get D/E/F metadata, NOT A/B/C
    assert "Speaker: speaker_D" in prompt2
    assert "Speaker: speaker_E" in prompt2
    assert "Speaker: speaker_F" in prompt2
    assert "Speaker: speaker_A" not in prompt2
    assert "Speaker: speaker_B" not in prompt2
    assert "Speaker: speaker_C" not in prompt2


def test_empty_blocks_global_indices():
    """Empty blocks shift global indices — metadata must follow."""
    # blk_list = [A, EMPTY, B, C, EMPTY, D]
    blk_a = _make_blk("A")
    blk_empty1 = _make_blk("")  # empty
    blk_b = _make_blk("B")
    blk_c = _make_blk("C")
    blk_empty2 = _make_blk("")  # empty
    blk_d = _make_blk("D")
    all_blocks = [blk_a, blk_empty1, blk_b, blk_c, blk_empty2, blk_d]

    # match_scene_metadata skips empty blocks, so VLM sees 4 blocks:
    # BLOCK 0=A, BLOCK 1=B, BLOCK 2=C, BLOCK 3=D
    # Fuzzy match maps back to blk_list indices: {0, 2, 3, 5}
    metadata = {
        "block_0": {"speaker": "speaker_A"},
        "block_2": {"speaker": "speaker_B"},
        "block_3": {"speaker": "speaker_C"},
        "block_5": {"speaker": "speaker_D"},
    }

    # Simulate batch_size=3: chunk1=[A,EMPTY,B], chunk2=[C,EMPTY,D]
    chunk1 = all_blocks[0:3]
    chunk2 = all_blocks[3:6]

    prompt1 = _build_prompt(chunk1, metadata, global_offset=0)
    assert "Speaker: speaker_A" in prompt1   # block_0
    assert "Speaker: speaker_B" in prompt1   # block_2

    prompt2 = _build_prompt(chunk2, metadata, global_offset=3)
    assert "Speaker: speaker_C" in prompt2   # block_3
    assert "Speaker: speaker_D" in prompt2   # block_5
    # Must NOT leak chunk1 metadata
    assert "Speaker: speaker_A" not in prompt2
    assert "Speaker: speaker_B" not in prompt2


def test_reading_order_swap_metadata():
    """After swap [A,B,C,D] -> [B,A,C,D], metadata follows new order."""
    blk_b = _make_blk("B")
    blk_a = _make_blk("A")
    blk_c = _make_blk("C")
    blk_d = _make_blk("D")
    all_blocks = [blk_b, blk_a, blk_c, blk_d]

    # VLM analyzes in new order: BLOCK 0=B, BLOCK 1=A, BLOCK 2=C, BLOCK 3=D
    metadata = {
        "block_0": {"speaker": "speaker_B"},
        "block_1": {"speaker": "speaker_A"},
        "block_2": {"speaker": "speaker_C"},
        "block_3": {"speaker": "speaker_D"},
    }

    chunk1 = all_blocks[0:2]  # [B, A]
    chunk2 = all_blocks[2:4]  # [C, D]

    prompt1 = _build_prompt(chunk1, metadata, global_offset=0)
    assert "Speaker: speaker_B" in prompt1
    assert "Speaker: speaker_A" in prompt1

    prompt2 = _build_prompt(chunk2, metadata, global_offset=2)
    assert "Speaker: speaker_C" in prompt2
    assert "Speaker: speaker_D" in prompt2
    assert "Speaker: speaker_B" not in prompt2
    assert "Speaker: speaker_A" not in prompt2
