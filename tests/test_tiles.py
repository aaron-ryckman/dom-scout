import json
from unittest.mock import Mock

import pytest

from dom_scout.cdp import execute_action, extract_from_page, extract_tiled_from_page
from dom_scout.graph import extract_dom_graph, extract_tiled_dom_graphs
from dom_scout.types import DOMSnapshot


def _actions(tile):
    return [n for n in DOMSnapshot.from_dict(tile).nodes if n.is_act]


def test_widening_follows_visible_controls_and_precedes_invisible_ones():
    html = f"""
    <th bounding_box_rect="0,2200,50,30">Sort</th>
    <button>Hidden</button>
    <label bounding_box_rect="0,10,45,20">Updates<input type="checkbox" bounding_box_rect="0,10,10,10"></label>
    <i class="fa css search-icon SEARCH a1234" bounding_box_rect="0,0,32,32"></i>
    <span bounding_box_rect="0,0,40,20">Green</span>
    <li bounding_box_rect="0,0,90,20">{"x" * 81}</li>
    <img alt="Edit" bounding_box_rect="0,0,32,32">
    <div class="custom" bounding_box_rect="0,0,32,32"></div>
    <svg aria-label="Draw" bounding_box_rect="0,0,400,400"></svg>
    <img bounding_box_rect="0,0,400,400">
    <i class="invisible"></i>
    """
    legacy = extract_dom_graph(html)
    assert [n.tag for n in _actions(legacy)] == ["button", "input", "span"]
    tiles = extract_tiled_dom_graphs(html, tile_size=2)
    assert [[n.tag for n in _actions(t)] for t in tiles] == [
        ["input", "span"], ["label", "i"], ["li", "img"], ["div", "svg"], ["th", "button"]
    ]
    assert _actions(tiles[1])[1].text == "search icon"
    assert _actions(tiles[3])[1].text == "Draw"
    assert "Updates" in _actions(tiles[0])[0].ctx_text


def test_icon_nesting_and_fallback_label():
    html = """
    <button bounding_box_rect="1,1,40,40">
        <i class="nested" bounding_box_rect="1,1,20,20"></i>
        <svg role="img" class="next" bounding_box_rect="1,1,20,20"></svg>
    </button>
    <img alt="Provided" class="fallback" bounding_box_rect="1,1,20,20">
    <div bounding_box_rect="1,1,30,30">Chip<span> count</span></div>
    """
    actions = _actions(extract_tiled_dom_graphs(html)[0])
    assert [n.tag for n in actions] == ["button", "svg", "img", "div"]
    assert [n.text for n in actions] == ["", "next", "Provided", "Chip count"]


def test_disjoint_tiles_keep_context_and_token_caps():
    def tokenize(strings, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [list(map(ord, s)) for s in strings]}

    html = ("<h1>" + "h" * 40 + "</h1>") * 300
    html += "".join(f'<button backend_node_id="{i}">{"b" * 40}</button>' for i in range(530))
    tiles = extract_tiled_dom_graphs(html, max_tiles=2, tokenizer=tokenize)
    assert [tile["tile_idx"] for tile in tiles] == [0, 1]
    for i, tile in enumerate(tiles):
        assert tile["n_total_ranked"] == 530
        assert tile["n_act"] == 256 and tile["n_nodes"] == 512
        actions = _actions(tile)
        assert [n.act_idx for n in actions] == list(range(256))
        assert [int(n.backend_node_id) for n in actions] == list(range(i * 256, (i + 1) * 256))
        assert tile["nodes"][-1]["text_token_ids"] == [ord("b")] * 24
        assert tile["nodes"][-1]["ctx_token_ids"] == [ord("h")] * 32
    assert [tile["n_act"] for tile in extract_tiled_dom_graphs(html)] == [256, 256, 18]


@pytest.mark.parametrize("kwargs", [
    {"tile_size": 0}, {"tile_size": True}, {"tile_size": 257}, {"max_tiles": 0}, {"max_tiles": 1.5},
])
def test_invalid_tile_limits(kwargs):
    with pytest.raises(ValueError):
        extract_tiled_dom_graphs("<button>Go</button>", **kwargs)


def test_empty_tile_keeps_heading():
    tile, = extract_tiled_dom_graphs("<h2>Nothing here</h2>")
    assert not _actions(tile)
    assert tile["nodes"][0]["text"] == "Nothing here"


def test_tiled_capture_keeps_one_handle_map_in_flattened_action_order():
    page = Mock(_dom_scout_targets=None)
    capture = page.evaluate_handle.return_value
    els = [
        dict(tag="button", attrs={}, parent=-1, depth=0, t0=0, t1=0, bb=[1, 1, 30, 20])
        for _ in range(257)
    ]
    els[0]["bb"] = None
    capture.evaluate.return_value = json.dumps(dict(els=els, chunks=[], title="Controls", website="", url=""))
    tiles = extract_tiled_from_page(page)
    assert [t.n_act for t in tiles] == [256, 1]
    assert all(t.title == "Controls" for t in tiles)
    page.evaluate_handle.assert_called_once()
    assert capture.evaluate_handle.call_args.args[1] == [*range(1, 257), 0]
    capture.dispose.assert_called_once()
    targets = page._dom_scout_targets
    execute_action(page, "CLICK", 256)
    targets.get_property.assert_called_once_with("256")
    targets.get_property.return_value.as_element.return_value.click.assert_called_once_with(timeout=3000)
    with pytest.raises(ValueError):
        execute_action(page, "CLICK", 257)
    assert extract_from_page(page).n_act == 256
    targets.dispose.assert_called_once()
    with pytest.raises(ValueError):
        execute_action(page, "CLICK", 256)
