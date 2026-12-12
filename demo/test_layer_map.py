import re
import app, layer_map

M = layer_map.load_layers()


def test_alpha_matches_recipes():
    assert [round(M.alpha["M2"][l], 2) for l in range(0, 36, 6)] == [0.49, 0.90, 0.70, 0.20, 0.84, 0.43]
    assert [round(M.alpha["M2n"][l], 2) for l in range(0, 36, 6)] == [0.20, 0.75, 0.35, 0.23, 0.45, 0.30]
    assert set(M.alpha["B1"]) == {0.0} and set(M.alpha["B2"]) == {1.0}


def test_projection_stats_complete():
    assert len(M.stats) == 36 and all(list(s) == layer_map.MODULES for s in M.stats)
    assert abs(M.stats[0]["q_proj"]["rdm"] - 0.05802) < 1e-4


def test_svg_has_one_hover_column_per_layer_with_its_details():
    html = layer_map.render(M)
    cols = re.findall(r'<g class="col" tabindex="0" data-layer="(\d+)">', html)
    assert cols == [str(i) for i in range(36)]
    sixth = html.split('data-layer="6">')[1].split('data-layer="7">')[0]
    assert "Katman 6 · blok 6–11" in sixth and "M2 0.90" in sixth and "M2n 0.75" in sixth and "+0.9" in sixth and "+0.9*" not in sixth
    assert ":hover .info" in html


def test_ui_has_layer_map_tab():
    cfg = str(app.build_ui(app.load_data()).get_config_file())
    assert "Katman haritası" in cfg and 'data-layer=' in cfg
