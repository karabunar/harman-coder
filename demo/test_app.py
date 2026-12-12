import app

D = app.load_data()


def test_pass_counts_match_report():
    assert {l: app.n_passed(D, l) for l in app.LABELS} == {"B1": 71, "B2": 46, "M2": 60, "M2n": 72}


def test_status_aligned_with_benchmark():
    ids = [t["task_id"] for t in D.tasks]
    assert len(ids) == 164
    for l in app.LABELS:
        assert len(D.code[l]) == 164 and len(D.status[l]) == 164
    # alignment is checked inside load_data (raises ValueError on mismatch); here: spot check
    assert D.tasks[0]["task_id"] == "HumanEval/0"


def test_choices_all_and_disagree():
    assert len(app.task_choices(D, False)) == 164
    dis = app.task_choices(D, True)
    assert len(dis) == 48 and all(0 < app.passes(D, i) < len(app.LABELS) for _, i in dis)


def test_choice_label():
    label, i = app.task_choices(D, False)[0]
    assert (label, i) == ("HumanEval/0 · yakin_iki_sayi_var_mi · 0/4 geçti", 0)


def test_headers():
    assert app.header(D, "M2n", 2) == "M2n ✅ geçti"
    assert app.header(D, "M2", 0) == "M2 ❌ AssertionError: plus mismatch"
    D.status["B1"][0], saved = ("timeout", ""), D.status["B1"][0]
    try:
        assert app.header(D, "B1", 0) == "B1 ❌ timeout"
    finally:
        D.status["B1"][0] = saved


def test_code_is_truncated_and_empty_marked():
    assert not any("\nif __name__" in c for l in app.LABELS for c in D.code[l])
    assert app.show_code("  \n") == "(boş çıktı)"


def test_task_view_shape():
    prompt, ref, panels = app.task_view(D, 2)
    assert prompt == D.tasks[2]["prompt"] and ref.startswith(prompt)
    assert [h.split()[0] for h, _ in panels] == app.LABELS


def test_filter_update_resets_value():
    u = app.filter_update(D, "Modeller ayrışıyor")
    assert len(u.choices) == 48 and u.value == app.task_choices(D, True)[0][1]


def test_build_ui():
    import gradio as gr
    assert isinstance(app.build_ui(D), gr.Blocks)


def test_panel_code_dedented_for_display():
    # gr.Code strips the first line's leading spaces; a body indented by 4 must be shown dedented as a whole
    assert app.show_code("    a = 1\n    if a:\n        b = 2\n") == "a = 1\nif a:\n    b = 2\n"
    _, _, panels = app.task_view(D, 0)
    assert panels[0][1].startswith("sayilar.sort()\nfor i in range(")


def test_syntax_error_line_refers_to_panel():
    # the parser counted lines of prompt + body + tests; the panel shows only the body
    assert app.header(D, "B1", 32) == "B1 ❌ SyntaxError: unterminated string literal (detected at line 26) (<unknown>, line 26)"
    # an error reported past the body is clamped to the body's last line (53 lines)
    assert app.header(D, "B2", 129) == "B2 ❌ IndentationError: expected an indented block after 'if' statement on line 53 (<unknown>, line 53)"


def test_filter_keeps_current_task_when_still_listed():
    assert app.filter_update(D, "Tümü", 5).value == 5
    assert app.filter_update(D, "Modeller ayrışıyor", 0).value == app.task_choices(D, True)[0][1]


def test_findings_do_not_overclaim_m2_vs_b1():
    assert "Bonferroni düzeltmesi sonrası anlamlı değil" in app.FINDINGS and "p = 0.043" in app.FINDINGS and "p = 0.004" in app.FINDINGS
    assert "M1" not in app.FINDINGS
