"""Exercise exclusions through real widgets, tab caching, writers and Excel."""

import subprocess
import sys
import textwrap
import unittest

from tests.support.paths import PROJECT_ROOT


class Step4ExclusionLifecycleTests(unittest.TestCase):
    def test_tab_exclusions_round_trip_and_batch_writer_preserves_missing_roi_slots(self):
        script = textwrap.dedent(
            """
            from pathlib import Path
            from tempfile import TemporaryDirectory
            import gc
            import threading
            import time
            from tkinter import ttk
            from unittest import mock
            import customtkinter as ctk
            import numpy as np
            from matplotlib.backend_bases import MouseEvent
            from openpyxl import load_workbook
            from PIL import ImageColor
            from aidas.services.step4_compiler import compile_step4_results
            from aidas.services.step4_results import STEP4_RESULTS_HEADERS, read_step4_measurements
            from aidas.steps import step4_analyze_isez as module
            from aidas.ui.theme import COLOR_PAIRS, apply_appearance_mode

            # Tk finalizers must stay on this owning thread, not the writer.
            gc.disable()
            ctk.set_appearance_mode('Light')
            root = ctk.CTk()
            root.withdraw()
            root.attributes('-alpha', 0.0)
            root.geometry('1100x800+10000+10000')
            frame = module.Step4Frame(root)
            frame.pack(fill='both', expand=True)
            callback_errors = []
            root.report_callback_exception = lambda *error: callback_errors.append(error)
            owner = threading.get_ident()
            worker_threads = []
            writer = frame._write_stack_output_files
            def write(*args, **kwargs):
                worker_threads.append(threading.get_ident())
                writer(*args, **kwargs)
            def wait_until(condition):
                deadline = time.monotonic() + 30
                while not condition():
                    assert time.monotonic() < deadline, 'Timed out building excluded ROI stacks'
                    root.update()
                    time.sleep(.002)
                root.update()
            def select_roi(index):
                frame._move_roi(index - frame.current_roi_idx)
            def save_roi(index):
                select_roi(index)
                frame.profile_clicks = [76.0, 100.0]
                frame._remember_current_roi_clicks()
                frame._auto_save_current_roi()
                assert frame.rois[index].suffix in frame.completed
                assert frame.current_roi_idx == index
            def tick_roi(index, *, double=False, process_events=True):
                if process_events:
                    root.update()
                cell = frame.ax_roi_grid._aidas_grid_cells[index]
                bounds = cell['exclude_box'].get_window_extent()
                event = MouseEvent(
                    'button_press_event', frame.canvas,
                    (bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2,
                    button=1, dblclick=double,
                )
                frame._on_profile_click(event)
                if process_events:
                    root.update()
            def click_table_cell(index, column='#0', *, process_events=True):
                table = frame.roi_table
                bounds = table.bbox(str(index), column)
                assert bounds, (index, column)
                x, y, width, height = bounds
                table.event_generate('<Button-1>', x=x + width // 2, y=y + height // 2)
                table.event_generate('<ButtonRelease-1>', x=x + width // 2, y=y + height // 2)
                if process_events:
                    root.update()
            def assert_table_checkbox(iid, state):
                image = frame._roi_checkbox_images[state]
                assert tuple(map(str, frame.roi_table.item(iid, 'image'))) == (str(image),)
            def assert_header_checkbox(state):
                image = frame._roi_checkbox_images[state]
                assert tuple(map(str, frame.roi_table.heading('#0', 'image'))) == (str(image),)
            def click_table_header():
                table = frame.roi_table
                x, y, width, _ = table.bbox('0', '#0')
                x += width // 2
                assert table.identify_region(x, y - 1) == 'heading'
                table.event_generate('<Button-1>', x=x, y=y - 1)
                table.event_generate('<ButtonRelease-1>', x=x, y=y - 1)
                root.update()
            samples = np.arange(450)
            profile = 100 + 200 * np.exp(-((samples - 88) / 8) ** 2)
            volume = np.repeat(profile[None, :, None], 3000, axis=2)
            try:
                with TemporaryDirectory() as temporary, \
                     mock.patch.object(module, 'load_oct_volume', return_value=volume), \
                     mock.patch.object(frame, '_warm_auto_detection_tools'), \
                     mock.patch.object(frame, '_open_automatic_profile_review'), \
                     mock.patch.object(frame, '_write_stack_output_files', side_effect=write), \
                     mock.patch.object(module.messagebox, 'showerror') as error, \
                     mock.patch.object(module.messagebox, 'showwarning') as warning:
                    directory = Path(temporary)
                    subject = directory / 'Control' / 'Subject_1'
                    paths = [subject / side / '_flat_LIGHT.hdr' for side in ('nasal', 'temporal')]
                    frame.rois = frame.rois[:3]
                    frame._open_batch_roi_tabs(paths)
                    root.deiconify()
                    wait_until(lambda: frame._batch_roi_selection is None)
                    tabs = frame.batch_roi_notebook.tabs()
                    exclusion_button = frame.roi_exclusion_button
                    assert exclusion_button.cget('text') == 'Exclude'
                    assert exclusion_button.cget('state') == 'normal'
                    assert exclusion_button.cget('fg_color') == COLOR_PAIRS['exclude']
                    def button_glyph():
                        return exclusion_button.cget('image').cget('light_image').getchannel('A').tobytes()
                    exclude_glyph = button_glyph()
                    assert frame.next_roi_button.cget('compound') == 'right'
                    assert frame.previous_roi_button.cget('compound') == 'left'
                    for button in (frame.previous_roi_button, frame.next_roi_button):
                        assert button.cget('fg_color') == COLOR_PAIRS['primary_soft']
                        assert button.cget('border_color') == COLOR_PAIRS['primary']
                        icon = button.cget('image')
                        for appearance, icon_color in zip(('light_image', 'dark_image'), COLOR_PAIRS['link']):
                            visible_colors = {rgba[:3] for _, rgba in icon.cget(appearance).getcolors() if rgba[3]}
                            assert visible_colors == {ImageColor.getrgb(icon_color)}

                    # All real ROIs start checked and included, even before a
                    # measurement is saved. Unchecking excludes the ROI.
                    assert frame.excluded_rois == set()
                    assert all(cell['exclude_tick'].get_visible()
                               for cell in frame.ax_roi_grid._aidas_grid_cells[:len(frame.rois)])
                    for iid, label in zip(frame.roi_table.get_children(), ('01', '02', '03'), strict=True):
                        assert_table_checkbox(iid, 'checked')
                        assert frame.roi_table.item(iid, 'values')[0] == label
                    assert frame.roi_table.column('Major', 'width') < 70
                    assert frame.roi_table.column('roi', 'width') < 50
                    assert frame.roi_table.heading('Round', 'text') == 'rrMCP/AR'

                    checked = frame._roi_checkbox_images['checked']
                    apply_appearance_mode('Dark', root=root, style=ttk.Style(root))
                    assert checked.get(7, 4) == ImageColor.getrgb(COLOR_PAIRS['surface_elevated'][1])
                    assert_table_checkbox('0', 'checked')
                    assert frame.roi_table.selection() == ('0',)
                    table = frame.roi_table
                    x, y, width, height = table.bbox('0', '#0')
                    start = x + (width - checked.width()) // 2
                    assert [px for px in range(x, x + width)
                            if table.identify_element(px, y + height // 2) == 'image'] == list(
                                range(start, start + checked.width()))

                    # A measured ROI remains reversible before stack creation.
                    save_roi(0)
                    first_result = frame.completed['01']
                    assert_header_checkbox('checked')
                    click_table_header()
                    assert frame.excluded_rois == {'01', '02', '03'}
                    assert frame._active_batch_roi_tab == tabs[0]
                    assert_header_checkbox('unchecked')
                    click_table_header()
                    assert frame.excluded_rois == set()
                    assert frame.completed['01'] is first_result
                    assert_header_checkbox('checked')
                    tick_roi(0)
                    assert frame.excluded_rois == {'01'}
                    assert_header_checkbox('mixed')
                    assert not frame.ax_roi_grid._aidas_grid_cells[0]['exclude_tick'].get_visible()
                    assert frame.completed['01'] is first_result
                    assert_table_checkbox('0', 'unchecked')
                    assert all(value == '' for value in frame.roi_table.item('0', 'values')[1:])
                    assert exclusion_button.cget('text') == 'Include'
                    assert exclusion_button.cget('fg_color') == COLOR_PAIRS['primary']
                    assert button_glyph() != exclude_glyph
                    frame.roi_table.focus_force()
                    root.update()
                    assert frame.roi_table.selection() == ('0',)
                    frame.roi_table.event_generate('<KeyPress-space>')
                    frame.roi_table.event_generate('<KeyRelease-space>')
                    root.update()
                    assert frame.excluded_rois == set()
                    assert frame.completed['01'] is first_result
                    assert frame.ax_roi_grid._aidas_grid_cells[0]['exclude_tick'].get_visible()
                    assert_table_checkbox('0', 'checked')
                    assert all(value not in ('', 'N/A') for value in frame.roi_table.item('0', 'values')[1:])
                    assert exclusion_button.cget('text') == 'Exclude'
                    assert exclusion_button.cget('fg_color') == COLOR_PAIRS['exclude']
                    assert button_glyph() == exclude_glyph
                    exclusion_button.invoke()
                    assert frame.excluded_rois == {'01'}
                    frame.next_roi_button.invoke()
                    root.update()
                    assert frame.current_roi_idx == 1
                    assert exclusion_button.cget('text') == 'Exclude'
                    click_table_cell(0, '#1')
                    assert frame.current_roi_idx == 0
                    assert frame.excluded_rois == {'01'}
                    assert exclusion_button.cget('text') == 'Include'
                    # A double-click arrives after a first click. It must not
                    # toggle a second time or open the zoom editor.
                    tick_roi(0, double=True)
                    assert frame.excluded_rois == {'01'}
                    assert frame._profile_zoom_dialog is None
                    save_roi(1)

                    assert all(value == '' for value in table.item('2', 'values')[1:])
                    frame.auto_detection_reviews['03'] = module.ProfileBoundaryDetection(
                        start=76, peak=88, end=100, confidence=0.9, accepted=False,
                        prominence=5.0, quadratic_r2=0.9, reason='Check the boundaries', extended_end_search=True,
                    )
                    frame._refresh_roi_list()
                    preview = frame._roi_overview_result(2)
                    assert preview is not None
                    expected = frame._result_metric_values(preview)
                    assert all(expected)
                    assert table.item('2', 'values') == ('03', *expected)
                    assert '03' not in frame.completed

                    # Excluding the last plot under review opens Temporal after the click.
                    frame.auto_detection_reviews['03'] = 'Check the boundaries'
                    frame._refresh_roi_list()
                    root.update()
                    assert table.item('2', 'tags') == ('roi_review',)
                    review_label, *review_values = table.item('2', 'values')
                    assert review_label == '03'
                    assert all(value == 'N/A' for value in review_values)
                    assert str(table.tag_configure('roi_review', 'background')) == COLOR_PAIRS['warning_soft'][1]
                    assert frame.build_stacks_button.cget('state') == 'disabled'
                    assert 'Confirm or exclude every plot marked for review' in frame._build_stack_tooltip.text
                    click_table_cell(2, '#1')
                    assert str(table.cget('style')) == 'Review.Step4ROI.Treeview', frame.current_roi_idx
                    assert ttk.Style(root).lookup(table.cget('style'), 'background', ('selected',)) == COLOR_PAIRS['warning'][1]
                    click_table_cell(1, '#1')
                    assert str(table.cget('style')) == 'Step4ROI.Treeview', frame.current_roi_idx
                    root.update()
                    assert frame._active_batch_roi_tab == tabs[0]
                    click_table_cell(2, process_events=False)
                    assert frame._active_batch_roi_tab == tabs[0]
                    assert frame.current_roi_idx == 1
                    assert frame.roi_table.selection() == ('1',)
                    assert_table_checkbox('2', 'unchecked')
                    assert '03' not in frame.completed
                    assert frame._all_rois_completed()

                    wait_until(lambda: frame._active_batch_roi_tab == tabs[1]
                               and frame._batch_roi_selection is None)
                    assert frame.excluded_rois == set()
                    assert all(cell['exclude_tick'].get_visible()
                               for cell in frame.ax_roi_grid._aidas_grid_cells[:len(frame.rois)])
                    assert frame.current_roi_idx == 0
                    tick_roi(0)
                    assert '01' not in frame.completed
                    save_roi(1)
                    save_roi(2)
                    root.update()
                    assert frame.batch_roi_notebook.select() == tabs[1]
                    frame.batch_roi_notebook.select(tabs[0])
                    wait_until(lambda: frame._batch_roi_selection is None)
                    assert frame.excluded_rois == {'01', '03'}
                    assert frame.current_roi_idx == 1
                    tick_roi(0)
                    assert frame.excluded_rois == {'03'}
                    assert frame.current_roi_idx == 1
                    assert frame.ax_roi_grid._aidas_grid_cells[0]['exclude_tick'].get_visible()
                    assert frame.completed['01'] is first_result
                    assert all(value not in ('', 'N/A') for value in frame.roi_table.item('0', 'values')[1:])
                    tick_roi(0)
                    assert frame.excluded_rois == {'01', '03'}
                    assert frame.build_stacks_button.cget('text') == 'Build Stack (2/2 ready to build)'
                    assert frame.build_stacks_button.cget('state') == 'normal'
                    assert frame.build_stacks_button.cget('fg_color') == COLOR_PAIRS['success_button']
                    assert frame._build_stack_tooltip.text == 'Build output stacks for every ready file.'

                    # Both real files are written on the worker, including
                    # missing excluded results in active and inactive tabs.
                    frame.build_stacks_button.invoke()
                    assert frame._stack_building
                    assert not frame._can_change_roi_exclusion()
                    assert exclusion_button.cget('state') == 'disabled'
                    click_table_cell(0, process_events=False)
                    assert frame.excluded_rois == {'01', '03'}
                    wait_until(lambda: not frame._stack_building)
                    assert all(state['complete'] for state in frame.batch_roi_tab_states.values())
                    assert frame._active_batch_roi_tab == tabs[0]
                    assert not frame._can_change_roi_exclusion()
                    assert exclusion_button.cget('state') == 'disabled'
                    tick_roi(0)
                    assert frame.excluded_rois == {'01', '03'}
                    assert worker_threads and all(thread != owner for thread in worker_threads)
                    expected = {}
                    for side, exclusions in (('nasal', {1, 3}), ('temporal', {1})):
                        output = subject / side
                        rows = read_step4_measurements(output / 'ROI_to_move_stck.tif')
                        assert [row[0] for row in rows] == [1, 2, 3]
                        for index, row in enumerate(rows, 1):
                            if index in exclusions:
                                assert row == [index] + [None] * 7
                            else:
                                assert isinstance(row[6], float)
                        workbook = load_workbook(output / 'rr_MCPAR.xlsx', data_only=True)
                        try:
                            saved = list(workbook.active.iter_rows(values_only=True))
                            assert saved[0] == STEP4_RESULTS_HEADERS
                            assert len(saved) == len(rows) + 1
                            for actual, expected_row in zip(saved[1:], rows):
                                assert actual[0] == expected_row[0]
                                for actual_value, expected_value in zip(actual[1:], expected_row[1:]):
                                    if expected_value is None:
                                        assert actual_value is None
                                    else:
                                        np.testing.assert_allclose(actual_value, expected_value, rtol=1e-14)
                        finally:
                            workbook.close()
                        expected[side] = [row[6] for row in rows]
                        assert frame._step4_outputs_complete(output)
                    workbook_path = directory / 'compiled.xlsx'
                    compile_step4_results(directory, workbook_path)
                    workbook = load_workbook(workbook_path, data_only=True)
                    try:
                        sheet = workbook['rrMCP-AR']
                        for side, column in (('nasal', 3), ('temporal', 4)):
                            for row, expected_value in enumerate(expected[side], 3):
                                actual = sheet.cell(row, column).value
                                if expected_value is None:
                                    assert actual is None
                                else:
                                    np.testing.assert_allclose(actual, expected_value, rtol=1e-14)
                        assert [sheet.cell(row, 2).value for row in range(3, 6)] == [1, 2, 3]
                    finally:
                        workbook.close()

                    # Restarting one file clears only that file's exclusions.
                    frame._restart_current_file()
                    assert frame.excluded_rois == set()
                    assert frame.completed == {}
                    assert not frame.batch_roi_tab_states[tabs[0]]['complete']
                    assert frame.batch_roi_tab_states[tabs[1]]['excluded_rois'] == {'01'}
                    frame.batch_roi_notebook.select(tabs[1])
                    wait_until(lambda: frame._batch_roi_selection is None)
                    assert frame.excluded_rois == {'01'}
                    assert frame._stack_build_complete
                    frame._clear_batch_roi_session()
                    assert frame.excluded_rois == set()
                    assert frame.batch_roi_tab_states == {}
                    error.assert_not_called()
                    warning.assert_not_called()
                    assert callback_errors == [], callback_errors
            finally:
                root.destroy()
                gc.collect()
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=PROJECT_ROOT,
            capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
