from __future__ import annotations

import inspect
from pathlib import Path
import queue
import threading
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest import mock

import customtkinter as ctk
from PIL import Image

from aidas.app import AboutDialog, SettingsDialog
from aidas.ui.feedback import _FeedbackWindow
from aidas.ui.result_preview import show_result_preview
from aidas.steps.step1_resize_raw import Step1Frame
from aidas.steps.step2_annotate import Step2BatchSegmentationSelectionPanel, Step2Frame
from aidas.steps.step3_flatten import (
    RBatchRunPanel,
    RBatchSelectionPanel,
    RBatchSelectionTable,
    RSetupWizard,
    Step3Frame,
)
from aidas.steps.step4_analyze_isez import Step4BatchROISelectionPanel
from aidas.ui.components import (
    AppButton,
    AppSplitButton,
    ProgressCircle,
    WorkflowHeader,
    WorkflowNavigation,
    WorkflowProgressStrip,
)
from aidas.ui.images import OwnedCTkImage
from aidas.ui.theme import (
    COLOR_PAIRS,
    CONTROLS,
    SHAPES,
    apply_appearance_mode,
    get_interface_mode,
    resolve_color,
    set_interface_mode,
)
from aidas.ui.windowing import synchronize_window_chrome
from aidas.utils.batch_ui import BatchTable
from aidas.utils.ui_utils import (
    ACTION_ICON_FILES,
    ACTION_ICON_SIZE,
    HoverToolTip,
    SidebarStepFrame,
    action_button,
    apply_app_icon_to,
    icon_action_button,
    load_action_icon,
)

from tests.support.paths import PROJECT_ROOT


class _StyleTarget:
    def __init__(self):
        self.options = {}

    def configure(self, **options):
        self.options.update(options)


class AppSplitButtonTests(unittest.TestCase):
    def test_action_and_dropdown_keep_independent_commands(self):
        try:
            root = ctk.CTk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        root.withdraw()
        action = mock.Mock()
        options = mock.Mock()
        split = AppSplitButton(root, text="Crop", command=action, options_command=options)

        split.action_button.invoke()
        action.assert_called_once_with()
        options.assert_not_called()
        split.options_button.invoke()
        action.assert_called_once_with()
        options.assert_called_once_with()

    def test_dropdown_keeps_balanced_padding_when_scaled_resized_and_disabled(self):
        try:
            root = ctk.CTk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        original_scale = ctk.ScalingTracker.widget_scaling
        try:
            root.attributes("-alpha", 0)
            root.geometry("900x400+0+0")
            split = AppSplitButton(
                root, text="Crop & Scale", command=lambda: None,
                options_command=lambda: None, variant="success",
            )
            split.pack(padx=20, pady=20)
            self.assertEqual(split.cget("fg_color"), "transparent")
            self.assertEqual(split.divider.winfo_manager(), "place")
            self.assertEqual(split.options_button.cget("text"), "")
            chevron = split.options_button.cget("image")
            self.assertIsInstance(chevron, OwnedCTkImage)
            self.assertEqual(chevron.cget("size"), (split.CHEVRON_SIZE,) * 2)
            for mode in ("light_image", "dark_image"):
                image = chevron.cget(mode)
                left, top, right, bottom = image.getbbox()
                self.assertEqual(left + right, image.width)
                self.assertEqual(top + bottom, image.height)
            for scale in (0.75, 1, 1.25, 1.5, 1.75, 2):
                ctk.set_widget_scaling(scale)
                for width in (198, 240):
                    split.configure(width=width)
                    for state in ("normal", "disabled", "normal"):
                        with self.subTest(scale=scale, width=width, state=state):
                            button = split.options_button
                            button.configure(state=state)
                            split.action_button.configure(state=state)
                            root.update()
                            fill_token = "success_button" if state == "normal" else "surface_subtle"
                            fill = COLOR_PAIRS[fill_token]
                            exterior = COLOR_PAIRS["surface"]
                            for segment in (split.action_button, button):
                                self.assertEqual(segment.cget("fg_color"), fill)
                                self.assertEqual(segment.cget("corner_radius"), SHAPES.corner_radius_md)
                            self.assertEqual(split.action_button.cget("background_corner_colors"),
                                             (exterior, fill, fill, exterior))
                            self.assertEqual(button.cget("background_corner_colors"),
                                             (fill, exterior, exterior, fill))
                            label = button._image_label
                            icon_size = round(button._apply_widget_scaling(split.CHEVRON_SIZE))
                            self.assertEqual(
                                (label.winfo_width(), label.winfo_height()),
                                (icon_size, icon_size),
                            )
                            left, top = label.winfo_x(), label.winfo_y()
                            right = button.winfo_width() - left - label.winfo_width()
                            bottom = button.winfo_height() - top - label.winfo_height()
                            self.assertLessEqual(abs(left - right), 1)
                            self.assertLessEqual(abs(top - bottom), 1)
                            self.assertGreater(min(left, top, right, bottom), 0)
                            self.assertEqual(
                                button.winfo_x() + button.winfo_width(),
                                split.winfo_width(),
                            )
                            self.assertLessEqual(abs(
                                split.divider.winfo_x() + split.divider.winfo_width() / 2
                                - button.winfo_x()
                            ), 1)
        finally:
            root.destroy()
            ctk.set_widget_scaling(original_scale)

    def test_split_button_uses_standard_large_control_height(self):
        signature = inspect.signature(AppSplitButton.__init__)
        self.assertEqual(signature.parameters["height"].default, CONTROLS.height_lg)
        self.assertEqual(AppSplitButton.DEFAULT_WIDTH, 198)
        self.assertEqual(AppSplitButton.SEGMENT_WIDTH, CONTROLS.height_lg)
        self.assertGreater(AppSplitButton.SEGMENT_WIDTH, CONTROLS.height_sm)

    def test_step1_uses_shared_split_button_component(self):
        source = inspect.getsource(Step1Frame._build_controls)
        split_start = source.index("self.crop_split_frame = AppSplitButton(")
        split_end = source.index("self.crop_split_frame.grid(")
        self.assertIn('variant="success"', source[split_start:split_end])
        self.assertIn("self.crop_split_frame.action_button", source)
        self.assertIn("self.crop_split_frame.options_button", source)


class PendingCallbackTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = ctk.CTk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(self.root.destroy)
        self.root.withdraw()

    def assert_no_callbacks_after_destroy(self, widget):
        commands = set(widget._tclCommands or ())
        widget.destroy()
        tkapp = self.root.tk
        for job in tkapp.call("after", "info"):
            script = tkapp.call("after", "info", job)[0]
            if isinstance(script, str):
                self.assertNotIn(script, commands)

    def _schedule_native_timer(self):
        # Executing a list once lets Tcl cache its first word as a command
        # object. Tkinter can then return an unhashable Tcl_Obj for that word.
        timer = self.root.tk.eval("""
            set cmd [list set ::timer_probe 1]
            {*}$cmd
            after 60000 $cmd
        """)
        self.addCleanup(self.root.tk.call, "after", "cancel", timer)
        return timer

    def test_hiding_tooltip_only_cancels_its_own_callbacks(self):
        tip = HoverToolTip(tk.Label(self.root), "Help")
        popup = tip.tipwindow = tk.Toplevel(self.root)
        popup.withdraw()
        ctk.CTkLabel(popup, text="Help")
        owned = popup.after(60000, lambda: None)
        other = self.root.after(60000, lambda: None)
        native = self._schedule_native_timer()

        tip._hide()

        self.assertFalse(popup.winfo_exists())
        pending = self.root.tk.call("after", "info")
        self.assertNotIn(owned, pending)
        self.assertIn(other, pending)
        self.assertIn(native, pending)

    def test_feedback_child_cleanup_leaves_native_timer_alone(self):
        dialog = _FeedbackWindow(self.root)
        dialog.withdraw()
        child = tk.Label(dialog)
        owned = child.after_idle(lambda: None)
        native = self._schedule_native_timer()

        dialog.destroy()

        pending = self.root.tk.call("after", "info")
        self.assertNotIn(owned, pending)
        self.assertIn(native, pending)

    def test_sidebar_destroyed_before_first_layout(self):
        frame = SidebarStepFrame(self.root)
        frame.build_standard_layout()
        self.assert_no_callbacks_after_destroy(frame)

    def test_dialog_closed_before_icon_and_caption_refresh(self):
        for kind in (tk.Toplevel, ctk.CTkToplevel):
            with self.subTest(window=kind):
                window = kind(self.root)
                window.withdraw()
                apply_app_icon_to(window)
                synchronize_window_chrome(window, background="#ffffff", foreground="#111111")
                self.assert_no_callbacks_after_destroy(window)


class ActionButtonConventionTests(unittest.TestCase):
    def test_variant_palettes_have_independent_options_and_live_colors(self):
        for variant, fill, hover, text, border in (
            ("primary", "primary", "primary_hover", "on_primary", "primary"),
            ("danger", "danger", "danger_hover", "on_primary", "danger"),
            ("success", "success_button", "success_hover", "on_success_button", "success_button"),
            ("warning", "warning", "warning_hover", "on_primary", "warning"),
            ("exclude", "exclude", "exclude_hover", "on_primary", "exclude"),
            ("ghost", None, "primary_soft", "text", "border"),
            ("secondary", "button", "button_hover", "text", "border_strong"),
            ("unknown", "button", "button_hover", "text", "border_strong"),
        ):
            with self.subTest(variant=variant):
                palette = AppButton._variant_palette(variant)
                self.assertIsNot(palette, AppButton._variant_palette(variant))
                if fill is None:
                    self.assertEqual(palette["fg_color"], "transparent")
                else:
                    self.assertIs(palette["fg_color"], COLOR_PAIRS[fill])
                self.assertIs(palette["hover_color"], COLOR_PAIRS[hover])
                self.assertIs(palette["text_color"], COLOR_PAIRS[text])
                self.assertIs(palette["border_color"], COLOR_PAIRS[border])

    def test_toplevel_icon_is_reapplied_after_ctk_initialization(self):
        source = inspect.getsource(apply_app_icon_to)

        self.assertIn('os.name == "nt"', source)
        self.assertLess(source.index("window.iconbitmap(ico)"), source.index("window.iconphoto(True, img)"))
        self.assertIn("window.after(250, apply_stored_icon)", source)

    def test_semantic_icons_share_one_color_icon_family(self):
        self.assertGreaterEqual(len(ACTION_ICON_FILES), 10)
        self.assertTrue(all(name.startswith("flat-color-icons--") for name in ACTION_ICON_FILES.values()))
        for filename in ACTION_ICON_FILES.values():
            with self.subTest(filename=filename):
                self.assertTrue((PROJECT_ROOT / "assets" / filename).is_file())

        self.assertEqual(
            ACTION_ICON_FILES["download"],
            "flat-color-icons--download.png",
        )

    def test_text_and_icon_only_helpers_share_one_icon_size(self):
        text_source = inspect.getsource(action_button)
        icon_source = inspect.getsource(icon_action_button)

        self.assertEqual(ACTION_ICON_SIZE, 20)
        self.assertIn('setdefault("compound", "left")', text_source)
        for factory in (action_button, icon_action_button):
            self.assertEqual(inspect.signature(factory).parameters["icon_size"].default, ACTION_ICON_SIZE)
        self.assertIn("button = AppButton(", text_source)
        self.assertIn('setdefault("width", CONTROLS.height_md)', icon_source)
        self.assertIn('setdefault("compound", "left")', icon_source)

    def test_close_and_cancel_actions_use_the_shared_x_badge(self):
        source = inspect.getsource(load_action_icon)

        self.assertIn('action in {"cancel", "close"}', source)
        self.assertIn("load_color_close_icon(owner, size=size)", source)

    def test_ctk_buttons_default_to_left_compound_when_they_have_icons(self):
        source = inspect.getsource(AppButton.__init__)
        self.assertIn('kwargs.setdefault("compound", "left")', source)

    def test_disabled_ctk_buttons_do_not_keep_actionable_semantic_colors(self):
        constructor_source = inspect.getsource(AppButton.__init__)
        configure_source = inspect.getsource(AppButton.configure)

        self.assertIn('options.get("state") == "disabled"', constructor_source)
        self.assertIn("self._disabled_palette()", constructor_source)
        self.assertIn('target_state == "disabled"', configure_source)
        self.assertIn("self._enabled_palette", configure_source)
        disabled_source = inspect.getsource(AppButton._disabled_palette)
        self.assertIn("_DISABLED_PALETTE", disabled_source)
        self.assertIn('"background_corner_colors"', disabled_source)
        self.assertIn("disabled_fill if corner == enabled_fill", disabled_source)
        self.assertEqual(AppButton._DISABLED_PALETTE["border_width"], SHAPES.border_width)


class ResponsiveWorkflowPanelTests(unittest.TestCase):
    def test_about_dialog_has_no_scrollable_container(self):
        source = inspect.getsource(AboutDialog.__init__)

        self.assertIn("content = ctk.CTkFrame(", source)
        self.assertNotIn("CTkScrollableFrame", source)
        self.assertIn("self.resizable(False, False)", source)
        self.assertNotIn("scrollbar_button_color", source)

    def test_about_dialog_uses_ok_and_has_a_native_classic_surface(self):
        constructor_source = inspect.getsource(AboutDialog.__init__)
        classic_source = inspect.getsource(AboutDialog._build_classic_about)

        self.assertIn('text="OK"', constructor_source)
        self.assertNotIn('text="Close"', constructor_source)
        self.assertNotIn("load_color_close_ctk_icon", constructor_source)
        self.assertNotIn("CustomTkinter {ctk.__version__}", constructor_source)
        self.assertNotIn("Â", constructor_source)
        self.assertIn('f"{APP_SUBTITLE} - Version {__version__}"', constructor_source)
        self.assertIn('self._presentation_mode == "Classic"', constructor_source)
        self.assertIn("ttk.Frame(", classic_source)
        self.assertIn('text="OK"', classic_source)
        self.assertNotIn("AppButton(", classic_source)
        self.assertNotIn("CustomTkinter {ctk.__version__}", classic_source)
        self.assertNotIn("Â", classic_source)
        self.assertIn('f"{APP_SUBTITLE} - Version {__version__}"', classic_source)

    def test_settings_owns_sdb_and_script_configuration(self):
        source = "\n".join(
            inspect.getsource(builder)
            for builder in (
                *(getattr(SettingsDialog, f"_build_{key}_page")
                  for key, _label in SettingsDialog.CATEGORIES),
                SettingsDialog._build_bright_pixel_setting,
                SettingsDialog._build_manual_segmentation_setting,
            )
        )

        for setting in (
            "sdb_default_vars", "bright_pixel_confirmation_var",
            "annotation_tutorial_var", "manual_segmentation_var",
            "auto_detection_vars", "_script_vars",
        ):
            self.assertIn(setting, source)
        self.assertIn("_refresh_r_script_choices(role)", source)
        self.assertIn("self.AUTO_DETECTION_FIELDS", source)
        self.assertNotIn('"R environment"', source)
        field_keys = {field[0] for field in SettingsDialog.AUTO_DETECTION_FIELDS}
        self.assertNotIn("step4_auto_savgol_polyorder", field_keys)
        self.assertIn("step4_auto_confidence_percent", field_keys)
        self.assertIn("step4_auto_consistency_tolerance", field_keys)
        field_labels = {field[1] for field in SettingsDialog.AUTO_DETECTION_FIELDS}
        for label in (
            "Start point minimum threshold",
            "Start point maximum threshold",
            "End point minimum threshold",
            "End point maximum threshold",
            "Consistency tolerance (samples)",
        ):
            self.assertIn(label, field_labels)
        self.assertNotIn('text="Save SDB defaults"', source)
        apply_source = inspect.getsource(SettingsDialog._apply_changes)
        self.assertIn('self._preferences.set("sdb_raw_width"', apply_source)
        self.assertIn("auto_detection_settings.items()", apply_source)
        self.assertIn("self._step3.select_r_script", apply_source)
        self.assertIn("self._set_appearance_command", apply_source)

    def test_settings_categories_cover_general_and_each_processing_configuration(self):
        self.assertEqual(
            dict(SettingsDialog.CATEGORIES),
            {
                "general": "General",
                "step1": "Step 1: SDB Parameters",
                "step2": "Step 2: Segmentation",
                "step3": "Step 3: R Scripts",
                "step4": "Step 4: ROI Analysis",
            },
        )
        self.assertEqual(len(SettingsDialog.CATEGORIES), 5)

    def test_classic_settings_appearance_state_uses_native_readonly_mode(self):
        dialog = SettingsDialog.__new__(SettingsDialog)
        dialog._classic_settings = True
        dialog.interface_menu = mock.Mock()
        dialog.appearance_menu = mock.Mock()

        dialog._sync_interface_controls("Classic", "Dark")
        dialog.appearance_menu.configure.assert_called_with(state="disabled")

        dialog.appearance_menu.reset_mock()
        dialog._sync_interface_controls("Modern", "Dark")
        dialog.appearance_menu.configure.assert_called_with(state="readonly")

    def test_settings_compacts_long_r_script_names(self):
        filename = "RAW_OCT_PROCESSING_2023_09SEP-05_WSU_noHypoDenseBand_EA_edited.R"
        compact = SettingsDialog._compact_script_name(filename)

        self.assertLessEqual(len(compact), 48)
        self.assertIn("…", compact)
        self.assertTrue(compact.endswith("edited.R"))

    def test_step3_sidebar_restores_r_setup_without_script_configuration(self):
        source = inspect.getsource(Step3Frame._build_ui)

        self.assertNotIn('add_sidebar_section("R Scripts"', source)
        self.assertIn('"Set up R and packages…"', source)
        self.assertIn("self._open_r_setup_wizard", source)
        self.assertNotIn("_build_r_script_selector", source)
        selection_source = inspect.getsource(Step3Frame._selected_r_script_path)
        self.assertIn('"r_main_script_path"', selection_source)
        self.assertIn('"r_output_script_path"', selection_source)

    def test_step3_tutorial_has_light_and_dark_versions(self):
        render_source = inspect.getsource(Step3Frame._render_tutorial)
        conversion_source = inspect.getsource(Step3Frame._tutorial_image_for_appearance)
        refresh_source = inspect.getsource(Step3Frame.refresh_appearance)

        self.assertIn("_tutorial_image_for_appearance", render_source)
        self.assertIn('COLOR_PAIRS["surface"]', render_source)
        self.assertIn('resolve_color(COLOR_PAIRS["text"], "Dark")', conversion_source)
        self.assertIn("neutral_result", conversion_source)
        self.assertIn("pale_colored", conversion_source)
        self.assertIn("self._render()", refresh_source)

    def test_step3_results_use_a_clickable_temporal_nasal_grid(self):
        ui_source = inspect.getsource(Step3Frame._build_ui)
        grid_source = inspect.getsource(Step3Frame._render_result_grid)
        preview_source = inspect.getsource(show_result_preview)

        self.assertNotIn('text="View"', ui_source)
        self.assertIn("RESULT_SIDE_ORDER", grid_source)
        self.assertIn("RESULT_IMAGE_ROWS", grid_source)
        self.assertIn("_open_result_zoom", grid_source)
        self.assertIn("groups=groups", grid_source)
        self.assertIn("ResultGridCanvas", grid_source)
        self.assertIn("on_open_folder=self._open_result_directory", grid_source)
        self.assertIn('label.bind("<Button-1>"', preview_source)

    def test_step3_batch_selector_omits_redundant_top_description(self):
        source = inspect.getsource(RBatchSelectionPanel._build_ui)

        self.assertNotIn("AIDaS will search the selected folder", source)
        self.assertNotIn("Review the nasal and temporal folders", source)

    def test_step1_reset_uses_configurable_sdb_defaults(self):
        source = inspect.getsource(Step1Frame._set_default_import_params)

        self.assertIn("self.default_raw_width", source)
        self.assertIn("self.default_raw_height", source)
        self.assertIn("self.default_raw_offset", source)

    def test_step1_exclude_saved_filter_is_above_the_directory_buttons(self):
        source = inspect.getsource(Step1Frame._build_controls)

        header_start = source.index("parent_dir_header = ttk.Frame(sdb)")
        parent_label = source.index('text="Parent dir:"')
        exclude_filter = source.index("self.exclude_saved_outputs_checkbox")
        directory_controls = source.index("dir_frame, self.sdb_dir_entry, dir_buttons")
        header_source = source[header_start:directory_controls]
        self.assertLess(parent_label, exclude_filter)
        self.assertLess(exclude_filter, directory_controls)
        self.assertIn('ttk.Label(parent_dir_header, text="Parent dir:")', header_source)
        self.assertIn("parent_dir_header,\n            text=", header_source)
        self.assertIn('pack(side="left", padx=(4, 0))', header_source)

    def test_step1_canvas_actions_and_navigation_share_the_toolbar_style(self):
        try:
            root = ctk.CTk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        root.withdraw()
        with mock.patch.object(Step1Frame, "refresh_sdb_list"):
            frame = Step1Frame(root)
        for panel in (frame.canvas_toolbar, frame.canvas_actions, frame.canvas_navigation):
            self.assertEqual(panel.cget("style"), "AIDaS.ContentHeader.TFrame")
        frame.undo_crop_btn.configure(state="normal")
        self.assertEqual(frame.undo_crop_btn.cget("fg_color"), COLOR_PAIRS["primary"])

    def test_workflow_handoff_buttons_share_the_success_variant(self):
        step1_source = inspect.getsource(Step1Frame._build_controls)
        step2_source = inspect.getsource(Step2Frame._build_controls)
        step3_source = inspect.getsource(Step3Frame._build_ui)

        step1_handoff = step1_source[step1_source.index("self.batch_segment_cropped_btn = AppButton(") :]
        step2_handoff = step2_source[step2_source.index("self.continue_to_step3_button = AppButton(") :]
        step3_handoff = step3_source[step3_source.index("self.continue_to_step4_button = AppButton(") :]
        self.assertIn('variant="success"', step1_handoff.split(".pack(", 1)[0])
        self.assertIn('variant="success"', step2_handoff.split(".grid(", 1)[0])
        self.assertIn('variant="success"', step3_handoff.split(".pack(", 1)[0])
        self.assertIn('"flat-color-icons--right.png"', step1_source)
        self.assertIn('"flat-color-icons--right.png"', step2_source)
        self.assertIn('"flat-color-icons--right.png"', step3_source)

    def test_fovea_prompt_uses_rounded_buttons_and_dpi_aware_icons(self):
        source = inspect.getsource(Step2Frame._collect_folder_fovea_lines)

        self.assertEqual(source.count("= AppButton("), 4)
        self.assertIn('variant="success"', source)
        self.assertIn('tint=COLOR_PAIRS["on_primary"]', source)
        self.assertEqual(source.count("load_ctk_image("), 1)
        self.assertNotIn("load_color_close_ctk_icon", source)
        self.assertIn('variant="danger"', source)
        self.assertNotIn("btn_cancel = action_button(", source)
        self.assertNotIn("btn_skip = action_button(", source)
        self.assertNotIn("btn_set = action_button(", source)
        self.assertNotIn("btn_skip", source)
        self.assertIn('text="Set Fovea"', source)
        self.assertIn('text="Temporal"', source)
        self.assertIn('text="Nasal"', source)

    def test_fovea_and_side_prompts_are_required_in_sequence(self):
        source = inspect.getsource(Step2Frame._collect_folder_fovea_lines)

        fovea_wait = source.index("self.wait_variable(next_var)")
        side_prompt = source.index("show_side_stage(index, path)", fovea_wait)
        side_wait = source.index("self.wait_variable(next_var)", fovea_wait + 1)
        self.assertLess(fovea_wait, side_prompt)
        self.assertLess(side_prompt, side_wait)
        self.assertNotIn('next_var.set("skip")', source)
        self.assertIn("if side not in {IMAGE_SIDE_TEMPORAL, IMAGE_SIDE_NASAL}", source)

    def test_step3_r_download_uses_the_download_action(self):
        source = inspect.getsource(RSetupWizard._render_page)
        start = source.index("self.r_auto_install_button = action_button(")
        block = source[start : source.index("self.r_auto_install_button.pack", start)]

        self.assertIn('"download"', block)
        self.assertNotIn('"package"', block)

    def test_step3_batch_limits_use_large_numeric_steppers_and_core_wording(self):
        source = inspect.getsource(RBatchSelectionPanel._build_ui)

        self.assertEqual(source.count("NativeNumericSpinbox("), 1)
        self.assertNotIn("ttk.Spinbox(", source)
        self.assertIn('text="Batch size:"', source)
        self.assertNotIn('text="Timeout per script (min):"', source)

    def test_step2_omits_the_automatic_fallback_core_controls(self):
        source = inspect.getsource(Step2BatchSegmentationSelectionPanel._build_ui)

        self.assertNotIn("NativeNumericSpinbox(", source)
        self.assertNotIn("Maximum Step 2 cores for GPU fallback", source)
        self.assertNotIn("core_limit_var", source)
        self.assertNotIn("core_budget_var", source)
        self.assertNotIn("ai_device_status_var", source)
        self.assertNotIn("CPU reserved", source)

    def test_batch_panels_reserve_the_footer_before_the_flexible_table(self):
        panel_footers = (
            (Step2BatchSegmentationSelectionPanel, "run_box"),
            (RBatchSelectionPanel, "run_box"),
            (RBatchRunPanel, "summary_row"),
            (Step4BatchROISelectionPanel, "run_box"),
        )
        for panel_class, footer_name in panel_footers:
            with self.subTest(panel=panel_class.__name__):
                source = inspect.getsource(panel_class._build_ui)
                self.assertIn(f'{footer_name}.pack(side="bottom", fill="x"', source)
                footer_assignment = f"self.action_footer = {footer_name}"
                self.assertIn(footer_assignment, source)
                self.assertLess(source.index(footer_assignment), source.index("self.table_host ="))

    def test_step3_run_footer_reserves_horizontal_space_for_actions(self):
        source = inspect.getsource(RBatchRunPanel._build_ui)

        self.assertLess(
            source.index('action_box.pack(side="right"'),
            source.index('self.summary_label.pack(side="left"'),
        )
        self.assertIn('summary_row.bind("<Configure>", self._resize_summary_footer', source)

    def test_step3_batch_table_only_shows_horizontal_scroll_for_overflow(self):
        table = RBatchSelectionTable.__new__(RBatchSelectionTable)
        table.xscroll = mock.Mock()
        table.tree = mock.Mock()
        table._xscroll_visible = False
        table._xscroll_after_id = None
        table._manual_column_widths = None
        table._horizontal_chrome_width = 4

        # Tk's fractional callback controls only the thumb and cannot reveal
        # the bar while automatic sizing is settling.
        table._on_xscroll("0.0", "1.0")
        table.xscroll.set.assert_called_once_with("0.0", "1.0")
        table.xscroll.grid.assert_not_called()
        table._on_xscroll("0.0", "0.75")
        table.xscroll.grid.assert_not_called()

        widths = {"#0": 40, "folder": 800, "status": 218, "inputs": 66}
        table.tree.column.side_effect = lambda column, option: widths[column]
        table.tree.winfo_width.return_value = 1000

        # Automatic path overflow is clipped inside Folder without a scrollbar.
        table._sync_xscroll_visibility()
        table.xscroll.grid.assert_not_called()

        # A real user-resize baseline enables the bar from integer width math.
        table._manual_column_widths = dict(widths)
        table._sync_xscroll_visibility()
        table.xscroll.grid.assert_called_once_with(row=1, column=0, sticky="ew")

        # Exact fit (996 usable pixels plus four pixels of chrome) hides it.
        widths["folder"] = 672
        table._sync_xscroll_visibility()
        table.xscroll.grid_remove.assert_called_once_with()
        table.tree.xview_moveto.assert_called_once_with(0.0)

    def test_step3_batch_table_caches_theme_chrome_before_manual_overflow(self):
        table = RBatchSelectionTable.__new__(RBatchSelectionTable)
        table.tree = mock.Mock()
        table._manual_column_widths = None
        table._horizontal_chrome_width = None
        widths = {"#0": 40, "folder": 672, "status": 218, "inputs": 66}
        table.tree.column.side_effect = lambda column, option: widths[column]
        table.tree.winfo_reqwidth.return_value = 1000

        self.assertEqual(table._tree_horizontal_chrome_width(), 4)

        # During overflow Tk may clamp reqwidth, but the calibrated value stays.
        table._manual_column_widths = dict(widths)
        widths["folder"] += 300
        self.assertEqual(table._tree_horizontal_chrome_width(), 4)

    def test_step3_batch_table_uses_viewport_not_folder_text_for_default_width(self):
        fit_source = inspect.getsource(RBatchSelectionTable._fit_columns_to_content)
        folder_source = inspect.getsource(RBatchSelectionTable._expand_folder_to_view)

        self.assertNotIn("_measure_text(folder)", fit_source)
        self.assertIn("_folder, status, inputs", fit_source)
        self.assertIn('self.tree.heading("status", "text")', fit_source)
        self.assertIn('self.tree.heading("inputs", "text")', fit_source)
        self.assertIn("self._status_width_values", fit_source)
        self.assertIn("self.MAX_PROGRESS_VALUE", fit_source)
        self.assertIn("padding=self.HEADING_WIDTH_PADDING", fit_source)
        self.assertGreaterEqual(RBatchSelectionTable.HEADING_WIDTH_PADDING, 30)
        self.assertIn("view_width - non_folder_width - chrome_width", folder_source)
        self.assertIn('self.tree.column("folder", width=desired_folder_width)', folder_source)

    def test_step3_batch_table_preserves_user_column_resizing(self):
        finish_source = inspect.getsource(RBatchSelectionTable._finish_column_resize)
        release_source = inspect.getsource(RBatchSelectionTable._on_tree_button_release)
        fit_source = inspect.getsource(RBatchSelectionTable._fit_columns_to_content)
        update_source = inspect.getsource(RBatchRunPanel.update_folder)

        self.assertIn("self.after_idle(self._finish_column_resize)", release_source)
        self.assertIn("current_widths != start_widths", finish_source)
        self.assertIn("self._manual_column_widths = current_widths", finish_source)
        self.assertIn("if self._manual_column_widths is not None:", fit_source)
        self.assertNotIn("_fit_columns_to_content", update_source)

    def test_step3_status_width_samples_cover_every_r_progress_label(self):
        progress_labels = {
            label for _percent, label in Step3Frame.R_PROGRESS_BY_STEP.values()
        }

        self.assertTrue(
            progress_labels.issubset(set(RBatchSelectionTable.STATUS_WIDTH_VALUES))
        )
        run_source = inspect.getsource(RBatchRunPanel._build_ui)
        self.assertIn("RBatchSelectionTable.RUN_STATUS_WIDTH_VALUES", run_source)

    def test_step3_run_footer_uses_cancel_and_pause_actions(self):
        source = inspect.getsource(RBatchRunPanel._build_ui)

        self.assertNotIn('f"Timeout:', source)
        self.assertNotIn('"Progress and logs update', source)
        self.assertIn('text="Cancel"', source)
        self.assertIn('text="Pause"', source)
        self.assertIn('variant="danger"', source)
        self.assertIn('variant="warning"', source)

    def test_step3_second_script_schedule_defaults_to_parallel(self):
        source = inspect.getsource(RBatchSelectionPanel._build_ui)

        self.assertIn(
            "tk.StringVar(value=self.step_frame.R_OUTPUT_MODE_PARALLEL)",
            source,
        )
        self.assertIn('text="Parallel (default)"', source)
        self.assertIn('text="Sequential"', source)

    def test_step3_run_summary_wraps_to_the_space_left_by_actions(self):
        panel = RBatchRunPanel.__new__(RBatchRunPanel)
        panel.action_box = mock.Mock()
        panel.action_box.winfo_reqwidth.return_value = 260
        panel.summary_label = mock.Mock()
        panel.summary_label.cget.return_value = 480

        panel._resize_summary_footer(type("Event", (), {"width": 520})())

        panel.summary_label.configure.assert_called_once_with(wraplength=244)

        panel.summary_label.reset_mock()
        panel._resize_summary_footer(type("Event", (), {"width": 300})())
        panel.summary_label.configure.assert_called_once_with(wraplength=120)

    def test_workflow_status_bars_align_to_their_content_margins(self):
        layout_source = inspect.getsource(SidebarStepFrame.build_standard_layout)
        self.assertIn("(content_padding[0], content_padding[2])", layout_source)

    def test_workflow_status_text_has_an_internal_left_inset(self):
        source = inspect.getsource(SidebarStepFrame.add_status_bar)

        self.assertIn("padx=LAYOUT.space_sm", source)


class WorkflowNavigationTests(unittest.TestCase):
    def test_progress_badges_follow_dark_light_dark_without_changing_completion(self):
        original_interface = get_interface_mode()
        original_appearance = ctk.get_appearance_mode()
        original_source = ctk.AppearanceModeTracker.appearance_mode_set_by
        root = None
        try:
            set_interface_mode("Modern", redraw=False)
            ctk.set_appearance_mode("Dark")
            try:
                root = ctk.CTk()
                root.withdraw()
                root.attributes("-alpha", 0)
                root.geometry("720x120+0+0")
            except tk.TclError as exc:
                self.skipTest(f"A transparent Tk test window is unavailable: {exc}")

            strip = WorkflowProgressStrip(root)
            strip.pack(fill="x")
            strip.set_completed_steps(2)
            root.deiconify()
            states = (
                ("success", "on_primary", "\u2713"),
                ("success", "on_primary", "\u2713"),
                ("primary", "on_primary", "3"),
                ("surface_subtle", "muted_text", "4"),
                ("surface_subtle", "muted_text", "5"),
            )
            for mode in ("Dark", "Light", "Dark"):
                with self.subTest(mode=mode):
                    apply_appearance_mode(mode, root=root)
                    root.update_idletasks()
                    for circle, (fill, foreground, text) in zip(strip.circles, states):
                        self.assertEqual(circle.cget("background"),
                                         resolve_color(COLOR_PAIRS["primary_soft"], mode))
                        self.assertEqual(circle.itemcget(circle.oval_id, "fill"),
                                         resolve_color(COLOR_PAIRS[fill], mode))
                        self.assertEqual(circle.itemcget(circle.text_id, "fill"),
                                         resolve_color(COLOR_PAIRS[foreground], mode))
                        self.assertEqual(circle.itemcget(circle.text_id, "text"), text)
                    self.assertEqual(strip.workflow_progress_label.cget("text"), "Step 3 of 5: Flatten")
        finally:
            if root is not None:
                root.destroy()
            set_interface_mode(original_interface, redraw=False)
            ctk.set_appearance_mode("System" if original_source == "system" else original_appearance)

    def test_batch_table_height_query_does_not_reenter_the_idle_loop(self):
        source = inspect.getsource(BatchTable._table_content_height)

        self.assertIn("winfo_reqheight", source)
        self.assertNotIn("update_idletasks", source)

    def test_large_badge_can_reuse_progress_number_typography(self):
        self.assertEqual(ProgressCircle.NUMBER_FONT_FAMILY, "Segoe UI")
        self.assertEqual(ProgressCircle.NUMBER_FONT_WEIGHT, "bold")
        self.assertEqual(ProgressCircle.default_number_font_size(24), 9)
        self.assertEqual(ProgressCircle.default_number_font_size(112), 37)

    def test_batch_scan_workers_publish_to_queues_instead_of_calling_tk(self):
        for panel_type in (RBatchSelectionPanel, Step4BatchROISelectionPanel):
            for outcome in ("done", "error", "cancelled"):
                with self.subTest(panel=panel_type.__name__, outcome=outcome):
                    panel = object.__new__(panel_type)
                    panel.root_dir = Path("selected")
                    panel._scan_cancel = cancelled = threading.Event()
                    panel._scan_events = replacement_events = queue.Queue()
                    captured_events = queue.Queue()
                    panel.after = mock.Mock(side_effect=AssertionError("Worker called Tk.after"))
                    panel.winfo_exists = mock.Mock(side_effect=AssertionError("Worker called Tk.winfo_exists"))
                    panel._scan_done = mock.Mock()
                    panel._scan_failed = mock.Mock()
                    failure = RuntimeError("Unreadable folder")
                    folder = panel.root_dir / "study"
                    step = panel.step_frame = SimpleNamespace(
                        REQUIRED_INPUTS=(("LIGHT", ("Light",), "Light", 16),),
                        _find_input_paths=mock.Mock(return_value={"LIGHT": folder / "Light"}),
                        _folder_has_r_data=mock.Mock(return_value=False),
                        _scan_batch_roi_folders=mock.Mock(return_value=(
                            [{"folder": folder}], 1, 0, [],
                        )),
                    )
                    if outcome == "error":
                        step._find_input_paths.side_effect = failure
                        step._scan_batch_roi_folders.side_effect = failure
                    elif outcome == "cancelled":
                        cancelled.set()
                    errors = []
                    worker_threads = []

                    def run():
                        worker_threads.append(threading.get_ident())
                        try:
                            if panel_type is RBatchSelectionPanel:
                                panel._scan_worker(panel.root_dir, [folder], cancelled, captured_events)
                            else:
                                panel._scan_worker(cancelled, captured_events)
                        except BaseException as exc:
                            errors.append(exc)

                    worker = threading.Thread(target=run, daemon=True)
                    worker.start()
                    worker.join(timeout=2)
                    self.assertFalse(worker.is_alive(), "The folder scan worker did not finish.")
                    self.assertFalse(errors, errors)
                    self.assertNotEqual(worker_threads, [threading.get_ident()])
                    panel.after.assert_not_called()
                    panel.winfo_exists.assert_not_called()
                    panel._scan_done.assert_not_called()
                    panel._scan_failed.assert_not_called()
                    self.assertTrue(replacement_events.empty(), "A stale worker published to the replacement queue.")
                    if outcome == "cancelled":
                        self.assertTrue(captured_events.empty())
                        continue
                    kind, payload = captured_events.get_nowait()
                    self.assertEqual(kind, outcome)
                    if outcome == "error":
                        self.assertIs(payload, failure)
                    else:
                        rows, scanned, skipped, access_errors = payload
                        self.assertEqual([row["folder"] for row in rows], [folder])
                        self.assertEqual((scanned, skipped, access_errors), (1, 0, []))
                    self.assertTrue(captured_events.empty())

                    # Only the owning-thread poll delivers completion to the view.
                    captured_events.put((kind, payload))
                    panel._scan_events = captured_events
                    if panel_type is RBatchSelectionPanel:
                        panel._scan_closed = False
                        panel._poll_scan_events()
                    else:
                        panel._poll_scan_events(cancelled, captured_events)
                    if outcome == "error":
                        panel._scan_failed.assert_called_once_with(failure)
                    else:
                        panel._scan_done.assert_called_once_with(*payload)
                    panel.after.assert_not_called()

    def test_header_starts_with_pre_analysis_before_five_numbered_steps(self):
        self.assertEqual(
            WorkflowHeader.DEFAULT_STEPS,
            (
                "E2E pre-analysis",
                "1  Load and Crop .SDB",
                "2  Segment",
                "3  Flatten",
                "4  rrMCP/AR",
                "5  Create Excel File",
            ),
        )

    def test_header_progress_reports_current_total_and_remaining_steps(self):
        strip = WorkflowProgressStrip.__new__(WorkflowProgressStrip)
        strip._step_labels = WorkflowProgressStrip.DEFAULT_STEPS
        strip._workflow_state = None
        strip._cancel_completion_animation = mock.Mock()
        strip.pre_analysis_badge = mock.Mock()
        strip.circles = [mock.Mock() for _ in range(len(strip._step_labels))]
        strip.workflow_progress_label = mock.Mock()

        strip.set_completed_steps(3)

        # Finished step (0, 1, 2)
        strip.circles[0].update_state.assert_called_with(
            fill_color=COLOR_PAIRS["success"],
            text_color=COLOR_PAIRS["on_primary"],
            text="✓"
        )
        
        # Active step (3)
        strip.circles[3].update_state.assert_called_with(
            fill_color=COLOR_PAIRS["primary"],
            text_color=COLOR_PAIRS["on_primary"],
            text="4"
        )
        
        # Upcoming step (4)
        strip.circles[4].update_state.assert_called_with(
            fill_color=COLOR_PAIRS["surface_subtle"],
            text_color=COLOR_PAIRS["muted_text"],
            text="5"
        )

        strip.workflow_progress_label.configure.assert_called_once_with(
            text="Step 4 of 5: rrMCP/AR"
        )

    def test_workflow_progress_can_show_all_steps_complete(self):
        strip = WorkflowProgressStrip.__new__(WorkflowProgressStrip)
        strip._step_labels = WorkflowProgressStrip.DEFAULT_STEPS
        strip._workflow_state = None
        strip._cancel_completion_animation = mock.Mock()
        strip.pre_analysis_badge = mock.Mock()
        strip.circles = [mock.Mock() for _ in strip._step_labels]
        strip.workflow_progress_label = mock.Mock()

        strip.set_completed_steps(5)

        for circle in strip.circles:
            circle.update_state.assert_called_once_with(
                fill_color=COLOR_PAIRS["success"],
                text_color=COLOR_PAIRS["on_primary"],
                text="✓",
            )
        strip.workflow_progress_label.configure.assert_called_once_with(
            text="Workflow complete: 5 of 5 steps"
        )

    def _make_header(self, on_step_selected):
        try:
            root = ctk.CTk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()
        return WorkflowHeader(root, version="test", on_step_selected=on_step_selected)

    def test_header_keeps_settings_help_and_feedback_shortcuts_at_top_right(self):
        header = self._make_header(lambda _step: None)
        self.assertFalse(hasattr(header, "appearance_menu"))
        buttons = [header.settings_button, header.help_button, header.feedback_button]
        actions = header.settings_button.master
        self.assertEqual(actions.pack_slaves(), buttons)
        self.assertEqual(actions.grid_info()["sticky"], "e")
        for button, image, border in (
            (header.settings_button, header.settings_image, "header_settings_border"),
            (header.help_button, header.help_image, "primary"),
            (header.feedback_button, header.feedback_image, "header_feedback_border"),
        ):
            with self.subTest(border=border):
                self.assertIs(button.cget("image"), image)
                self.assertEqual(image.cget("size"), (24, 24))
                self.assertEqual(button.cget("anchor"), "center")
                self.assertEqual((button.cget("width"), button.cget("height")), (36, 36))
                self.assertEqual(button.cget("border_width"), SHAPES.border_width)
                self.assertEqual(button.cget("border_color"), COLOR_PAIRS[border])

    def test_header_iconify_assets_are_high_resolution(self):
        filenames = (
            "iconify-fluent-color--settings-32.png",
            "iconify-fluent-color--question-circle-32.png",
        )
        for filename in filenames:
            icon_path = PROJECT_ROOT / "assets" / filename
            with self.subTest(filename=filename), Image.open(icon_path) as icon:
                self.assertEqual(icon.size, (256, 256))
                self.assertEqual(icon.mode, "RGBA")

    def test_header_navigation_has_separate_buttons_for_each_step(self):
        selected = mock.Mock()
        header = self._make_header(selected)
        navigation = header.navigation
        self.assertIsInstance(navigation, WorkflowNavigation)
        self.assertEqual(navigation.cget("fg_color"), "transparent")
        self.assertEqual(navigation.cget("border_width"), 0)
        self.assertGreater(navigation.GAP, 0)
        self.assertEqual(navigation.get(), header.DEFAULT_STEPS[0])
        selected.assert_not_called()

        for index, label in enumerate(header.DEFAULT_STEPS):
            with self.subTest(step=label):
                column = index * 2
                if index:
                    self.assertEqual(navigation.grid_columnconfigure(column - 1, "minsize"), navigation.GAP)
                button, = navigation.grid_slaves(row=0, column=column)
                self.assertIsInstance(button, ctk.CTkButton)
                self.assertEqual(button.cget("text"), label)
                button.invoke()
                self.assertEqual(navigation.get(), label)
                selected.assert_called_once_with(index)
                selected.reset_mock()

    def test_selected_and_inactive_buttons_have_distinct_semantic_styles(self):
        selected = _StyleTarget()
        inactive = _StyleTarget()

        WorkflowNavigation._style_button(selected, selected=True)
        WorkflowNavigation._style_button(inactive, selected=False)

        self.assertEqual(selected.options["fg_color"], COLOR_PAIRS["primary"])
        self.assertEqual(selected.options["text_color"], COLOR_PAIRS["on_primary"])
        self.assertEqual(inactive.options["fg_color"], COLOR_PAIRS["button"])
        self.assertEqual(inactive.options["border_color"], COLOR_PAIRS["border_strong"])
        self.assertNotEqual(selected.options["fg_color"], inactive.options["fg_color"])


if __name__ == "__main__":
    unittest.main()
