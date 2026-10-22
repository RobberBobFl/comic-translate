from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import QSettings
from PySide6.QtGui import QIntValidator

from app.ui.dayu_widgets import dayu_theme
from app.ui.dayu_widgets.browser import MDragFileButton
from app.ui.dayu_widgets.button_group import MPushButtonGroup, MToolButtonGroup
from app.ui.dayu_widgets.check_box import MCheckBox
from app.ui.dayu_widgets.combo_box import MComboBox, MFontComboBox
from app.ui.font_favorites import get_shared_font_favorites
from app.ui.dayu_widgets.divider import MDivider
from app.ui.dayu_widgets.line_edit import MLineEdit
from app.ui.dayu_widgets.loading import MLoading
from app.ui.dayu_widgets.progress_bar import MProgressBar
from app.ui.dayu_widgets.push_button import MPushButton
from app.ui.dayu_widgets.radio_button import MRadioButton
from app.ui.dayu_widgets.slider import MSlider
from app.ui.dayu_widgets.text_edit import MTextEdit
from app.ui.dayu_widgets.tool_button import MToolButton
from app.ui.search_replace_panel import SearchReplacePanel
from app.ui.webtoon_seam_dialog import SeamAdjustDialog
from app.ui.main_window.constants import supported_source_languages, supported_target_languages


def _park_combo_cursor(combo: QtWidgets.QComboBox) -> None:
    """Keep an editable combo box scrolled to the start of its value.

    QComboBox's line edit scrolls to the cursor, which sits at the end after
    setCurrentText(). When the value is wider than the box (long font names,
    spacing values) only the tail stays visible. Park the cursor at 0 whenever
    the combo is not focused so the beginning of the value is shown.
    """
    line_edit = combo.lineEdit()
    if line_edit is None:
        return

    def _park(*_args) -> None:
        if not line_edit.hasFocus():
            line_edit.setCursorPosition(0)
            line_edit.deselect()

    combo.currentTextChanged.connect(_park)
    line_edit.editingFinished.connect(_park)
    _park()


class WorkspaceMixin:
    def _create_main_content(self):
        content_widget = QtWidgets.QWidget()

        header_layout = QtWidgets.QHBoxLayout()

        self.undo_tool_group = MToolButtonGroup(orientation=QtCore.Qt.Horizontal, exclusive=True)
        undo_tools = [
            {"svg": "undo.svg", "checkable": False, "tooltip": self.tr("Undo")},
            {"svg": "redo.svg", "checkable": False, "tooltip": self.tr("Redo")},
        ]
        self.undo_tool_group.set_button_list(undo_tools)

        button_config_list = [
            {"text": self.tr("Detect"), "dayu_type": MPushButton.DefaultType, "enabled": False},
            {"text": self.tr("Recognize"), "dayu_type": MPushButton.DefaultType, "enabled": False},
            {"text": self.tr("Visual"), "dayu_type": MPushButton.DefaultType, "enabled": False},
            {"text": self.tr("Translate"), "dayu_type": MPushButton.DefaultType, "enabled": False},
            {"text": self.tr("Review"), "dayu_type": MPushButton.DefaultType, "enabled": False},
            {"text": self.tr("Segment"), "dayu_type": MPushButton.DefaultType, "enabled": False},
            {"text": self.tr("Clean"), "dayu_type": MPushButton.DefaultType, "enabled": False},
            {"text": self.tr("Render"), "dayu_type": MPushButton.DefaultType, "enabled": False},
        ]

        self.hbutton_group = MPushButtonGroup()
        self.hbutton_group.set_dayu_size(dayu_theme.small)
        self.hbutton_group.set_button_list(button_config_list)
        self.hbutton_group.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        for button in self.hbutton_group.get_button_group().buttons():
            button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        self.progress_bar = MProgressBar().auto_color()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)

        self.loading = MLoading().small()
        self.loading.setVisible(False)

        self.manual_radio = MRadioButton(self.tr("Manual"))
        self.manual_radio.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        self.semi_auto_radio = MRadioButton(self.tr("Semi-Auto"))
        self.semi_auto_radio.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        self.automatic_radio = MRadioButton(self.tr("Automatic"))
        self.automatic_radio.setChecked(True)
        self.automatic_radio.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        self.webtoon_toggle = MToolButton()
        self.webtoon_toggle.set_dayu_svg("webtoon-toggle.svg")
        self.webtoon_toggle.huge()
        self.webtoon_toggle.setCheckable(True)
        self.webtoon_toggle.setToolTip(
            self.tr("Toggle Webtoon Mode. " "For comics that are read in long vertical strips")
        )
        self.webtoon_toggle.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        self.adjust_seams_button = MPushButton(QtCore.QCoreApplication.translate("Webtoon", "Adjust seams"))
        self.adjust_seams_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.adjust_seams_button.setVisible(False)

        self.translate_button = MPushButton(self.tr("Translate All"))
        self.translate_button.setEnabled(True)
        self.translate_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.cancel_button = MPushButton(self.tr("Cancel"))
        self.cancel_button.setEnabled(True)
        self.cancel_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.batch_report_button = MPushButton(self.tr("Report"))
        self.batch_report_button.setEnabled(False)
        self.batch_report_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        header_layout.addWidget(self.hbutton_group)
        header_layout.addWidget(self.loading)
        header_layout.addStretch()
        header_layout.addWidget(self.webtoon_toggle)
        header_layout.addWidget(self.adjust_seams_button)
        header_layout.addWidget(self.manual_radio)
        header_layout.addWidget(self.semi_auto_radio)
        header_layout.addWidget(self.automatic_radio)
        header_layout.addWidget(self.translate_button)
        header_layout.addWidget(self.cancel_button)
        header_layout.addWidget(self.batch_report_button)

        self.search_panel = SearchReplacePanel(self)
        self.search_panel.setVisible(False)

        left_layout = QtWidgets.QVBoxLayout()
        left_layout.addWidget(MDivider())

        self.image_card_layout = QtWidgets.QVBoxLayout()
        self.image_card_layout.addStretch(1)

        self.page_list.setLayout(self.image_card_layout)
        left_layout.addWidget(self.page_list)
        left_layout.addWidget(self.search_panel)
        left_widget = QtWidgets.QWidget()
        left_widget.setLayout(left_layout)

        self.central_stack = QtWidgets.QStackedWidget()

        self.drag_browser = MDragFileButton(text=self.tr("Click or drag files here"), multiple=True)
        self.drag_browser.set_dayu_svg("attachment_line.svg")
        self.drag_browser.set_dayu_filters(
            [
                ".png",
                ".jpg",
                ".jpeg",
                ".webp",
                ".bmp",
                ".avif",
                ".zip",
                ".cbz",
                ".cbr",
                ".cb7",
                ".cbt",
                ".pdf",
                ".epub",
                ".ctpr",
                ".psd",
            ]
        )
        self.drag_browser.setToolTip(
            self.tr("Import Images, PDFs, Epubs or Comic Book Archive Files(cbr, cbz, etc)")
        )
        self.central_stack.addWidget(self.drag_browser)
        self.central_stack.addWidget(self.image_viewer)

        central_widget = QtWidgets.QWidget()
        central_layout = QtWidgets.QVBoxLayout(central_widget)
        central_layout.addWidget(self.central_stack)
        central_layout.setContentsMargins(10, 10, 10, 10)

        right_layout = QtWidgets.QVBoxLayout()
        right_layout.addWidget(MDivider())

        input_layout = QtWidgets.QHBoxLayout()

        s_combo_text_layout = QtWidgets.QVBoxLayout()
        self.s_combo = MComboBox().medium()
        self.s_combo.addItems([self.tr(lang) for lang in supported_source_languages])
        self.s_combo.setToolTip(self.tr("Source Language"))
        s_combo_text_layout.addWidget(self.s_combo)
        self.s_text_edit = MTextEdit()
        self.s_text_edit.setFixedHeight(120)
        s_combo_text_layout.addWidget(self.s_text_edit)
        input_layout.addLayout(s_combo_text_layout)

        t_combo_text_layout = QtWidgets.QVBoxLayout()
        t_combo_row = QtWidgets.QHBoxLayout()
        self.t_combo = MComboBox().medium()
        self.t_combo.addItems([self.tr(lang) for lang in supported_target_languages])
        self.t_combo.setToolTip(self.tr("Target Language"))
        t_combo_row.addWidget(self.t_combo, 1)
        self.rephrase_button = QtWidgets.QPushButton("\U0001F504")
        self.rephrase_button.setFixedSize(32, 32)
        self.rephrase_button.setToolTip(self.tr("Rephrase the selected block's translation"))
        self.rephrase_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        t_combo_row.addWidget(self.rephrase_button, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        t_combo_text_layout.addLayout(t_combo_row)
        self.t_text_edit = MTextEdit()
        self.t_text_edit.setFixedHeight(120)
        t_combo_text_layout.addWidget(self.t_text_edit)
        input_layout.addLayout(t_combo_text_layout)

        text_render_layout = QtWidgets.QVBoxLayout()
        font_settings_layout = QtWidgets.QHBoxLayout()
        font_settings_layout.setSpacing(3)

        self.font_dropdown = MFontComboBox().small()
        self.font_dropdown.set_font_favorites(get_shared_font_favorites())
        self.font_dropdown.setToolTip(self.tr("Font"))
        _park_combo_cursor(self.font_dropdown)
        self.font_size_dropdown = MComboBox().small()
        self.font_size_dropdown.setToolTip(self.tr("Font Size"))
        self.font_size_dropdown.addItems(
            ["4", "6", "8", "9", "10", "11", "12", "14", "16", "18", "20", "22", "24", "28", "32", "36", "48", "72"]
        )
        self.font_size_dropdown.setCurrentText("12")
        self.font_size_dropdown.setFixedWidth(52)
        self.font_size_dropdown.set_editable(True)
        _park_combo_cursor(self.font_size_dropdown)

        self.fixed_font_size_checkbox = QtWidgets.QCheckBox(self.tr("Fixed"))
        self.fixed_font_size_checkbox.setToolTip(
            self.tr("Render every block at the selected font size instead of auto-fitting each block to its bubble. Text may overflow small bubbles.")
        )
        self.fixed_font_size_checkbox.setFixedHeight(28)

        self.line_spacing_dropdown = MComboBox().small()
        self.line_spacing_dropdown.setToolTip(self.tr("Line Spacing"))
        self.line_spacing_dropdown.addItems(["0.7", "0.8", "0.9", "1.0", "1.1", "1.2", "1.3", "1.4", "1.5"])
        self.line_spacing_dropdown.setFixedWidth(52)
        self.line_spacing_dropdown.set_editable(True)
        _park_combo_cursor(self.line_spacing_dropdown)

        font_settings_layout.addWidget(self.font_dropdown)
        font_settings_layout.addWidget(self.font_size_dropdown)
        font_settings_layout.addWidget(self.fixed_font_size_checkbox)
        font_settings_layout.addWidget(self.line_spacing_dropdown)
        font_settings_layout.addStretch()

        main_text_settings_layout = QtWidgets.QHBoxLayout()
        main_text_settings_layout.setSpacing(3)

        settings = QSettings("ComicLabs", "ComicTranslate")
        settings.beginGroup("text_rendering")
        dflt_clr = settings.value("color", "#000000")
        dflt_outline_check = settings.value("outline", True, type=bool)
        settings.endGroup()

        self.block_font_color_button = QtWidgets.QPushButton()
        self.block_font_color_button.setToolTip(self.tr("Font Color"))
        self.block_font_color_button.setFixedSize(28, 28)
        self.block_font_color_button.setStyleSheet(f"background-color: {dflt_clr}; border: none; border-radius: 5px;")
        self.block_font_color_button.setProperty("selected_color", dflt_clr)

        self.alignment_tool_group = MToolButtonGroup(orientation=QtCore.Qt.Horizontal, exclusive=True)
        alignment_tools = [
            {"svg": "tabler--align-left.svg", "checkable": True, "tooltip": "Align Left"},
            {"svg": "tabler--align-center.svg", "checkable": True, "tooltip": "Align Center"},
            {"svg": "tabler--align-right.svg", "checkable": True, "tooltip": "Align Right"},
        ]
        self.alignment_tool_group.set_button_list(alignment_tools)
        self.alignment_tool_group.set_spacing(2)
        # 24px matches the neighbouring B/I/U tool buttons (they render ~23px)
        # and keeps the whole row inside a narrow right panel.
        for _btn in self.alignment_tool_group.get_button_group().buttons():
            _btn.set_dayu_size(24)
            _btn.setFixedSize(24, 24)
        self.alignment_tool_group.set_dayu_checked(1)

        self.bold_button = self.create_tool_button(svg="bold.svg", checkable=True)
        self.bold_button.setToolTip(self.tr("Bold"))
        self.italic_button = self.create_tool_button(svg="italic.svg", checkable=True)
        self.italic_button.setToolTip(self.tr("Italic"))
        self.underline_button = self.create_tool_button(svg="underline.svg", checkable=True)
        self.underline_button.setToolTip(self.tr("Underline"))
        self.bold_italic_button = self.create_tool_button(svg="bold-italic.svg", checkable=True)
        self.bold_italic_button.setToolTip(self.tr("Bold + Italic"))

        # Letter and word spacing (px). Editable so any value can be typed,
        # including negatives (tighter) and fractions.
        self.letter_spacing_dropdown = MComboBox().small()
        self.letter_spacing_dropdown.setToolTip(self.tr("Spacing between letters (px)"))
        self.letter_spacing_dropdown.addItems(["-2", "-1", "0", "1", "2", "3", "4", "5", "6"])
        self.letter_spacing_dropdown.setCurrentText("0")
        self.letter_spacing_dropdown.setFixedWidth(39)
        self.letter_spacing_dropdown.lineEdit().setTextMargins(0, 0, 0, 0)
        self.letter_spacing_dropdown.set_editable(True)
        _park_combo_cursor(self.letter_spacing_dropdown)

        self.word_spacing_dropdown = MComboBox().small()
        self.word_spacing_dropdown.setToolTip(self.tr("Spacing between words (px)"))
        self.word_spacing_dropdown.addItems(["-4", "-2", "0", "2", "4", "6", "8", "10", "12"])
        self.word_spacing_dropdown.setCurrentText("0")
        self.word_spacing_dropdown.setFixedWidth(40)
        self.word_spacing_dropdown.lineEdit().setTextMargins(0, 0, 0, 0)
        self.word_spacing_dropdown.set_editable(True)
        _park_combo_cursor(self.word_spacing_dropdown)

        # Text curvature (-100..100): 0 straight, positive bends the line into
        # an upward arc, negative into a downward one. The slider only *edits*
        # the value; TextController owns undo and pushes changes to the item.
        self.curvature_label = QtWidgets.QLabel(self.tr("Curve"))
        self.curvature_slider = MSlider(QtCore.Qt.Horizontal)
        self.curvature_slider.setToolTip(
            self.tr("Bend the text along an arc (up / down)"))
        self.curvature_slider.setRange(-100, 100)
        self.curvature_slider.setValue(0)
        self.curvature_slider.setFixedWidth(110)
        self.curvature_value_label = QtWidgets.QLabel("0")
        self.curvature_value_label.setFixedWidth(28)
        self.curvature_value_label.setAlignment(
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

        main_text_settings_layout.addWidget(self.block_font_color_button)
        main_text_settings_layout.addWidget(self.alignment_tool_group)
        main_text_settings_layout.addWidget(self.bold_button)
        main_text_settings_layout.addWidget(self.italic_button)
        main_text_settings_layout.addWidget(self.underline_button)
        main_text_settings_layout.addWidget(self.bold_italic_button)
        main_text_settings_layout.addStretch()

        outline_settings_layout = QtWidgets.QHBoxLayout()
        outline_settings_layout.setSpacing(3)

        self.outline_checkbox = MCheckBox(self.tr("Outline"))
        self.outline_checkbox.setChecked(dflt_outline_check)

        self.outline_font_color_button = QtWidgets.QPushButton()
        self.outline_font_color_button.setToolTip(self.tr("Outline Color"))
        self.outline_font_color_button.setFixedSize(28, 28)
        self.outline_font_color_button.setStyleSheet("background-color: white; border: none; border-radius: 5px;")
        self.outline_font_color_button.setProperty("selected_color", "#ffffff")

        self.outline_width_dropdown = MComboBox().small()
        self.outline_width_dropdown.setFixedWidth(50)
        self.outline_width_dropdown.setToolTip(self.tr("Outline Width"))
        self.outline_width_dropdown.addItems(["1.0", "1.15", "1.3", "1.4", "1.5"])
        self.outline_width_dropdown.lineEdit().setTextMargins(0, 0, 0, 0)
        self.outline_width_dropdown.set_editable(True)
        _park_combo_cursor(self.outline_width_dropdown)

        outline_settings_layout.addWidget(self.outline_checkbox)
        outline_settings_layout.addWidget(self.outline_font_color_button)
        outline_settings_layout.addWidget(self.outline_width_dropdown)
        outline_settings_layout.addWidget(self.letter_spacing_dropdown)
        outline_settings_layout.addSpacerItem(
            QtWidgets.QSpacerItem(4, 1, QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        )
        outline_settings_layout.addWidget(self.word_spacing_dropdown)
        outline_settings_layout.addStretch()

        curvature_settings_layout = QtWidgets.QHBoxLayout()
        curvature_settings_layout.setSpacing(3)
        curvature_settings_layout.addWidget(self.curvature_label)
        curvature_settings_layout.addWidget(self.curvature_slider)
        curvature_settings_layout.addWidget(self.curvature_value_label)
        curvature_settings_layout.addStretch()

        rendering_divider_top = MDivider()
        rendering_divider_bottom = MDivider()
        text_render_layout.addWidget(rendering_divider_top)
        text_render_layout.addLayout(font_settings_layout)
        text_render_layout.addLayout(main_text_settings_layout)
        text_render_layout.addLayout(outline_settings_layout)
        text_render_layout.addLayout(curvature_settings_layout)
        text_render_layout.addWidget(rendering_divider_bottom)

        tools_widget = QtWidgets.QWidget()
        tools_layout = QtWidgets.QVBoxLayout()

        misc_lay = QtWidgets.QHBoxLayout()

        self.pan_button = self.create_tool_button(svg="pan_tool.svg", checkable=True)
        self.pan_button.setToolTip(self.tr("Pan Image"))
        self.pan_button.clicked.connect(self.toggle_pan_tool)
        self.tool_buttons["pan"] = self.pan_button

        self.set_all_button = MPushButton(self.tr("Set for all"))
        self.set_all_button.setToolTip(
            self.tr("Sets the Source and Target Language on the current page for all pages")
        )

        misc_lay.addWidget(self.pan_button)
        misc_lay.addWidget(self.set_all_button)
        misc_lay.addStretch()

        box_tools_lay = QtWidgets.QHBoxLayout()

        self.box_button = self.create_tool_button(svg="select.svg", checkable=True)
        self.box_button.setToolTip(self.tr("Draw or Select Text Boxes"))
        self.box_button.clicked.connect(self.toggle_box_tool)
        self.tool_buttons["box"] = self.box_button

        self.delete_button = self.create_tool_button(svg="trash_line.svg", checkable=False)
        self.delete_button.setToolTip(self.tr("Delete Selected Box"))

        self.clear_rectangles_button = self.create_tool_button(svg="clear-outlined.svg")
        self.clear_rectangles_button.setToolTip(self.tr("Remove all the Boxes on the Image"))

        self.draw_blklist_blks = self.create_tool_button(svg="gridicons--create.svg")
        self.draw_blklist_blks.setToolTip(
            self.tr(
                "Draws all the Text Blocks in the existing Text Block List\n"
                "back on the Image (for further editing)"
            )
        )

        box_tools_lay.addWidget(self.box_button)
        box_tools_lay.addWidget(self.delete_button)
        box_tools_lay.addWidget(self.clear_rectangles_button)
        box_tools_lay.addWidget(self.draw_blklist_blks)

        self.change_all_blocks_size_dec = self.create_tool_button(svg="minus_line.svg")
        self.change_all_blocks_size_dec.setToolTip(self.tr("Reduce the size of all blocks"))

        self.change_all_blocks_size_diff = MLineEdit()
        self.change_all_blocks_size_diff.setFixedWidth(30)
        self.change_all_blocks_size_diff.setText("3")

        int_validator = QIntValidator()
        self.change_all_blocks_size_diff.setValidator(int_validator)
        self.change_all_blocks_size_diff.setAlignment(QtCore.Qt.AlignCenter)

        self.change_all_blocks_size_inc = self.create_tool_button(svg="add_line.svg")
        self.change_all_blocks_size_inc.setToolTip(self.tr("Increase the size of all blocks"))

        box_tools_lay.addStretch()
        box_tools_lay.addWidget(self.change_all_blocks_size_dec)
        box_tools_lay.addWidget(self.change_all_blocks_size_diff)
        box_tools_lay.addWidget(self.change_all_blocks_size_inc)
        box_tools_lay.addStretch()

        inp_tools_lay = QtWidgets.QHBoxLayout()

        self.brush_button = self.create_tool_button(svg="brush-fill.svg", checkable=True)
        self.brush_button.setToolTip(self.tr("Draw Brush Strokes for Cleaning Image"))
        self.brush_button.clicked.connect(self.toggle_brush_tool)
        self.tool_buttons["brush"] = self.brush_button

        self.eraser_button = self.create_tool_button(svg="eraser_fill.svg", checkable=True)
        self.eraser_button.setToolTip(self.tr("Erase Brush Strokes"))
        self.eraser_button.clicked.connect(self.toggle_eraser_tool)
        self.tool_buttons["eraser"] = self.eraser_button

        self.clear_brush_strokes_button = self.create_tool_button(svg="clear-outlined.svg")
        self.clear_brush_strokes_button.setToolTip(self.tr("Remove all the brush strokes on the Image"))

        inp_tools_lay.addWidget(self.brush_button)
        inp_tools_lay.addWidget(self.eraser_button)
        inp_tools_lay.addWidget(self.clear_brush_strokes_button)
        inp_tools_lay.addStretch()

        # ---- Retouch (manual paint correction over imperfect cleaning) ----
        retouch_div = MDivider(self.tr("Retouch (experimental)"))
        tools_layout.addWidget(retouch_div)

        retouch_tools_lay = QtWidgets.QHBoxLayout()
        self.eyedropper_button = self.create_tool_button(svg="eyedropper.svg", checkable=True)
        self.eyedropper_button.setToolTip(self.tr("Pick a color from the image (click to sample)"))
        self.eyedropper_button.clicked.connect(self.toggle_eyedropper_tool)
        self.tool_buttons["eyedropper"] = self.eyedropper_button

        self.paint_button = self.create_tool_button(svg="paint-brush.svg", checkable=True)
        self.paint_button.setToolTip(self.tr("Paint over imperfectly cleaned areas with the sampled color"))
        self.paint_button.clicked.connect(self.toggle_paint_tool)
        self.tool_buttons["paint"] = self.paint_button

        self.paint_eraser_button = self.create_tool_button(svg="eraser_fill.svg", checkable=True)
        self.paint_eraser_button.setToolTip(self.tr("Erase retouch paint strokes"))
        self.paint_eraser_button.clicked.connect(self.toggle_paint_eraser_tool)
        self.tool_buttons["paint_eraser"] = self.paint_eraser_button

        self.paint_fill_rect_button = self.create_tool_button(svg="rect_fill.svg", checkable=True)
        self.paint_fill_rect_button.setToolTip(self.tr("Fill a rectangular area with the sampled color"))
        self.paint_fill_rect_button.clicked.connect(self.toggle_paint_fill_rect_tool)
        self.tool_buttons["paint_fill_rect"] = self.paint_fill_rect_button

        # Experimental: recover + expand a speech bubble around the selected
        # text block (manual editor only, no automatic pipeline involvement).
        self.expand_bubble_button = self.create_tool_button(
            svg="mdi--comic-thought-bubble-outline.svg", checkable=False
        )
        self.expand_bubble_button.setToolTip(self.tr(
            "Expand Bubble (experimental): enlarge the bubble around the selected text block"
        ))

        self.paint_color_swatch = QtWidgets.QLabel()
        self.paint_color_swatch.setFixedSize(22, 22)
        self.paint_color_swatch.setStyleSheet(
            "border: 1px solid #888; border-radius: 3px; background-color: rgb(255,255,255);"
        )
        self.paint_color_swatch.setToolTip(self.tr("Current retouch color (sampled with the eyedropper)"))

        retouch_tools_lay.addWidget(self.eyedropper_button)
        retouch_tools_lay.addWidget(self.paint_button)
        retouch_tools_lay.addWidget(self.paint_eraser_button)
        retouch_tools_lay.addWidget(self.paint_fill_rect_button)
        retouch_tools_lay.addWidget(self.paint_color_swatch)
        retouch_tools_lay.addWidget(self.expand_bubble_button)
        retouch_tools_lay.addStretch()
        tools_layout.addLayout(retouch_tools_lay)

        self.paint_slider = MSlider()
        self.paint_slider.setMinimum(1)
        self.paint_slider.setMaximum(100)
        self.paint_slider.setValue(25)
        self.paint_slider.setToolTip(self.tr("Retouch Brush Size"))
        # Keep focus on the canvas so hold-Space panning survives size changes.
        self.paint_slider.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.paint_slider.valueChanged.connect(self.set_paint_size)
        tools_layout.addWidget(self.paint_slider)

        # ---- Manual Text (user-drawn box + text without OCR) ----
        text_div = MDivider(self.tr("Text"))
        tools_layout.addWidget(text_div)

        text_tools_lay = QtWidgets.QHBoxLayout()
        self.manual_text_button = self.create_tool_button(svg="add_text_line.svg", checkable=True)
        self.manual_text_button.setToolTip(self.tr("Draw a box and add manual text"))
        self.manual_text_button.clicked.connect(self.toggle_manual_text_tool)
        self.tool_buttons["manual_text"] = self.manual_text_button

        self.copy_page_text_button = self.create_tool_button(svg="copy.svg", checkable=False)
        self.copy_page_text_button.setToolTip(self.tr("Copy page text and translations to clipboard"))

        text_tools_lay.addWidget(self.manual_text_button)
        text_tools_lay.addWidget(self.copy_page_text_button)
        text_tools_lay.addStretch()
        tools_layout.addLayout(text_tools_lay)

        self.webtoon_toggle.toggled.connect(self._on_webtoon_toggled)
        self.adjust_seams_button.clicked.connect(self._on_adjust_seams)

        self.brush_eraser_slider = MSlider()
        self.brush_eraser_slider.setMinimum(1)
        self.brush_eraser_slider.setMaximum(100)
        self.brush_eraser_slider.setValue(10)
        self.brush_eraser_slider.setToolTip(self.tr("Brush/Eraser Size Slider"))
        # Keep focus on the canvas so hold-Space panning survives size changes.
        self.brush_eraser_slider.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.brush_eraser_slider.valueChanged.connect(self.set_brush_eraser_size)

        tools_layout.addLayout(misc_lay)
        box_div = MDivider(self.tr("Box Drawing"))
        tools_layout.addWidget(box_div)
        tools_layout.addLayout(box_tools_lay)

        inp_div = MDivider(self.tr("Inpainting"))
        tools_layout.addWidget(inp_div)
        tools_layout.addLayout(inp_tools_lay)
        tools_layout.addWidget(self.brush_eraser_slider)

        reading_order_div = MDivider(self.tr("Reading Order"))
        tools_layout.addWidget(reading_order_div)
        self.reading_order_button = self.create_tool_button(
            text=self.tr("Reading Order"), checkable=True
        )
        self.reading_order_button.setToolTip(self.tr("Swap block reading order"))
        tools_layout.addWidget(self.reading_order_button)

        tools_layout.addStretch()
        tools_widget.setLayout(tools_layout)

        tools_scroll = QtWidgets.QScrollArea()
        tools_scroll.setWidgetResizable(True)
        tools_scroll.setWidget(tools_widget)
        tools_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tools_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        tools_scroll.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        right_layout.addLayout(input_layout)
        right_layout.addLayout(text_render_layout)
        right_layout.addWidget(tools_scroll, 1)

        right_widget = QtWidgets.QWidget()
        right_widget.setLayout(right_layout)

        splitter = QtWidgets.QSplitter()
        splitter.addWidget(left_widget)
        splitter.addWidget(central_widget)
        splitter.addWidget(right_widget)

        right_widget.setMinimumWidth(260)

        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 80)
        splitter.setStretchFactor(2, 10)

        content_layout = QtWidgets.QVBoxLayout()
        content_layout.addLayout(header_layout)
        content_layout.addWidget(self.progress_bar)
        content_layout.addWidget(splitter)

        content_layout.setStretchFactor(header_layout, 0)
        content_layout.setStretchFactor(splitter, 1)

        content_widget.setLayout(content_layout)

        return content_widget

    def create_tool_button(self, text: str = "", svg: str = "", checkable: bool = False):
        if text:
            button = MToolButton().svg(svg).text_beside_icon()
            button.setText(text)
        else:
            button = MToolButton().svg(svg)

        button.setCheckable(True) if checkable else button.setCheckable(False)
        # Tool buttons must never steal keyboard focus from the canvas, otherwise
        # canvas-level shortcuts (hold-Space pan) stop working after a click.
        button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        return button

    def _update_paint_swatch(self, color):
        if not hasattr(self, 'paint_color_swatch'):
            return
        self.paint_color_swatch.setStyleSheet(
            "border: 1px solid #888; border-radius: 3px; background-color: rgb({},{},{});".format(
                color.red(), color.green(), color.blue()
            )
        )

    def _on_webtoon_toggled(self, checked: bool):
        # Retouch (paint) tools work in regular mode and in the stitched
        # single-image webtoon mode (which reuses the regular image viewer),
        # but they are incompatible with the lazy continuous-scene webtoon
        # manager. Only disable them when entering the lazy webtoon mode.
        stitch_enabled = bool(
            QSettings("ComicLabs", "ComicTranslate").value("webtoon_stitch_mode", True, type=bool)
        )
        disable_retouch = checked and not stitch_enabled
        enabled = not disable_retouch
        for btn in (self.eyedropper_button, self.paint_button, self.paint_eraser_button,
                    self.paint_fill_rect_button, self.expand_bubble_button):
            btn.setEnabled(enabled)
        self.paint_slider.setEnabled(enabled)
        self.paint_color_swatch.setEnabled(enabled)
        if disable_retouch and self.image_viewer.current_tool in ('eyedropper', 'paint', 'paint_eraser', 'paint_fill_rect'):
            self.set_tool(None)

    def _on_adjust_seams(self):
        ctrl = getattr(self, "webtoon_ctrl", None)
        if ctrl is None or not getattr(self, "webtoon_strip", False):
            return
        dlg = SeamAdjustDialog(ctrl, self)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            dlg.apply_offsets()
            self.mark_project_dirty()
