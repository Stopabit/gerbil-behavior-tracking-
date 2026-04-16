"""Video selection screen."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, List

from PySide6 import QtCore, QtWidgets

from config import AppConfig


class VideoSelectorView(QtWidgets.QWidget):
    """Simple screen to choose a video file from disk."""

    def __init__(self, on_selected: Callable[[List[str]], None], config: AppConfig) -> None:
        super().__init__()
        self.on_selected = on_selected
        self.config = config
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel("Choose one or more open field videos to process")
        title.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(title)

        helper = QtWidgets.QLabel(
            "Tip: you can add several videos to process them one by one without re-opening the selector."
        )
        helper.setWordWrap(True)
        layout.addWidget(helper)

        self.list_widget = QtWidgets.QListWidget()
        self.list_widget.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list_widget.setMinimumHeight(200)
        layout.addWidget(self.list_widget)

        button_row = QtWidgets.QHBoxLayout()
        browse_button = QtWidgets.QPushButton("Add videos")
        browse_button.clicked.connect(self._choose_files)
        clear_button = QtWidgets.QPushButton("Clear list")
        clear_button.clicked.connect(self._clear_list)
        load_button = QtWidgets.QPushButton("Load & calibrate")
        load_button.clicked.connect(self._emit_selection)
        load_button.setDefault(True)
        button_row.addWidget(browse_button, stretch=2)
        button_row.addWidget(clear_button, stretch=1)
        button_row.addWidget(load_button, stretch=2)
        layout.addLayout(button_row)

        self.setLayout(layout)

    def _choose_files(self) -> None:
        start_dir = str(self.config.paths.sessions)
        selected, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select Video",
            start_dir,
            "Video Files (*.mp4 *.avi *.mov *.mkv)",
        )
        if selected:
            self._add_items(selected)

    def _emit_selection(self) -> None:
        paths = [self.list_widget.item(i).text() for i in range(self.list_widget.count())]
        if paths:
            self.on_selected(paths)
        else:
            QtWidgets.QMessageBox.warning(self, "No file", "Please choose at least one video file first.")

    def set_default(self, path: Path) -> None:
        """Prefill the selector with a known path."""
        self._add_items([str(path)])

    def _add_items(self, paths: Iterable[str]) -> None:
        """Insert new unique paths into the list widget."""
        existing = {self.list_widget.item(i).text() for i in range(self.list_widget.count())}
        for path in paths:
            if path not in existing:
                self.list_widget.addItem(path)
        self.list_widget.sortItems()
        if self.list_widget.count():
            self.list_widget.setCurrentRow(0)

    def _clear_list(self) -> None:
        self.list_widget.clear()
