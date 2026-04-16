

import multiprocessing

from gui.main_window import GerbilOFTApp


def main() -> None:
    """Start the GUI application."""
    app = GerbilOFTApp()
    app.run()


if __name__ == "__main__":
    multiprocessing.freeze_support()  # required on Windows when bundled as .exe
    main()
