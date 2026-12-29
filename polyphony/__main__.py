import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(prog="polyphony", description="Play four voices with two hands.")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--video", help="use a video file instead of a camera (testing)")
    parser.add_argument("--keyboard", action="store_true", help="start in keyboard mode, no camera or model")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--windowed", action="store_true", help="1280x720 window instead of maximised")
    args = parser.parse_args()

    sys.setswitchinterval(0.001)          # hand GIL over quickly between vision and painting

    from PySide6.QtWidgets import QApplication

    from .audio import AudioEngine
    from .controller import Controller
    from .ui import Stage
    from .vision import VisionWorker

    app = QApplication(sys.argv[:1])
    try:
        audio = AudioEngine()
    except OSError as error:
        print(f"Audio unavailable: {error}", file=sys.stderr)
        audio = None
    stage = Stage(Controller("keyboard" if args.keyboard else "camera"), audio,
                  lambda: VisionWorker(args.camera, args.video))
    stage.resize(1280, 720)
    if args.fullscreen:
        stage.showFullScreen()
    elif args.windowed:
        stage.show()
    else:
        stage.showMaximized()
    try:
        return app.exec()
    finally:
        stage.close_vision()
        if audio:
            audio.close()


if __name__ == "__main__":
    sys.exit(main())
