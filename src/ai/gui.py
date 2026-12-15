import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from models import AudioPipeline, Detector, KevClassifier

DETECT_INTERVAL_S = 5.0      # run yolo on the newest frame this often; preview stays live
TRANSCRIPT_MAX_LINES = 300   # keep the widget bounded over an 8-hour session


class Window(QMainWindow):
    def __init__(self, detector, audio, classifier, cam_index=0):
        super().__init__()
        self.detector = detector
        self.audio = audio
        self.classifier = classifier
        self._pending = []               # translations queued at kev, in submission order
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {cam_index}")

        self.video = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.status = QLabel("—")
        self.transcript = QPlainTextEdit(readOnly=True)
        self.transcript.setMaximumHeight(120)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self.video, stretch=1)
        layout.addWidget(self.transcript)
        self.setCentralWidget(central)
        self.statusBar().addWidget(self.status)

        self.audio.text_ready.connect(self.on_text)
        self.classifier.label_ready.connect(self.on_label)
        self.audio.start()
        self.classifier.start()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(66)             # ~15 fps live preview
        self._last_detect = 0.0          # monotonic time of the last yolo dispatch
        self._detect_running = False
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo")

    def on_text(self, language, source, en):
        """Audio thread: show source + translation right away and hand it to kev."""
        language = language.strip("<|>")
        if language == "en" or not source or source == en:
            body = en
        else:
            body = f"{language}: {source} → {en}"
        self.transcript.appendPlainText(f"[?] {body}")
        self._clip()
        self._pending.append(en)
        if len(self._pending) > TRANSCRIPT_MAX_LINES:
            del self._pending[: len(self._pending) - TRANSCRIPT_MAX_LINES]
        self.classifier.submit(en)

    def _clip(self):
        """Drop the oldest transcript lines so an 8-hour session stays bounded."""
        lines = self.transcript.toPlainText().splitlines()
        if len(lines) > TRANSCRIPT_MAX_LINES:
            self.transcript.setPlainText("\n".join(lines[-TRANSCRIPT_MAX_LINES:]))

    def on_label(self, text, label):
        """kev answered: patch the matching '[?]' line with its label."""
        if text in self._pending:
            self._pending.remove(text)
        lines = self.transcript.toPlainText().splitlines()
        for i, line in enumerate(lines):
            if not line.startswith("[?] "):
                continue
            body = line[4:]
            if body == text or body.endswith(f" → {text}"):
                lines[i] = f"[{label or '-'}] {body}"
                break
        self.transcript.setPlainText("\n".join(lines))
        self._clip()

    def _detect_job(self, frame):
        """Worker thread: one yolo run; the GUI keeps drawing frames meanwhile."""
        try:
            self.detector.detect(frame)
        finally:
            self._detect_running = False

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            return

        # Detection is dispatched to a worker every few seconds; the preview itself
        # stays live and reuses the cached boxes, so yolo never blocks the GUI thread.
        now = time.monotonic()
        if now - self._last_detect >= DETECT_INTERVAL_S and not self._detect_running:
            self._last_detect = now
            self._detect_running = True
            self._pool.submit(self._detect_job, frame.copy())

        phone_conf = self.detector.get_phone_confidence()
        status = f"phone: {phone_conf:.2f}" if phone_conf is not None else "phone: none"
        if status != self.status.text():
            self.status.setText(status)

        annotated = self.detector.annotate(frame)

        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(img).scaled(
            self.video.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        ))

    def closeEvent(self, e):
        self.timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.cap.release()
        self.audio.stop()          # sets flag; thread exits within ~32 ms
        self.classifier.stop()     # drains the queue, then kills the kev worker
        e.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Window(Detector(), AudioPipeline(), KevClassifier())
    w.resize(900, 800)
    w.show()
    sys.exit(app.exec())
