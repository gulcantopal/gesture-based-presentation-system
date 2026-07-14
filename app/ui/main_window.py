from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout,
    QLabel, QPushButton, QFileDialog, QMessageBox,
    QHBoxLayout, QApplication, QInputDialog, QFrame,
    QSizePolicy, QDialog, QComboBox, QColorDialog
)
from PySide6.QtCore import Qt, QTimer, QPoint, QSize, Signal
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QIcon, QColor, QMovie, QShortcut, QKeySequence

import fitz  # PyMuPDF
import cv2
import mediapipe as mp
import time
import os
import sys
import tempfile
from PySide6.QtCore import Qt, QTimer
#from PySide6.QtGui import QPixmap, QImage


def resource_path(relative_path):
    """assets/icons klasörünü normal çalıştırmada ve .exe içinde güvenli bulur."""
    try:
        base_path = sys._MEIPASS
        return os.path.join(base_path, relative_path)
    except Exception:
        pass

    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.abspath("."), relative_path),
        os.path.join(current_dir, relative_path),
        os.path.join(os.path.dirname(current_dir), relative_path),
        os.path.join(os.path.dirname(os.path.dirname(current_dir)), relative_path),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    # Dosya bulunamazsa fallback emoji/metin gösterilecek.
    return candidates[0]


def prepare_mediapipe_for_exe():
    """
    MediaPipe Hands, exe klasörü taşındığında graph/model dosyalarını bazen bulamıyor.
    Bu fonksiyon gerekli mediapipe/modules klasörünü yazılabilir geçici klasöre kopyalar
    ve MediaPipe'ın çalışma klasörünü buraya alır.
    """
    try:
        import mediapipe as _mp
        mp_dir = os.path.dirname(_mp.__file__)
        src_modules = None

        # PyInstaller onedir: genellikle _internal/mediapipe/modules burada olur.
        candidates = []
        if hasattr(sys, "_MEIPASS"):
            candidates.append(os.path.join(sys._MEIPASS, "mediapipe", "modules"))
            candidates.append(os.path.join(sys._MEIPASS, "mediapipe", "mediapipe", "modules"))

        exe_dir = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.abspath(".")
        candidates.extend([
            os.path.join(exe_dir, "_internal", "mediapipe", "modules"),
            os.path.join(exe_dir, "_internal", "mediapipe", "mediapipe", "modules"),
            os.path.join(mp_dir, "modules"),
        ])

        for candidate in candidates:
            if os.path.exists(os.path.join(candidate, "hand_landmark", "hand_landmark_tracking_cpu.binarypb")):
                src_modules = candidate
                break

        if not src_modules:
            return False

        target_root = os.path.join(tempfile.gettempdir(), "JestSunum_MediaPipe")
        target_modules = os.path.join(target_root, "mediapipe", "modules")
        target_graph = os.path.join(target_modules, "hand_landmark", "hand_landmark_tracking_cpu.binarypb")

        if not os.path.exists(target_graph):
            import shutil
            os.makedirs(os.path.dirname(target_modules), exist_ok=True)
            if os.path.exists(target_modules):
                shutil.rmtree(target_modules)
            shutil.copytree(src_modules, target_modules)

        # En kritik kısım: MediaPipe relative path olarak "mediapipe/modules/..." aradığı için
        # çalışılan klasörü geçici root klasörüne alıyoruz.
        os.chdir(target_root)
        return True

    except Exception:
        return False


def make_icon_label(icon_path, object_name, size=44, fallback=""):
    """PNG ikon dosyasını QLabel içine yerleştirir; dosya yoksa yedek emoji/metin gösterir."""
    label = QLabel()
    label.setObjectName(object_name)
    label.setAlignment(Qt.AlignCenter)
    label.setFixedSize(size, size)

    full_path = resource_path(icon_path)
    pixmap = QPixmap(full_path)
    if not pixmap.isNull():
        label.setPixmap(
            pixmap.scaled(
                size,
                size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )
    else:
        label.setText(fallback)
    return label


def set_animation_on_label(label, animation_path, width, height, fallback="Animasyon Önizleme"):
    """Var olan QLabel üzerine GIF yükler; dil değişiminde yeniden çağrılabilir."""
    full_path = resource_path(animation_path)

    old_movie = getattr(label, "_movie_ref", None)
    if old_movie is not None:
        old_movie.stop()

    label.clear()
    label._movie_ref = None

    if os.path.exists(full_path):
        movie = QMovie(full_path)
        movie.setScaledSize(QSize(width, height))
        label.setMovie(movie)
        label._movie_ref = movie
        movie.start()
    else:
        label.setText(fallback)


def make_animation_label(animation_path, object_name, width=210, height=108, fallback="Animasyon Önizleme"):
    """GIF animasyonu QLabel içinde oynatır; dosya yoksa açıklama metni gösterir."""
    label = QLabel()
    label.setObjectName(object_name)
    label.setAlignment(Qt.AlignCenter)
    label.setFixedSize(width, height)
    set_animation_on_label(label, animation_path, width, height, fallback)
    return label


class SelectableCard(QFrame):
    """Ana seçim ekranındaki küçük kartlar."""
    clicked = Signal(str)

    def __init__(self, key, icon_path, title, description, fallback_icon="", parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("presentationCard")
        self.setProperty("selected", False)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(82)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 10, 16, 10)
        layout.setSpacing(16)

        icon_box = QFrame()
        icon_box.setObjectName("cardIconBox")
        icon_box.setFixedSize(52, 52)
        icon_layout = QVBoxLayout(icon_box)
        icon_layout.setContentsMargins(0, 0, 0, 0)

        icon_label = make_icon_label(icon_path, "cardIcon", 44, fallback_icon)
        icon_layout.addWidget(icon_label, alignment=Qt.AlignCenter)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(6)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("cardTitle")

        self.description_label = QLabel(description)
        self.description_label.setObjectName("cardDescription")
        self.description_label.setWordWrap(True)

        text_layout.addStretch()
        text_layout.addWidget(self.title_label)
        text_layout.addWidget(self.description_label)
        text_layout.addStretch()

        self.check_label = QLabel("○")
        self.check_label.setObjectName("selectIndicator")
        self.check_label.setAlignment(Qt.AlignCenter)
        self.check_label.setFixedSize(28, 28)

        layout.addWidget(icon_box)
        layout.addLayout(text_layout, stretch=1)
        layout.addWidget(self.check_label, alignment=Qt.AlignTop)

    def update_text(self, title, description):
        self.title_label.setText(title)
        self.description_label.setText(description)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.key)
        super().mouseReleaseEvent(event)

    def set_selected(self, selected):
        self.setProperty("selected", selected)
        if selected:
            self.check_label.setText("✓")
            self.check_label.setStyleSheet("""
                QLabel#selectIndicator {
                    background-color: #2563eb;
                    color: white;
                    border: none;
                    border-radius: 14px;
                    font-size: 17px;
                    font-weight: 800;
                }
            """)
        else:
            self.check_label.setText("○")
            self.check_label.setStyleSheet("""
                QLabel#selectIndicator {
                    background-color: #ffffff;
                    color: #c4cfdd;
                    border: 2px solid #cbd5e1;
                    border-radius: 14px;
                    font-size: 18px;
                    font-weight: 700;
                }
            """)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()


class ModeCard(QFrame):
    """Kontrol modu seçim kartı + kullanım rehberi."""
    clicked = Signal(str)
    helpClicked = Signal(str)

    def __init__(self, key, icon_path, title, description, variant="classic", fallback_icon="", parent=None):
        super().__init__(parent)
        self.key = key
        self.variant = variant
        self.setObjectName("modeCard")
        self.setProperty("selected", False)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # Kullanım rehberindeki yeni ikonlar ve GIF/animasyon alanı için kartı uzattık.
        self.setFixedHeight(292)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(18, 12, 18, 12)
        main_layout.setSpacing(8)

        top_layout = QHBoxLayout()
        top_layout.setSpacing(14)

        icon_box = QFrame()
        icon_box.setObjectName("modeIconBox")
        icon_box.setFixedSize(52, 52)
        icon_layout = QVBoxLayout(icon_box)
        icon_layout.setContentsMargins(0, 0, 0, 0)

        icon_label = make_icon_label(icon_path, "modeIcon", 44, fallback_icon)
        icon_layout.addWidget(icon_label, alignment=Qt.AlignCenter)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(4)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("cardTitle")
        self.description_label = QLabel(description)
        self.description_label.setObjectName("cardDescription")
        self.description_label.setWordWrap(True)
        text_layout.addStretch()
        text_layout.addWidget(self.title_label)
        text_layout.addWidget(self.description_label)
        text_layout.addStretch()

        self.check_label = QLabel("○")
        self.check_label.setObjectName("selectIndicator")
        self.check_label.setAlignment(Qt.AlignCenter)
        self.check_label.setFixedSize(28, 28)

        top_layout.addWidget(icon_box)
        top_layout.addLayout(text_layout, stretch=1)
        top_layout.addWidget(self.check_label, alignment=Qt.AlignTop)

        self.guide_title = QLabel("Kullanım Rehberi  ⓘ")
        self.guide_title.setObjectName("guideTitle")

        guide_layout = QHBoxLayout()
        guide_layout.setSpacing(12)

        left_guide = QFrame()
        left_guide.setObjectName("guideStrip")
        left_layout = QHBoxLayout(left_guide)
        left_layout.setContentsMargins(10, 4, 10, 4)
        left_layout.setSpacing(10)

        if variant == "classic":
            first = self._guide_box("assets/icons/open_hand_icon.png", "Sonraki", "🖐️", icon_size=58)
            arrow = QLabel("→")
            second = self._guide_box("assets/icons/fist_icon.png", "Önceki", "✊", icon_size=58)
            animation_path = "assets/animations/classic_mode.gif"
            animation_fallback = "classic_mode.gif\nassets/animations içine ekle"
        else:
            first = self._guide_box("assets/icons/right_hand_icon.png", "Sonraki", "➡", icon_size=58)
            arrow = QLabel("→")
            second = self._guide_box("assets/icons/left_hand_icon.png", "Önceki", "⬅", icon_size=58)
            animation_path = "assets/animations/swipe_mode.gif"
            animation_fallback = "swipe_mode.gif\nassets/animations içine ekle"

        self.next_caption_label = first.caption_label
        self.previous_caption_label = second.caption_label

        arrow.setObjectName("guideArrow")
        arrow.setAlignment(Qt.AlignCenter)

        left_layout.addWidget(first)
        left_layout.addWidget(arrow)
        left_layout.addWidget(second)

        gif_box = QFrame()
        gif_box.setObjectName("gifPreviewBox")
        # Buraya ileride gerçek GIF/animasyon yerleştirebilmek için alanı büyüttük.
        gif_box.setMinimumWidth(245)
        gif_box.setFixedHeight(154)
        gif_layout = QVBoxLayout(gif_box)
        gif_layout.setContentsMargins(10, 3, 10, 3)
        gif_layout.setSpacing(3)

        gif_tag = QLabel("GIF")
        gif_tag.setObjectName("gifTag")
        gif_tag.setAlignment(Qt.AlignRight)

        self.animation_label = make_animation_label(
            animation_path,
            "animationPreview",
            width=215,
            height=106,
            fallback=animation_fallback
        )
        self.animation_width = 215
        self.animation_height = 106
        self.animation_fallback = animation_fallback

        # v21 tasarımı korunuyor. "Animasyon Önizleme" yazısı butonla üst üste bindiği için
        # bu yazıyı yer kaplamayacak şekilde kaldırdık; GIF zaten kendini gösteriyor.
        gif_text = QLabel("")
        gif_text.setObjectName("gifText")
        gif_text.setAlignment(Qt.AlignCenter)
        gif_text.setFixedHeight(0)

        self.help_button = QPushButton("▶ Büyük İzle")
        self.help_button.setObjectName("smallHelpButton")
        self.help_button.setFixedHeight(30)
        self.help_button.setMinimumHeight(30)
        self.help_button.setMaximumHeight(30)
        self.help_button.setCursor(Qt.PointingHandCursor)
        # Global QPushButton padding'i Windows'ta yazıyı kesebildiği için direkt stil verildi.
        self.help_button.setStyleSheet("""
            QPushButton#smallHelpButton {
                background-color: #ffffff;
                color: #1d4ed8;
                border: 1px solid #bfdbfe;
                border-radius: 8px;
                padding: 0px 6px;
                font-size: 12px;
                font-weight: 700;
            }
            QPushButton#smallHelpButton:hover {
                background-color: #dbeafe;
                border: 1px solid #2563eb;
            }
        """)
        self.help_button.clicked.connect(lambda: self.helpClicked.emit(self.variant))

        gif_layout.addWidget(gif_tag)
        gif_layout.addWidget(self.animation_label, alignment=Qt.AlignCenter)
        # gif_text bilerek layout'a eklenmedi; buton görünür kalsın.
        gif_layout.addWidget(self.help_button)
        self.help_button.raise_()

        left_guide.setFixedHeight(154)

        guide_layout.addWidget(left_guide, stretch=2)
        guide_layout.addWidget(gif_box, stretch=1)

        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.guide_title)
        main_layout.addLayout(guide_layout)

    def _guide_box(self, icon_path, caption, fallback_icon="", icon_size=58):
        box = QWidget()
        box.setObjectName("guideStepBox")
        box.setFixedWidth(96)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        icon = make_icon_label(icon_path, "guideHandIcon", icon_size, fallback_icon)

        label = QLabel(caption)
        label.setObjectName("guideStepText")
        label.setAlignment(Qt.AlignCenter)

        # Dil değişiminde kullanım rehberi metnini güncelleyebilmek için saklanır.
        box.caption_label = label

        layout.addWidget(icon, alignment=Qt.AlignCenter)
        layout.addWidget(label)
        return box

    def update_text(self, title, description, guide_title=None, next_text=None, previous_text=None, watch_text=None):
        self.title_label.setText(title)
        self.description_label.setText(description)
        if guide_title is not None:
            self.guide_title.setText(guide_title)
        if next_text is not None and hasattr(self, "next_caption_label"):
            self.next_caption_label.setText(next_text)
        if previous_text is not None and hasattr(self, "previous_caption_label"):
            self.previous_caption_label.setText(previous_text)
        if watch_text is not None and hasattr(self, "help_button"):
            self.help_button.setText(watch_text)

    def update_animation(self, animation_path, fallback=None):
        if fallback is not None:
            self.animation_fallback = fallback
        set_animation_on_label(
            self.animation_label,
            animation_path,
            self.animation_width,
            self.animation_height,
            self.animation_fallback
        )

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.key)
        super().mouseReleaseEvent(event)

    def set_selected(self, selected):
        self.setProperty("selected", selected)
        if selected:
            self.check_label.setText("✓")
            self.check_label.setStyleSheet("""
                QLabel#selectIndicator {
                    background-color: #2563eb;
                    color: white;
                    border: none;
                    border-radius: 14px;
                    font-size: 17px;
                    font-weight: 800;
                }
            """)
        else:
            self.check_label.setText("○")
            self.check_label.setStyleSheet("""
                QLabel#selectIndicator {
                    background-color: #ffffff;
                    color: #c4cfdd;
                    border: 2px solid #cbd5e1;
                    border-radius: 14px;
                    font-size: 18px;
                    font-weight: 700;
                }
            """)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Jest Tabanlı Sunum Sistemi")
        self.setMinimumSize(1300, 780)
        self.resize(1500, 900)

        # Uygulama açıldığında ana pencere ekranı kaplasın.
        # showFullScreen yerine maximized kullanıldı; böylece pencere başlığı ve kapatma/minimize butonları kalır.
        self.setWindowState(Qt.WindowMaximized)

        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_camera_frame)

        # PowerPoint komutları sadece slayt gösterisi gerçekten açıksa aktif olsun.
        # PowerPoint uygulaması henüz açık değilken COM ile zorla başlatma yapılmaz;
        # bu sayede PowerPoint dosyası sonradan açılırken uygulamada donma azalır.
        self.powerpoint_ready = False
        self.powerpoint_app_detected = False
        self.powerpoint_check_timer = QTimer()
        self.powerpoint_check_timer.timeout.connect(self.update_powerpoint_command_state)

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        # MediaPipe modeli exe açılırken değil, kamera başlatılırken kurulacak.
        # Böylece masaüstüne taşınan exe'de dosya yolu hazırlanmış olur.
        self.hands = None

        self.pdf_document = None
        self.current_page_index = 0
        self.current_pdf_path = None

        self.presentation_window = None
        self.presentation_label = None
        self.presentation_esc_shortcut = None
        self.original_pdf_pixmap = None

        self.camera_preview_window = None
        self.camera_preview_label = None
        self.camera_preview_esc_shortcut = None

        # Ayarlar sekmesi için varsayılan kullanıcı tercihleri
        self.app_language = "tr"
        self.app_theme = "light"

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(12, 8, 12, 6)
        main_layout.setSpacing(5)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)

        self.title_label = QLabel("Jest Tabanlı Akıllı Sunum ve Çizim Sistemi")
        self.title_label.setAlignment(Qt.AlignCenter)

        self.title_label.setObjectName("mainTitle")
        self.title_label.setStyleSheet("")

        self.subtitle_label = QLabel("Jestlerle sunum yapın, çizim yapın ve sunum akışınızı temassız yönetin.")
        self.subtitle_label.setAlignment(Qt.AlignCenter)
        self.subtitle_label.setObjectName("subtitleLabel")

        self.status_label = QLabel("● Hazır  |  Sunum türü: PDF  |  Kontrol modu: Klasik")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setObjectName("statusLabel")
        self.status_label.setStyleSheet("")

        self.pdf_label = QLabel("📄\n\nPDF burada görüntülenecek")
        self.pdf_label.setAlignment(Qt.AlignCenter)
        self.pdf_label.setStyleSheet("")        
        self.pdf_label.setMinimumSize(900, 175)

        self.camera_label = QLabel("Kamera burada görüntülenecek")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setStyleSheet("""
            border: 2px solid blue;
            background-color: #e0f7ff;
         """)
        # Kamera alanı seçim ekranında gizli kalır.
        # Çalışma ekranı açılınca oranı bozmayan, daha okunaklı bir önizleme alanı kullanılır.
        self.camera_label.setFixedSize(390, 292)

        self.drawing_panel = QFrame()
        self.drawing_panel.setStyleSheet("""
            QFrame {
              border: 2px solid #999;
              background-color: #f7f7f7;
              border-radius: 8px;
            }
         """)

        drawing_panel_layout = QVBoxLayout()

        self.pen_button = QPushButton("Kalem")
        self.clear_panel_button = QPushButton("Temizle")
        self.close_panel_button = QPushButton("Kapat")

        self.pen_button.clicked.connect(self.select_pen_tool)
        self.clear_panel_button.clicked.connect(self.clear_drawing)
        self.close_panel_button.clicked.connect(self.close_drawing_panel)

        self.drawing_panel_title = QLabel("Çizim Paneli")
        drawing_panel_layout.addWidget(self.drawing_panel_title)
        drawing_panel_layout.addWidget(self.pen_button)
        drawing_panel_layout.addWidget(self.clear_panel_button)
        drawing_panel_layout.addWidget(self.close_panel_button)
        drawing_panel_layout.addStretch()

        self.drawing_panel.setLayout(drawing_panel_layout)
        self.drawing_panel.setFixedWidth(140)
        self.drawing_panel.hide()

      #   self.presentation_type_button = QPushButton("🗂️  Sunum Türü")
      #   self.presentation_type_button.clicked.connect(self.choose_presentation_type)

      #   self.gesture_mode_button = QPushButton("🖐️  Kontrol Modu")
      #   self.gesture_mode_button.clicked.connect(self.choose_gesture_mode)

        self.open_pdf_button = QPushButton("📁  PDF Aç")
        self.prev_button = QPushButton("←  Önceki Sayfa")
        self.next_button = QPushButton("Sonraki Sayfa  →")

        self.camera_button = QPushButton("📷  Kamerayı Başlat")
        self.camera_button.clicked.connect(self.start_camera)

        self.presentation_button = QPushButton("🖥️  Sunum Ekranı")
        self.presentation_button.clicked.connect(self.open_presentation_window)

        self.camera_preview_button = QPushButton("🎥  Kamera Önizleme")
        self.camera_preview_button.clicked.connect(self.open_camera_preview_window)

        self.clear_drawing_button = QPushButton("🧹  Çizimi Temizle")
        self.clear_drawing_button.clicked.connect(self.clear_drawing)

        self.drawing_guide_button = QPushButton("✍️  Çizim Rehberi")
        self.drawing_guide_button.setObjectName("drawingGuideButton")
        self.drawing_guide_button.clicked.connect(lambda: self.open_animation_help("drawing"))

        self.settings_button = QPushButton("⚙️  Ayarlar")
        self.settings_button.clicked.connect(self.open_settings_dialog)
        self.exit_button = QPushButton("⏻  Çıkış")
        self.exit_button.setObjectName("exitButton")
        self.pdf_label.setObjectName("pdfViewer")
        self.camera_label.setObjectName("cameraPreview")
        self.prev_button.setEnabled(False)
        self.next_button.setEnabled(False)

      #   button_layout.addWidget(self.presentation_type_button)
      #   button_layout.addWidget(self.gesture_mode_button)
        button_layout.addWidget(self.open_pdf_button)
        button_layout.addWidget(self.prev_button)
        button_layout.addWidget(self.next_button)
        button_layout.addWidget(self.camera_button)
        button_layout.addWidget(self.presentation_button)
        button_layout.addWidget(self.camera_preview_button)
        button_layout.addWidget(self.clear_drawing_button)
        # Çizim rehberi üst araç çubuğuna eklenmedi; PDF ekranında sağ kamera kartında gösteriliyor.
        button_layout.addWidget(self.settings_button)
        button_layout.addWidget(self.exit_button)

        self.header_card = QFrame()
        self.header_card.setObjectName("headerCard")
        self.header_card.setFixedHeight(104)
        self.header_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        header_layout = QVBoxLayout()
        header_layout.setContentsMargins(0, 8, 0, 6)
        header_layout.setSpacing(4)

        header_layout.addWidget(self.title_label)
        header_layout.addWidget(self.subtitle_label)
        header_layout.addWidget(self.status_label)

        self.header_card.setLayout(header_layout)

        main_layout.addWidget(self.header_card)
       
        self.selection_card_frame = QFrame()
        self.selection_card_frame.setObjectName("selectionCardFrame")
        self.selection_card_frame.setMinimumWidth(1120)
        self.selection_card_frame.setMaximumWidth(1220)
        # Mod kartları ve animasyon alanı uzadığı için seçim panelini de büyüttük.
        self.selection_card_frame.setFixedHeight(620)
        self.selection_card_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        selection_main_layout = QVBoxLayout()
        selection_main_layout.setContentsMargins(26, 16, 26, 14)
        selection_main_layout.setSpacing(8)

        # 1. Sunum Türü
        self.presentation_title_label = QLabel("1. Sunum Türünü Seç")
        self.presentation_title_label.setObjectName("sectionTitle")

        presentation_row = QHBoxLayout()
        presentation_row.setSpacing(18)

        self.pdf_card = SelectableCard(
            "pdf",
            "assets/icons/pdf_icon.png",
            "PDF Sunumu",
            "Uygulama içindeki PDF kontrol edilir",
            fallback_icon="📄"
        )
        self.pdf_card.clicked.connect(self.select_presentation_type)

        self.ppt_card = SelectableCard(
            "powerpoint",
            "assets/icons/ppt_icon.png",
            "PowerPoint Sunumu",
            "Açık PowerPoint sunumu kontrol edilir",
            fallback_icon="🅿️"
        )
        self.ppt_card.clicked.connect(self.select_presentation_type)

        presentation_row.addWidget(self.pdf_card)
        presentation_row.addWidget(self.ppt_card)

        # 2. Kontrol Modu
        self.gesture_title_label = QLabel("2. Kontrol Modunu Seç")
        self.gesture_title_label.setObjectName("sectionTitle")

        gesture_row = QHBoxLayout()
        gesture_row.setSpacing(18)

        self.classic_card = ModeCard(
            "classic",
            "assets/icons/hand_icon.png",
            "Klasik Mod",
            "Açık el: Sonraki / Yumruk: Önceki",
            variant="classic",
            fallback_icon="🖐️"
        )
        self.classic_card.clicked.connect(self.select_gesture_mode)
        self.classic_card.helpClicked.connect(self.open_animation_help)

        self.swipe_card = ModeCard(
            "swipe",
            "assets/icons/magic_icon.png",
            "Sihirli Mod",
            "Sağa kaydır: Sonraki / Sola kaydır: Önceki",
            variant="swipe",
            fallback_icon="🪄"
        )
        self.swipe_card.clicked.connect(self.select_gesture_mode)
        self.swipe_card.helpClicked.connect(self.open_animation_help)

        gesture_row.addWidget(self.classic_card)
        gesture_row.addWidget(self.swipe_card)

        # Başlat + sıfırlama butonları
        self.selection_start_button = QPushButton("▶   Başlat")
        self.selection_start_button.setFixedWidth(380)
        self.selection_start_button.setFixedHeight(34)
        self.selection_start_button.setObjectName("startSelectionButton")
        self.selection_start_button.clicked.connect(self.apply_selection_start)

        self.selection_reset_button = QPushButton("↺  Seçimi Sıfırla")
        self.selection_reset_button.setFixedWidth(160)
        self.selection_reset_button.setFixedHeight(34)
        self.selection_reset_button.setObjectName("resetSelectionButton")
        self.selection_reset_button.clicked.connect(self.reset_selection)

        # İlk açılış ekranı için sade ayarlar: sadece Dil + Tema.
        # İç çalışma ekranındaki Ayarlar butonu tüm ayarları göstermeye devam eder.
        self.selection_settings_button = QPushButton("⚙️  Dil / Tema")
        self.selection_settings_button.setFixedWidth(220)
        self.selection_settings_button.setFixedHeight(34)
        self.selection_settings_button.setObjectName("quickSettingsButton")
        self.selection_settings_button.clicked.connect(self.open_quick_settings_dialog)

        selection_action_row = QHBoxLayout()
        selection_action_row.setSpacing(12)
        selection_action_row.addStretch()
        selection_action_row.addWidget(self.selection_reset_button)
        selection_action_row.addWidget(self.selection_start_button)
        selection_action_row.addStretch()

        # Seçim özeti
        self.selection_summary_label = QLabel("Seçilen mod: PDF + Klasik Mod")
        self.selection_summary_label.setObjectName("selectionSummary")

        presentation_header_row = QHBoxLayout()
        presentation_header_row.setSpacing(12)
        presentation_header_row.addWidget(self.presentation_title_label)
        presentation_header_row.addStretch()
        presentation_header_row.addWidget(self.selection_settings_button)

        selection_main_layout.addLayout(presentation_header_row)
        selection_main_layout.addLayout(presentation_row)
        selection_main_layout.addWidget(self.gesture_title_label)
        selection_main_layout.addLayout(gesture_row)
        selection_main_layout.addSpacing(1)
        selection_main_layout.addLayout(selection_action_row)
        selection_main_layout.addWidget(self.selection_summary_label)

        self.selection_card_frame.setLayout(selection_main_layout)       
        self.selection_toggle_button = QPushButton("▲ Seçim Panelini Gizle")
        self.selection_toggle_button.setObjectName("selectionToggleButton")
        self.selection_toggle_button.clicked.connect(self.toggle_selection_panel)

       # main_layout.addWidget(self.status_label)
        # İlk açılış ekranı için ayrı bir seçim alanı kullanıyoruz.
        # Böylece seçim ekranı açıkken PDF/kamera/buton alanları hiç yer kaplamaz;
        # çalışma ekranına geçince de üst başlık aynı yerde sabit kalır.
        self.selection_area = QWidget()
        self.selection_area.setObjectName("selectionArea")

        selection_area_layout = QVBoxLayout(self.selection_area)
        selection_area_layout.setContentsMargins(0, 8, 0, 0)
        selection_area_layout.setSpacing(0)
        selection_area_layout.addWidget(
            self.selection_card_frame,
            alignment=Qt.AlignHCenter | Qt.AlignTop
        )
        selection_area_layout.addStretch()

        main_layout.addWidget(self.selection_area, stretch=1)

        self.selection_toggle_button.hide()
        main_layout.addWidget(self.selection_toggle_button, alignment=Qt.AlignCenter)

        self.toolbar_container = QWidget()
        self.toolbar_container.setObjectName("toolbarContainer")
        self.toolbar_container.setLayout(button_layout)
        self.toolbar_container.hide()
        main_layout.addWidget(self.toolbar_container)

        pdf_row_layout = QHBoxLayout()
        pdf_row_layout.addWidget(self.pdf_label, alignment=Qt.AlignCenter)
        pdf_row_layout.addWidget(self.drawing_panel)

       # main_layout.addLayout(pdf_row_layout)
       # main_layout.addWidget(self.camera_label, alignment=Qt.AlignCenter)
      
        content_layout = QHBoxLayout()
        content_layout.setSpacing(12)

        self.pdf_panel = QWidget()
        self.pdf_panel.setObjectName("pdfPanel")
        pdf_container = QVBoxLayout(self.pdf_panel)
        pdf_container.setContentsMargins(0, 0, 0, 0)
        pdf_container.addWidget(self.pdf_label, alignment=Qt.AlignCenter)

        self.camera_card = QFrame()
        self.camera_card.setObjectName("cameraCard")
        self.camera_card.setMinimumWidth(430)

        camera_container = QVBoxLayout()
        camera_container.setContentsMargins(14, 14, 14, 14)
        camera_container.setSpacing(10)

        camera_header_layout = QHBoxLayout()

        self.camera_title_label = QLabel("Kamera Önizleme")
        self.camera_title_label.setObjectName("cameraTitle")

        self.camera_status_badge = QLabel("● Pasif")
        self.camera_status_badge.setObjectName("cameraStatusPassive")
        self.camera_status_badge.setAlignment(Qt.AlignCenter)

        camera_header_layout.addWidget(self.camera_title_label)
        camera_header_layout.addStretch()
        camera_header_layout.addWidget(self.camera_status_badge)

        self.camera_info_label = QLabel('Kamerayı başlatmak için "Kamerayı Başlat" düğmesine tıklayın.')
        self.camera_info_label.setObjectName("cameraInfo")
        self.camera_info_label.setWordWrap(True)
        self.camera_info_label.setAlignment(Qt.AlignCenter)

        camera_container.addLayout(camera_header_layout)
        camera_container.addWidget(self.camera_label, alignment=Qt.AlignCenter)
        camera_container.addWidget(self.camera_info_label)

        # PDF çizim rehberi: sadece PDF çalışma ekranında sağ kamera kartının içinde görünür.
        # Üst araç çubuğuna koyunca butonlar kalabalıklaştığı için burası daha anlaşılır.
        self.drawing_guide_card = QFrame()
        self.drawing_guide_card.setObjectName("drawingGuideCard")
        self.drawing_guide_card.setFixedHeight(122)

        drawing_guide_layout = QVBoxLayout(self.drawing_guide_card)
        drawing_guide_layout.setContentsMargins(12, 10, 12, 10)
        drawing_guide_layout.setSpacing(7)

        self.drawing_guide_title_label = QLabel("PDF Çizim Rehberi")
        self.drawing_guide_title_label.setObjectName("drawingGuideTitle")
        self.drawing_guide_title_label.setAlignment(Qt.AlignCenter)

        self.drawing_guide_desc_label = QLabel("L hareketiyle çizimi aç, 2 parmakla konum al, 1 parmakla çiz.")
        self.drawing_guide_desc_label.setObjectName("drawingGuideDesc")
        self.drawing_guide_desc_label.setWordWrap(True)
        self.drawing_guide_desc_label.setAlignment(Qt.AlignCenter)

        drawing_guide_layout.addWidget(self.drawing_guide_title_label)
        drawing_guide_layout.addWidget(self.drawing_guide_desc_label)
        drawing_guide_layout.addWidget(self.drawing_guide_button, alignment=Qt.AlignCenter)

        camera_container.addWidget(self.drawing_guide_card)
        camera_container.addStretch()

        self.camera_card.setLayout(camera_container)        

        content_layout.addWidget(self.pdf_panel, stretch=4)
        content_layout.addWidget(self.camera_card, stretch=1)        

        self.content_container = QWidget()
        self.content_container.setObjectName("contentContainer")
        self.content_container.setLayout(content_layout)
        self.content_container.hide()
        main_layout.addWidget(self.content_container, stretch=1)

        self.footer_label = QLabel("● Kamera: Kapalı   |   Mod: Klasik   |   Sunum Türü: PDF   |   Sistem hazır")
        self.footer_label.setObjectName("footerBar")
        self.footer_label.setAlignment(Qt.AlignLeft)

        self.footer_label.hide()
        main_layout.addWidget(self.footer_label)

        central_widget.setLayout(main_layout)
        self.apply_modern_style()

        self.open_pdf_button.clicked.connect(self.open_pdf)
        self.prev_button.clicked.connect(self.go_previous)
        self.next_button.clicked.connect(self.go_next)
        self.exit_button.clicked.connect(self.close)

        self.hand_mode = "single"
        self.preferred_hand = "auto"

        # PDF çizim değişkenleri
        self.drawing_points = []
        # Her PDF sayfasının çizimleri ayrı saklanır.
        # Kullanıcı temizlemedikçe çizim sayfa değiştirince veya çizimden çıkınca silinmez.
        self.drawing_points_by_page = {}
        self.pdf_base_pixmap = None
        self.current_pdf_pixmap = None
        self.current_pen_point = None
        self.draw_start_time = None
        self.drawing_active = False
        self.drawing_mode_enabled = False
        self.last_draw_point = None
        self.draw_min_distance = 8
        self.one_finger_hold_counter = 0
        self.one_finger_hold_frames = 5
        self.drawing_started = False
        # L hareketi tek parmakla karışmasın diye çizim, 2 parmakla hazır onayı gelmeden başlamaz.
        self.drawing_ready_confirmed = False
        self.drawing_ready_hold_counter = 0
        self.drawing_ready_hold_frames = 4
        self.clear_hold_counter = 0
        self.clear_hold_frames = 15
        self.close_hold_counter = 0
        self.close_hold_frames = 10
        self.drawing_activation_time = 0
        self.drawing_start_delay = 2.5
        self.drawing_close_delay = 3.0

        self.draw_box = {
          "x1": 0.42,
          "y1": 0.78,
          "x2": 0.58,
          "y2": 0.95
         }

        self.draw_delay = 2.0
        self.min_draw_distance = 30

        self.drawing_panel_visible = False
        self.active_tool = None   # None / "pen"
        self.pen_color = QColor("#ef4444")
        self.pen_width = 3
        self.last_console_time = 0
        self.console_cooldown = 0.8
        self.drawing_reopen_block_time = 0
        self.drawing_reopen_delay = 2.0

        # Çizim modundan yumrukla çıkınca aynı yumruk hemen "önceki sayfa" sayılmasın.
        # Bu süre boyunca sayfa geçiş jestleri geçici olarak bloklanır.
        self.page_gesture_block_until = 0
        self.page_gesture_block_delay = 2.7

        self.panel_hold_counter = 0
        self.panel_hold_frames = 3
        self.last_panel_item = None
        self.l_hold_counter = 0
        self.l_hold_frames = 6

        self.drawing_activation_time = 0
        self.drawing_start_delay = 2.5

        self.drawing_reopen_block_time = 0
        self.drawing_reopen_delay = 2.0

        self.panel_control_x1 = 0.82
        self.panel_control_x2 = 0.98

        self.panel_items = {
          "pen": {
          "y1": 0.18,
          "y2": 0.36
         },
          "clear": {
          "y1": 0.40,
          "y2": 0.58
         },
          "close": {
          "y1": 0.62,
          "y2": 0.80
         }
        }

        # Klasik mod ayarları
        self.last_gesture_time = 0
        self.gesture_cooldown = 1.5
        self.gesture_hold_counter = 0
        self.last_detected_gesture = None
        self.gesture_hold_frames = 8

        # Sihirli kutu modu ayarları
        self.edge_cooldown = 1.5
        self.last_edge_time = 0

        self.left_box = {
          "x1": 0.04,
          "y1": 0.20,
          "x2": 0.20,
          "y2": 0.88
         }

        self.right_box = {
          "x1": 0.80,
          "y1": 0.20,
          "x2": 0.96,
          "y2": 0.88
         }

        # Başlangıç seçimleri
        self.gesture_mode = "classic"
        self.presentation_type = "pdf"

        # self.choose_gesture_mode()
        # self.choose_presentation_type()
        self.update_top_status(self.tr_text("ready"))
        self.update_footer_status()
        self.refresh_selection_cards()
        self.update_selection_summary()
        self.update_toolbar_for_presentation_type()

    def apply_modern_style(self):
        if getattr(self, "app_theme", "light") == "dark":
            self.setStyleSheet("""
            QMainWindow {
                background-color: #0f172a;
            }

            QFrame#headerCard,
            QFrame#selectionCardFrame,
            QFrame#cameraCard {
                background-color: #111827;
                border: 1px solid #334155;
                border-radius: 14px;
            }

            QLabel {
                color: #e5e7eb;
                font-family: Segoe UI;
            }

            QLabel#mainTitle {
                font-size: 25px;
                font-weight: 800;
                color: #f8fafc;
                border: none;
                background-color: transparent;
                letter-spacing: 0.2px;
            }

            QLabel#subtitleLabel {
                font-size: 13.5px;
                color: #94a3b8;
                border: none;
                background-color: transparent;
            }

            QLabel#statusLabel {
                background-color: transparent;
                color: #cbd5e1;
                border-top: 1px solid #334155;
                border-left: none;
                border-right: none;
                border-bottom: none;
                border-radius: 0px;
                padding: 8px 0px 0px 0px;
                font-size: 13px;
            }

            QPushButton {
                background-color: #1e293b;
                color: #e5e7eb;
                border: 1px solid #475569;
                border-radius: 8px;
                padding: 9px 14px;
                font-size: 13.2px;
                font-family: Segoe UI;
            }

            QPushButton:hover {
                background-color: #243449;
                border: 1px solid #60a5fa;
            }

            QPushButton:pressed {
                background-color: #1d4ed8;
            }

            QPushButton:disabled {
                background-color: #172033;
                color: #64748b;
                border: 1px solid #334155;
            }

            QPushButton#exitButton {
                color: #fecaca;
                border: 1px solid #7f1d1d;
                background-color: #3f1518;
            }

            QPushButton#exitButton:hover {
                background-color: #7f1d1d;
                border: 1px solid #ef4444;
            }

            QLabel#sectionTitle {
                font-size: 16px;
                font-weight: 800;
                color: #f8fafc;
                border: none;
                background-color: transparent;
                margin-top: 1px;
                margin-bottom: 2px;
            }

            QFrame#presentationCard,
            QFrame#modeCard {
                background-color: #1e293b;
                border: 1.5px solid #334155;
                border-radius: 13px;
            }

            QFrame#presentationCard:hover,
            QFrame#modeCard:hover {
                border: 1.5px solid #60a5fa;
                background-color: #243449;
            }

            QFrame#presentationCard[selected="true"],
            QFrame#modeCard[selected="true"] {
                border: 2px solid #60a5fa;
                background-color: #1d3657;
            }

            QFrame#cardIconBox,
            QFrame#modeIconBox {
                background-color: #172554;
                border: none;
                border-radius: 12px;
            }

            QLabel#cardIcon, QLabel#modeIcon, QLabel#guideHandIcon, QLabel#animationPreview {
                color: #93c5fd;
                border: none;
                background-color: transparent;
                font-weight: 700;
            }

            QLabel#cardTitle {
                color: #f8fafc;
                font-size: 15.5px;
                font-weight: 800;
                border: none;
                background-color: transparent;
            }

            QLabel#cardDescription, QLabel#guideTitle {
                color: #cbd5e1;
                font-size: 12.7px;
                font-weight: 500;
                border: none;
                background-color: transparent;
            }

            QFrame#guideStrip,
            QFrame#gifPreviewBox {
                background-color: #111827;
                border: 1px solid #334155;
                border-radius: 9px;
            }

            QWidget#guideStepBox {
                background-color: transparent;
                border: none;
            }

            QLabel#guideStepText {
                color: #e5e7eb;
                font-size: 11.5px;
                border: none;
                background-color: transparent;
            }

            QLabel#guideArrow {
                color: #cbd5e1;
                font-size: 15px;
                font-weight: 700;
                border: none;
                background-color: transparent;
                min-width: 38px;
            }

            QLabel#gifTag, QLabel#playIcon {
                background-color: #334155;
                color: #ffffff;
                border: none;
            }

            QLabel#gifText {
                color: #94a3b8;
                font-size: 11.5px;
                border: none;
                background-color: transparent;
            }

            QLabel#animationPreview {
                color: #94a3b8;
                font-size: 10.5px;
                border: 1px dashed #475569;
                border-radius: 8px;
                background-color: #0f172a;
            }

            QPushButton#startSelectionButton {
                background-color: #2563eb;
                color: white;
                border: none;
                border-radius: 9px;
                padding: 5px 20px;
                font-size: 15px;
                font-weight: 800;
                min-height: 28px;
                max-height: 36px;
            }

            QPushButton#startSelectionButton:hover {
                background-color: #1d4ed8;
            }

            QPushButton#resetSelectionButton, QPushButton#selectionToggleButton, QPushButton#quickSettingsButton {
                background-color: #172554;
                color: #bfdbfe;
                border: 1px solid #1d4ed8;
                border-radius: 9px;
                padding: 5px 12px;
                font-size: 12.5px;
                font-weight: 700;
            }

            QLabel#selectionSummary {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 8px 14px;
                font-size: 12.5px;
                color: #e5e7eb;
                font-weight: 600;
            }

            QLabel#pdfViewer {
                border: 1px solid #334155;
                border-radius: 12px;
                background-color: #111827;
                font-size: 15px;
                color: #cbd5e1;
                padding: 12px;
            }

            QLabel#cameraPreview {
                border: 2px solid #60a5fa;
                border-radius: 8px;
                background-color: #0f172a;
                color: #cbd5e1;
                font-size: 13px;
                font-weight: 600;
            }

            QLabel#cameraTitle {
                font-size: 14px;
                font-weight: 800;
                color: #f8fafc;
                border: none;
                background-color: transparent;
            }

            QLabel#cameraStatusPassive {
                background-color: #1e293b;
                color: #94a3b8;
                border: 1px solid #334155;
                border-radius: 10px;
                padding: 3px 8px;
                font-size: 12px;
            }

            QLabel#cameraStatusActive {
                background-color: #14532d;
                color: #bbf7d0;
                border: 1px solid #22c55e;
                border-radius: 10px;
                padding: 3px 8px;
                font-size: 12px;
            }

            QLabel#cameraInfo {
                color: #94a3b8;
                font-size: 12px;
                border: none;
                background-color: transparent;
            }



            QPushButton#smallHelpButton {
                background-color: #ffffff;
                color: #1d4ed8;
                border: 1px solid #bfdbfe;
                border-radius: 8px;
                padding: 3px 8px;
                font-size: 11.5px;
                font-weight: 800;
            }

            QPushButton#smallHelpButton:hover {
                background-color: #dbeafe;
                border: 1px solid #2563eb;
            }

            QLabel#footerBar {
                background-color: #111827;
                color: #cbd5e1;
                border-top: 1px solid #334155;
                border-radius: 0px;
                padding: 8px 14px;
                font-size: 12.5px;
            }

            /* Daha yumuşak koyu tema düzeltmeleri */
            QMainWindow {
                background-color: #101827;
            }

            QFrame#headerCard,
            QFrame#selectionCardFrame,
            QFrame#cameraCard {
                background-color: #172033;
                border: 1px solid #2f3d52;
                border-radius: 15px;
            }

            QFrame#presentationCard,
            QFrame#modeCard {
                background-color: #1b2638;
                border: 1.5px solid #35445c;
                border-radius: 13px;
            }

            QFrame#presentationCard:hover,
            QFrame#modeCard:hover {
                border: 1.5px solid #60a5fa;
                background-color: #20314a;
            }

            QFrame#presentationCard[selected="true"],
            QFrame#modeCard[selected="true"] {
                border: 2px solid #3b82f6;
                background-color: #1e3a5f;
            }

            QFrame#guideStrip,
            QFrame#gifPreviewBox {
                background-color: #f8fafc;
                border: 1px solid #cbd5e1;
                border-radius: 9px;
            }

            QLabel#guideStepText {
                color: #0f172a;
            }

            QLabel#guideArrow {
                color: #334155;
            }

            QLabel#animationPreview {
                color: #64748b;
                border: 1px dashed #cbd5e1;
                background-color: #ffffff;
            }

            QPushButton#smallHelpButton {
                background-color: #ffffff;
                color: #1d4ed8;
                border: 1px solid #bfdbfe;
                border-radius: 8px;
                padding: 0px 6px;
                font-size: 12px;
                font-weight: 700;
            }

            QPushButton#smallHelpButton:hover {
                background-color: #dbeafe;
                border: 1px solid #2563eb;
            }

            QPushButton#quickSettingsButton,
            QPushButton#resetSelectionButton,
            QPushButton#selectionToggleButton {
                background-color: #233554;
                color: #dbeafe;
                border: 1px solid #3b82f6;
                border-radius: 9px;
                padding: 5px 12px;
                font-size: 12.5px;
                font-weight: 700;
            }

            QPushButton#quickSettingsButton:hover,
            QPushButton#resetSelectionButton:hover,
            QPushButton#selectionToggleButton:hover {
                background-color: #1d4ed8;
                color: #ffffff;
            }

            QLabel#selectionSummary,
            QLabel#pdfViewer {
                background-color: #172033;
                border: 1px solid #2f3d52;
                color: #e5e7eb;
            }
            """)
            return

        self.setStyleSheet("""
            QMainWindow {
                background-color: #f4f7fb;
            }

            QFrame#headerCard {
                background-color: rgba(255, 255, 255, 0.96);
                border: 1px solid #e2e8f0;
                border-radius: 14px;
            }

            QLabel {
                color: #1f2937;
                font-family: Segoe UI;
            }

            QLabel#mainTitle {
                font-size: 25px;
                font-weight: 800;
                color: #0f172a;
                border: none;
                background-color: transparent;
                letter-spacing: 0.2px;
            }

            QLabel#subtitleLabel {
                font-size: 13.5px;
                color: #64748b;
                border: none;
                background-color: transparent;
            }

            QLabel#statusLabel {
                background-color: transparent;
                color: #334155;
                border-top: 1px solid #e2e8f0;
                border-left: none;
                border-right: none;
                border-bottom: none;
                border-radius: 0px;
                padding: 8px 0px 0px 0px;
                font-size: 13px;
            }

            QPushButton {
                background-color: #ffffff;
                color: #1f2937;
                border: 1px solid #cfd8e3;
                border-radius: 8px;
                padding: 9px 14px;
                font-size: 13.2px;
                font-family: Segoe UI;
            }

            QPushButton:hover {
                background-color: #eef5ff;
                border: 1px solid #3b82f6;
            }

            QPushButton:pressed {
                background-color: #dbeafe;
            }

            QPushButton:disabled {
                background-color: #f1f5f9;
                color: #94a3b8;
                border: 1px solid #dbe1ea;
            }

            QPushButton#exitButton {
                color: #dc2626;
                border: 1px solid #fecaca;
                background-color: #fff7f7;
            }

            QPushButton#exitButton:hover {
                background-color: #fee2e2;
                border: 1px solid #ef4444;
            }

            QFrame#selectionCardFrame {
                background-color: rgba(255, 255, 255, 0.98);
                border: 1px solid #cfd8e3;
                border-radius: 16px;
            }

            QLabel#sectionTitle {
                font-size: 16px;
                font-weight: 800;
                color: #0f172a;
                border: none;
                background-color: transparent;
                margin-top: 1px;
                margin-bottom: 2px;
            }

            QFrame#presentationCard,
            QFrame#modeCard {
                background-color: #ffffff;
                border: 1.5px solid #d7e0ec;
                border-radius: 13px;
            }

            QFrame#presentationCard:hover,
            QFrame#modeCard:hover {
                border: 1.5px solid #93c5fd;
                background-color: #fbfdff;
            }

            QFrame#presentationCard[selected="true"],
            QFrame#modeCard[selected="true"] {
                border: 2px solid #2563eb;
                background-color: #f8fbff;
            }

            QFrame#cardIconBox,
            QFrame#modeIconBox {
                background-color: #eff6ff;
                border: none;
                border-radius: 12px;
            }

            QLabel#cardIcon {
                color: #2563eb;
                font-size: 36px;
                border: none;
                background-color: transparent;
            }

            QLabel#modeIcon {
                color: #2563eb;
                font-size: 34px;
                border: none;
                background-color: transparent;
            }

            QLabel#cardTitle {
                color: #0f172a;
                font-size: 15.5px;
                font-weight: 800;
                border: none;
                background-color: transparent;
            }

            QLabel#cardDescription {
                color: #334155;
                font-size: 12.7px;
                font-weight: 500;
                border: none;
                background-color: transparent;
            }

            QLabel#guideTitle {
                color: #334155;
                font-size: 12px;
                font-weight: 600;
                border: none;
                background-color: transparent;
            }

            QFrame#guideStrip,
            QFrame#gifPreviewBox {
                background-color: #ffffff;
                border: 1px solid #dbe3ee;
                border-radius: 9px;
            }

            QWidget#guideStepBox {
                background-color: transparent;
                border: none;
            }

            QLabel#guideHandIcon {
                color: #2563eb;
                font-size: 27px;
                border: none;
                background-color: transparent;
                font-weight: 700;
            }

            QLabel#guideStepText {
                color: #0f172a;
                font-size: 11.5px;
                border: none;
                background-color: transparent;
            }

            QLabel#guideArrow {
                color: #334155;
                font-size: 15px;
                font-weight: 700;
                border: none;
                background-color: transparent;
                min-width: 38px;
            }

            QLabel#gifTag {
                background-color: #6b7280;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                padding: 1px 4px;
                font-size: 10px;
                font-weight: 800;
            }

            QLabel#playIcon {
                background-color: #6b7280;
                color: #ffffff;
                border: none;
                border-radius: 15px;
                font-size: 16px;
                min-width: 30px;
                min-height: 30px;
                max-width: 30px;
                max-height: 30px;
            }

            QLabel#gifText {
                color: #475569;
                font-size: 11.5px;
                border: none;
                background-color: transparent;
            }

            QLabel#animationPreview {
                color: #64748b;
                font-size: 10.5px;
                border: 1px dashed #cbd5e1;
                border-radius: 8px;
                background-color: #f8fafc;
            }

            QPushButton#startSelectionButton {
                background-color: #2563eb;
                color: white;
                border: none;
                border-radius: 9px;
                padding: 5px 20px;
                font-size: 15px;
                font-weight: 800;
                min-height: 28px;
                max-height: 36px;
            }

            QPushButton#startSelectionButton:hover {
                background-color: #1d4ed8;
            }

            QPushButton#resetSelectionButton,
            QPushButton#quickSettingsButton {
                background-color: #ffffff;
                color: #2563eb;
                border: 1px solid #bfdbfe;
                border-radius: 9px;
                padding: 5px 12px;
                font-size: 12.5px;
                font-weight: 700;
            }

            QPushButton#resetSelectionButton:hover,
            QPushButton#quickSettingsButton:hover {
                background-color: #eff6ff;
                border: 1px solid #2563eb;
            }

            QLabel#selectionSummary {
                background-color: #f8fafc;
                border: 1px solid #dbe3ee;
                border-radius: 8px;
                padding: 8px 14px;
                font-size: 12.5px;
                color: #0f172a;
                font-weight: 600;
            }

            QPushButton#selectionToggleButton {
                background-color: #ffffff;
                color: #2563eb;
                border: 1px solid #bfdbfe;
                border-radius: 13px;
                padding: 6px 15px;
                font-size: 12.5px;
                font-weight: 700;
                max-width: 380px;
            }

            QPushButton#selectionToggleButton:hover {
                background-color: #eff6ff;
                border: 1px solid #2563eb;
            }

            QLabel#pdfViewer {
                border: 1px solid #cbd5e1;
                border-radius: 12px;
                background-color: #ffffff;
                font-size: 15px;
                color: #475569;
                padding: 12px;
            }

            QFrame#cameraCard {
                background-color: #ffffff;
                border: 1px solid #dbe3ee;
                border-radius: 13px;
            }

            QLabel#cameraPreview {
                border: 2px solid #2563eb;
                border-radius: 8px;
                background-color: #e9fbff;
                color: #334155;
                font-size: 13px;
                font-weight: 600;
            }

            QLabel#cameraTitle {
                font-size: 14px;
                font-weight: 800;
                color: #0f172a;
                border: none;
                background-color: transparent;
            }

            QLabel#cameraStatusPassive {
                background-color: #f1f5f9;
                color: #64748b;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 3px 8px;
                font-size: 12px;
            }

            QLabel#cameraStatusActive {
                background-color: #dcfce7;
                color: #15803d;
                border: 1px solid #86efac;
                border-radius: 10px;
                padding: 3px 8px;
                font-size: 12px;
            }

            QLabel#cameraInfo {
                color: #64748b;
                font-size: 12px;
                border: none;
                background-color: transparent;
            }

            QLabel#footerBar {
                background-color: #ffffff;
                color: #475569;
                border-top: 1px solid #e2e8f0;
                border-radius: 0px;
                padding: 8px 14px;
                font-size: 12.5px;
            }
        """)

    def tr_text(self, key):
        texts = {
            "tr": {
                "window_title": "Jest Tabanlı Sunum Sistemi",
                "main_title": "Jest Tabanlı Akıllı Sunum ve Çizim Sistemi",
                "subtitle": "Jestlerle sunum yapın, çizim yapın ve sunum akışınızı temassız yönetin.",
                "ready": "Hazır",
                "pdf_placeholder": "📄\n\nPDF burada görüntülenecek",
                "camera_placeholder": "Kamera burada görüntülenecek",
                "drawing_panel": "Çizim Paneli",
                "pen": "Kalem",
                "clear": "Temizle",
                "close": "Kapat",
                "open_pdf": "📁  PDF Aç",
                "prev_page": "←  Önceki Sayfa",
                "next_page": "Sonraki Sayfa  →",
                "prev_slide": "←  Önceki Slayt",
                "next_slide": "Sonraki Slayt  →",
                "start_camera": "📷  Kamerayı Başlat",
                "presentation_screen": "🖥️  Sunum Ekranı",
                "camera_preview": "🎥  Kamera Önizleme",
                "clear_drawing": "🧹  Çizimi Temizle",
                "drawing_guide": "✍️  Çizim Rehberi",
                "drawing_guide_title": "PDF Çizim Rehberi",
                "drawing_guide_desc": "L hareketiyle çizimi aç, 2 parmakla konum al, 1 parmakla çiz.",
                "settings": "⚙️  Ayarlar",
                "quick_settings": "⚙️  Dil / Tema",
                "quick_settings_title": "Dil ve Tema Ayarları",
                "quick_settings_desc": "İlk ekrandan yalnızca arayüz dili ve tema seçimi değiştirilebilir.",
                "exit": "⏻  Çıkış",
                "section_presentation": "1. Sunum Türünü Seç",
                "section_gesture": "2. Kontrol Modunu Seç",
                "pdf_title": "PDF Sunumu",
                "pdf_desc": "Uygulama içindeki PDF kontrol edilir",
                "ppt_title": "PowerPoint Sunumu",
                "ppt_desc": "Açık PowerPoint sunumu kontrol edilir",
                "classic_title": "Klasik Mod",
                "classic_desc": "Açık el: Sonraki / Yumruk: Önceki",
                "swipe_title": "Sihirli Mod",
                "swipe_desc": "Sağa kaydır: Sonraki / Sola kaydır: Önceki",
                "guide": "Kullanım Rehberi  ⓘ",
                "guide_next": "Sonraki",
                "guide_previous": "Önceki",
                "watch_large": "▶ Büyük İzle",
                "classic_help_title": "Klasik Mod Kullanımı",
                "classic_help_desc": "Açık el sonraki sayfaya, yumruk önceki sayfaya geçiş yapar.",
                "swipe_help_title": "Sihirli Mod Kullanımı",
                "swipe_help_desc": "El sağ kutuya girerse sonraki, sol kutuya girerse önceki sayfaya geçilir.",
                "drawing_help_title": "PDF Çizim Kullanımı",
                "drawing_help_desc": "L hareketi çizimi açar; 2 parmak konum alır; 1 parmak çizer; 5 parmak temizler; yumruk çıkar.",
                "animation_missing": "Dosya bulunamadı",
                "start": "▶   Başlat",
                "reset_selection": "↺  Seçimi Sıfırla",
                "selected_mode": "Seçilen mod",
                "pdf": "PDF",
                "powerpoint": "PowerPoint",
                "classic": "Klasik",
                "classic_mode": "Klasik Mod",
                "swipe": "Sihirli",
                "swipe_mode": "Sihirli Mod",
                "show_selection": "▼ Seçim Panelini Göster",
                "hide_selection": "▲ Seçim Panelini Gizle",
                "camera_title": "Kamera Önizleme",
                "camera_passive": "● Pasif",
                "camera_active": "● Aktif",
                "camera_closed": "Kapalı",
                "camera_open": "Açık",
                "camera_info_start": 'Kamerayı başlatmak için "Kamerayı Başlat" düğmesine tıklayın.',
                "camera_info_active": "Kamera aktif. El hareketleri algılanıyor.",
                "camera_info_ppt": "PowerPoint modu aktif. Kamera önizleme üzerinden jestler algılanacak.",
                "camera_info_ppt_wait": "PowerPoint modu hazır. Kamerayı başlatmak için Kamerayı Başlat düğmesine tıklayın.",
                "camera_preview_wait": "Kamera başlatılınca görüntü burada görünecek.",
                "camera_already_active": "Kamera zaten açık",
                "system_ready": "Sistem hazır",
                "presentation_type": "Sunum türü",
                "control_mode": "Kontrol modu",
                "camera": "Kamera",
                "mode": "Mod",
                "settings_title": "Ayarlar",
                "language": "Dil Seçimi",
                "theme": "Tema Seçimi",
                "hand_preference": "El Tercihi",
                "pen_color": "Kalem Rengi",
                "pen_width": "Kalem Kalınlığı",
                "choose_color": "Renk Seç",
                "selected_color": "Seçili renk",
                "light_theme": "Açık Tema",
                "dark_theme": "Koyu Tema",
                "auto_hand": "Otomatik",
                "right_hand": "Sağ El",
                "left_hand": "Sol El",
                "thin": "İnce",
                "medium": "Orta",
                "thick": "Kalın",
                "save": "Kaydet",
                "cancel": "İptal",
                "defaults": "Varsayılana Dön",
                "settings_saved": "Ayarlar kaydedildi",
                "settings_defaulted": "Varsayılan ayarlar yüklendi",
                "selection_reset_done": "Seçim sıfırlandı",
                "pdf_selected_open_first": "PDF seçildi. Komutların aktif olması için önce PDF açın.",
                "ppt_selected_wait": "PowerPoint seçildi. PowerPoint dosyasını/slayt gösterisini açınca kamera önizleme otomatik açılacak.",
                "ppt_open_file_wait": "PowerPoint dosyasını açın. Uygulama algılanınca kamera önizleme otomatik başlayacak.",
                "ppt_detected_opening_camera": "PowerPoint algılandı. Kamera önizleme açılıyor...",
                "ppt_slideshow_detected_info": "PowerPoint slayt gösterisi algılandı. Jest komutları aktif.",
                "ppt_commands_active": "PowerPoint slayt gösterisi algılandı. Komutlar aktif.",
                "ppt_open_start_slideshow": "PowerPoint açık. Slayt gösterisini başlatınca ileri/geri komutları aktif olur.",
                "ppt_not_ready": "PowerPoint slayt gösterisi açık değil. Komutlar pasif.",
                "ppt_next_done": "PowerPoint → Sonraki slayt / animasyon",
                "ppt_prev_done": "PowerPoint → Önceki slayt",
                "ppt_connection_error": "PowerPoint bağlantı hatası",
                "open_pdf_first": "Önce PDF açmalısınız. Komutlar pasif.",
                "start_ppt_slideshow_first": "Önce PowerPoint slayt gösterisini başlatmalısınız. Komutlar pasif.",
                "pdf_loaded": "Yüklü PDF",
                "page": "Sayfa",
                "warning": "Uyarı",
                "open_pdf_before_presentation": "Önce bir PDF açmalısınız.",
                "camera_started": "Kamera başlatıldı.",
                "camera_stopped": "Kamera kapatıldı.",
                "ppt_closed_camera_closed": "PowerPoint kapandı. Kamera ve önizleme penceresi kapatıldı.",
                "classic_mode_selected_status": "● Klasik mod seçildi  |  Açık el: Sonraki  |  Yumruk: Önceki",
                "swipe_mode_selected_status": "● Sihirli mod seçildi  |  Sağa kaydır: Sonraki  |  Sola kaydır: Önceki",
                "control_mode_selected": "Kontrol modu seçildi",
                "gesture_open_hand_next": "Açık el algılandı → Sonraki sayfa",
                "gesture_fist_previous": "Yumruk algılandı → Önceki sayfa",
                "gesture_swipe_left": "Sihirli mod: Sol kutu → Önceki sayfa",
                "gesture_swipe_right": "Sihirli mod: Sağ kutu → Sonraki sayfa",
                "drawing_clear_hold": "Temizlemek için açık eli kısa süre sabit tut...",
                "drawing_cleared_touchless": "Çizim temassız olarak temizlendi. Çizim modu devam ediyor.",
                "drawing_closed_page_active": "Çizim modu kapatıldı. Sayfa geçişleri aktif.",
                "drawing_ready_two_finger": "Çizim modu hazırlandı. Elini 2 parmak konumuna getir.",
                "drawing_position_mode": "Konum alma modu: 2 parmakla noktayı ayarla.",
                "drawing_preparing": "Çizim hazırlanıyor...",
                "drawing_started": "Çizim başladı.",
                "drawing_in_progress": "Çizim yapılıyor.",
                "drawing_stopped": "Çizim durdu.",
                "drawing_mode_activated": "Çizim modu aktif edildi.",
                "pen_selected": "Kalem seçildi. 2 parmakla konum al, 1 parmakla çiz.",
                "drawing_panel_closed": "Çizim paneli kapatıldı.",
                "drawing_close_locked": "Çizim modu hazırlanıyor, kapatma kısa süreliğine kilitli.",
                "drawing_closed_controls_active": "Çizim modu kapatıldı. Sayfa geçişleri tekrar aktif.",
                "drawing_mode_opened": "Çizim modu açıldı. 2 parmak: konum, 1 parmak: çiz, 5 parmak: temizle.",
                "drawing_mode_opened_prepare": "Çizim modu açıldı. Elini hazırla, sonra 2 parmakla konum al.",
                "drawing_cleared": "PDF üzerindeki çizim temizlendi.",
            },
            "en": {
                "window_title": "Gesture-Based Presentation System",
                "main_title": "Gesture-Based Smart Presentation and Drawing System",
                "subtitle": "Control presentations, draw, and manage the flow hands-free with gestures.",
                "ready": "Ready",
                "pdf_placeholder": "📄\n\nPDF will be displayed here",
                "camera_placeholder": "Camera preview will be displayed here",
                "drawing_panel": "Drawing Panel",
                "pen": "Pen",
                "clear": "Clear",
                "close": "Close",
                "open_pdf": "📁  Open PDF",
                "prev_page": "←  Previous Page",
                "next_page": "Next Page  →",
                "prev_slide": "←  Previous Slide",
                "next_slide": "Next Slide  →",
                "start_camera": "📷  Start Camera",
                "presentation_screen": "🖥️  Presentation Screen",
                "camera_preview": "🎥  Camera Preview",
                "clear_drawing": "🧹  Clear Drawing",
                "drawing_guide": "✍️  Drawing Guide",
                "drawing_guide_title": "PDF Drawing Guide",
                "drawing_guide_desc": "Use L gesture to open drawing, two fingers to position, one finger to draw.",
                "settings": "⚙️  Settings",
                "quick_settings": "⚙️  Language / Theme",
                "quick_settings_title": "Language and Theme Settings",
                "quick_settings_desc": "Only interface language and theme can be changed from the start screen.",
                "exit": "⏻  Exit",
                "section_presentation": "1. Select Presentation Type",
                "section_gesture": "2. Select Control Mode",
                "pdf_title": "PDF Presentation",
                "pdf_desc": "Controls the PDF inside the application",
                "ppt_title": "PowerPoint Presentation",
                "ppt_desc": "Controls an open PowerPoint slideshow",
                "classic_title": "Classic Mode",
                "classic_desc": "Open hand: Next / Fist: Previous",
                "swipe_title": "Magic Mode",
                "swipe_desc": "Swipe right: Next / Swipe left: Previous",
                "guide": "User Guide  ⓘ",
                "guide_next": "Next",
                "guide_previous": "Previous",
                "watch_large": "▶ Watch Large",
                "classic_help_title": "Classic Mode Guide",
                "classic_help_desc": "Open hand moves to the next page; fist moves to the previous page.",
                "swipe_help_title": "Magic Mode Guide",
                "swipe_help_desc": "Move the hand into the right zone for next, or into the left zone for previous.",
                "drawing_help_title": "PDF Drawing Guide",
                "drawing_help_desc": "L gesture opens drawing; two fingers position; one finger draws; five fingers clear; fist exits.",
                "animation_missing": "File not found",
                "start": "▶   Start",
                "reset_selection": "↺  Reset Selection",
                "selected_mode": "Selected mode",
                "pdf": "PDF",
                "powerpoint": "PowerPoint",
                "classic": "Classic",
                "classic_mode": "Classic Mode",
                "swipe": "Magic",
                "swipe_mode": "Magic Mode",
                "show_selection": "▼ Show Selection Panel",
                "hide_selection": "▲ Hide Selection Panel",
                "camera_title": "Camera Preview",
                "camera_passive": "● Passive",
                "camera_active": "● Active",
                "camera_closed": "Off",
                "camera_open": "On",
                "camera_info_start": 'Click "Start Camera" to activate the camera.',
                "camera_info_active": "Camera is active. Hand gestures are being detected.",
                "camera_info_ppt": "PowerPoint mode is active. Gestures will be detected through the camera preview.",
                "camera_info_ppt_wait": "PowerPoint mode is ready. Click Start Camera to begin camera tracking.",
                "camera_preview_wait": "Camera view will appear here after starting the camera.",
                "camera_already_active": "Camera is already active",
                "system_ready": "System ready",
                "presentation_type": "Presentation type",
                "control_mode": "Control mode",
                "camera": "Camera",
                "mode": "Mode",
                "settings_title": "Settings",
                "language": "Language",
                "theme": "Theme",
                "hand_preference": "Hand Preference",
                "pen_color": "Pen Color",
                "pen_width": "Pen Thickness",
                "choose_color": "Choose Color",
                "selected_color": "Selected color",
                "light_theme": "Light Theme",
                "dark_theme": "Dark Theme",
                "auto_hand": "Automatic",
                "right_hand": "Right Hand",
                "left_hand": "Left Hand",
                "thin": "Thin",
                "medium": "Medium",
                "thick": "Thick",
                "save": "Save",
                "cancel": "Cancel",
                "defaults": "Restore Defaults",
                "settings_saved": "Settings saved",
                "settings_defaulted": "Default settings restored",
                "selection_reset_done": "Selection reset",
                "pdf_selected_open_first": "PDF selected. Open a PDF first to activate commands.",
                "ppt_selected_wait": "PowerPoint selected. Camera preview will open automatically after a PowerPoint file or slideshow is detected.",
                "ppt_open_file_wait": "Open the PowerPoint file. Camera preview will start automatically when the app detects it.",
                "ppt_detected_opening_camera": "PowerPoint detected. Opening camera preview...",
                "ppt_slideshow_detected_info": "PowerPoint slideshow detected. Gesture commands are active.",
                "ppt_commands_active": "PowerPoint slideshow detected. Commands are active.",
                "ppt_open_start_slideshow": "PowerPoint is open. Start the slideshow to activate next/previous commands.",
                "ppt_not_ready": "PowerPoint slideshow is not open. Commands are disabled.",
                "ppt_next_done": "PowerPoint → Next slide / animation",
                "ppt_prev_done": "PowerPoint → Previous slide",
                "ppt_connection_error": "PowerPoint connection error",
                "open_pdf_first": "Open a PDF first. Commands are disabled.",
                "start_ppt_slideshow_first": "Start the PowerPoint slideshow first. Commands are disabled.",
                "pdf_loaded": "Loaded PDF",
                "page": "Page",
                "warning": "Warning",
                "open_pdf_before_presentation": "Open a PDF first.",
                "camera_started": "Camera started.",
                "camera_stopped": "Camera stopped.",
                "ppt_closed_camera_closed": "PowerPoint was closed. Camera and preview window were closed.",
                "classic_mode_selected_status": "● Classic mode selected  |  Open hand: Next  |  Fist: Previous",
                "swipe_mode_selected_status": "● Magic mode selected  |  Swipe right: Next  |  Swipe left: Previous",
                "control_mode_selected": "Control mode selected",
                "gesture_open_hand_next": "Open hand detected → Next page",
                "gesture_fist_previous": "Fist detected → Previous page",
                "gesture_swipe_left": "Magic mode: Left zone → Previous page",
                "gesture_swipe_right": "Magic mode: Right zone → Next page",
                "drawing_clear_hold": "Hold open hand briefly to clear...",
                "drawing_cleared_touchless": "Drawing cleared by gesture. Drawing mode continues.",
                "drawing_closed_page_active": "Drawing mode closed. Page controls are active.",
                "drawing_ready_two_finger": "Drawing mode is ready. Move your hand to two-finger position.",
                "drawing_position_mode": "Positioning mode: adjust the point with two fingers.",
                "drawing_preparing": "Preparing drawing...",
                "drawing_started": "Drawing started.",
                "drawing_in_progress": "Drawing in progress.",
                "drawing_stopped": "Drawing stopped.",
                "drawing_mode_activated": "Drawing mode activated.",
                "pen_selected": "Pen selected. Use two fingers to position, one finger to draw.",
                "drawing_panel_closed": "Drawing panel closed.",
                "drawing_close_locked": "Drawing mode is preparing; closing is briefly locked.",
                "drawing_closed_controls_active": "Drawing mode closed. Page controls are active again.",
                "drawing_mode_opened": "Drawing mode opened. 2 fingers: position, 1 finger: draw, 5 fingers: clear.",
                "drawing_mode_opened_prepare": "Drawing mode opened. Prepare your hand, then position with two fingers.",
                "drawing_cleared": "PDF drawing cleared.",
            }
        }
        language = getattr(self, "app_language", "tr")
        return texts.get(language, texts["tr"]).get(key, texts["tr"].get(key, key))

    def update_static_texts(self):
        self.setWindowTitle(self.tr_text("window_title"))

        if hasattr(self, "title_label"):
            self.title_label.setText(self.tr_text("main_title"))
            self.subtitle_label.setText(self.tr_text("subtitle"))

        if hasattr(self, "pdf_label") and self.current_pdf_pixmap is None:
            self.pdf_label.setText(self.tr_text("pdf_placeholder"))

        if hasattr(self, "camera_label") and self.cap is None:
            self.camera_label.setText(self.tr_text("camera_placeholder"))

        if hasattr(self, "drawing_panel_title"):
            self.drawing_panel_title.setText(self.tr_text("drawing_panel"))
            self.pen_button.setText(self.tr_text("pen"))
            self.clear_panel_button.setText(self.tr_text("clear"))
            self.close_panel_button.setText(self.tr_text("close"))

        if hasattr(self, "open_pdf_button"):
            self.open_pdf_button.setText(self.tr_text("open_pdf"))
            self.camera_button.setText(self.tr_text("start_camera"))
            self.presentation_button.setText(self.tr_text("presentation_screen"))
            self.camera_preview_button.setText(self.tr_text("camera_preview"))
            self.clear_drawing_button.setText(self.tr_text("clear_drawing"))
            if hasattr(self, "drawing_guide_button"):
                self.drawing_guide_button.setText(self.tr_text("drawing_guide"))
            if hasattr(self, "drawing_guide_title_label"):
                self.drawing_guide_title_label.setText(self.tr_text("drawing_guide_title"))
            if hasattr(self, "drawing_guide_desc_label"):
                self.drawing_guide_desc_label.setText(self.tr_text("drawing_guide_desc"))
            self.settings_button.setText(self.tr_text("settings"))
            self.exit_button.setText(self.tr_text("exit"))

        if hasattr(self, "presentation_title_label"):
            self.presentation_title_label.setText(self.tr_text("section_presentation"))
            self.gesture_title_label.setText(self.tr_text("section_gesture"))
            self.pdf_card.update_text(self.tr_text("pdf_title"), self.tr_text("pdf_desc"))
            self.ppt_card.update_text(self.tr_text("ppt_title"), self.tr_text("ppt_desc"))
            self.classic_card.update_text(
                self.tr_text("classic_title"),
                self.tr_text("classic_desc"),
                self.tr_text("guide"),
                self.tr_text("guide_next"),
                self.tr_text("guide_previous"),
                self.tr_text("watch_large")
            )
            self.swipe_card.update_text(
                self.tr_text("swipe_title"),
                self.tr_text("swipe_desc"),
                self.tr_text("guide"),
                self.tr_text("guide_next"),
                self.tr_text("guide_previous"),
                self.tr_text("watch_large")
            )

            suffix = "_en" if getattr(self, "app_language", "tr") == "en" else ""
            self.classic_card.update_animation(f"assets/animations/classic_mode{suffix}.gif")
            self.swipe_card.update_animation(f"assets/animations/swipe_mode{suffix}.gif")

            self.selection_start_button.setText(self.tr_text("start"))
            self.selection_reset_button.setText(self.tr_text("reset_selection"))
            if hasattr(self, "selection_settings_button"):
                self.selection_settings_button.setText(self.tr_text("quick_settings"))

        if hasattr(self, "camera_title_label"):
            self.camera_title_label.setText(self.tr_text("camera_title"))
            if self.cap is None:
                self.camera_status_badge.setText(self.tr_text("camera_passive"))
                if self.presentation_type == "powerpoint":
                    self.camera_info_label.setText(self.tr_text("camera_info_ppt"))
                else:
                    self.camera_info_label.setText(self.tr_text("camera_info_start"))
            else:
                self.camera_status_badge.setText(self.tr_text("camera_active"))
                self.camera_info_label.setText(self.tr_text("camera_info_active"))

        self.update_toolbar_for_presentation_type()
        self.update_selection_summary()
        if hasattr(self, "selection_toggle_button") and self.selection_toggle_button.isVisible():
            type_text = self.tr_text("pdf") if self.presentation_type == "pdf" else self.tr_text("powerpoint")
            mode_text = self.tr_text("classic") if self.gesture_mode == "classic" else self.tr_text("swipe")
            if hasattr(self, "selection_area") and self.selection_area.isVisible():
                self.selection_toggle_button.setText(self.tr_text("hide_selection"))
            else:
                self.selection_toggle_button.setText(f"{self.tr_text('show_selection')}  ({type_text} + {mode_text})")

    def open_quick_settings_dialog(self):
        """İlk seçim ekranı için sade ayarlar: sadece Dil + Tema."""
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr_text("quick_settings_title"))
        dialog.setModal(True)
        dialog.setMinimumWidth(420)
        dialog.setStyleSheet(self._settings_dialog_style())

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)

        title = QLabel(self.tr_text("quick_settings_title"))
        title.setObjectName("settingsDialogTitle")
        layout.addWidget(title)

        desc = QLabel(self.tr_text("quick_settings_desc"))
        desc.setObjectName("settingsLabel")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        form_card = QFrame()
        form_card.setObjectName("settingsCard")
        form_layout = QVBoxLayout(form_card)
        form_layout.setContentsMargins(16, 14, 16, 14)
        form_layout.setSpacing(12)

        def add_combo_row(label_text, combo):
            row = QHBoxLayout()
            row.setSpacing(12)
            label = QLabel(label_text)
            label.setObjectName("settingsLabel")
            label.setMinimumWidth(120)
            combo.setMinimumHeight(34)
            row.addWidget(label)
            row.addWidget(combo, stretch=1)
            form_layout.addLayout(row)

        language_combo = QComboBox()
        language_combo.addItem("Türkçe", "tr")
        language_combo.addItem("English", "en")
        language_combo.setCurrentIndex(0 if getattr(self, "app_language", "tr") == "tr" else 1)
        add_combo_row(self.tr_text("language"), language_combo)

        theme_combo = QComboBox()
        theme_combo.addItem(self.tr_text("light_theme"), "light")
        theme_combo.addItem(self.tr_text("dark_theme"), "dark")
        theme_combo.setCurrentIndex(0 if getattr(self, "app_theme", "light") == "light" else 1)
        add_combo_row(self.tr_text("theme"), theme_combo)

        layout.addWidget(form_card)

        button_row = QHBoxLayout()
        button_row.setSpacing(10)
        cancel_button = QPushButton(self.tr_text("cancel"))
        save_button = QPushButton(self.tr_text("save"))
        save_button.setObjectName("saveSettingsButton")

        button_row.addStretch()
        button_row.addWidget(cancel_button)
        button_row.addWidget(save_button)
        layout.addLayout(button_row)

        def save_quick_settings():
            self.app_language = language_combo.currentData()
            self.app_theme = theme_combo.currentData()

            self.apply_modern_style()
            self.update_static_texts()
            self.update_top_status(self.tr_text("settings_saved"))
            self.update_footer_status()
            dialog.accept()

        cancel_button.clicked.connect(dialog.reject)
        save_button.clicked.connect(save_quick_settings)

        dialog.exec()

    def open_settings_dialog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr_text("settings_title"))
        dialog.setModal(True)
        dialog.setMinimumWidth(470)
        dialog.setStyleSheet(self._settings_dialog_style())

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)

        title = QLabel(self.tr_text("settings_title"))
        title.setObjectName("settingsDialogTitle")
        layout.addWidget(title)

        form_card = QFrame()
        form_card.setObjectName("settingsCard")
        form_layout = QVBoxLayout(form_card)
        form_layout.setContentsMargins(16, 14, 16, 14)
        form_layout.setSpacing(12)

        def add_combo_row(label_text, combo):
            row = QHBoxLayout()
            row.setSpacing(12)
            label = QLabel(label_text)
            label.setObjectName("settingsLabel")
            label.setMinimumWidth(145)
            combo.setMinimumHeight(34)
            row.addWidget(label)
            row.addWidget(combo, stretch=1)
            form_layout.addLayout(row)

        language_combo = QComboBox()
        language_combo.addItem("Türkçe", "tr")
        language_combo.addItem("English", "en")
        language_combo.setCurrentIndex(0 if getattr(self, "app_language", "tr") == "tr" else 1)
        add_combo_row(self.tr_text("language"), language_combo)

        theme_combo = QComboBox()
        theme_combo.addItem(self.tr_text("light_theme"), "light")
        theme_combo.addItem(self.tr_text("dark_theme"), "dark")
        theme_combo.setCurrentIndex(0 if getattr(self, "app_theme", "light") == "light" else 1)
        add_combo_row(self.tr_text("theme"), theme_combo)

        hand_combo = QComboBox()
        hand_combo.addItem(self.tr_text("auto_hand"), "auto")
        hand_combo.addItem(self.tr_text("right_hand"), "Right")
        hand_combo.addItem(self.tr_text("left_hand"), "Left")
        current_hand = getattr(self, "preferred_hand", "auto")
        hand_index = {"auto": 0, "Right": 1, "Left": 2}.get(current_hand, 0)
        hand_combo.setCurrentIndex(hand_index)
        add_combo_row(self.tr_text("hand_preference"), hand_combo)

        color_row = QHBoxLayout()
        color_row.setSpacing(12)
        color_label = QLabel(self.tr_text("pen_color"))
        color_label.setObjectName("settingsLabel")
        color_label.setMinimumWidth(145)
        selected_color = QColor(getattr(self, "pen_color", QColor("#ef4444")))

        color_preview = QLabel()
        color_preview.setObjectName("colorPreview")
        color_preview.setFixedSize(38, 28)

        choose_color_button = QPushButton(self.tr_text("choose_color"))
        choose_color_button.setMinimumHeight(34)

        def update_color_preview():
            color_preview.setStyleSheet(
                f"background-color: {selected_color.name()}; border: 1px solid #94a3b8; border-radius: 7px;"
            )
            color_preview.setToolTip(f"{self.tr_text('selected_color')}: {selected_color.name()}")

        def choose_color():
            nonlocal selected_color
            color = QColorDialog.getColor(selected_color, dialog, self.tr_text("pen_color"))
            if color.isValid():
                selected_color = color
                update_color_preview()

        choose_color_button.clicked.connect(choose_color)
        update_color_preview()

        color_row.addWidget(color_label)
        color_row.addWidget(color_preview)
        color_row.addWidget(choose_color_button, stretch=1)
        form_layout.addLayout(color_row)

        pen_width_combo = QComboBox()
        pen_width_combo.addItem(self.tr_text("thin"), 2)
        pen_width_combo.addItem(self.tr_text("medium"), 3)
        pen_width_combo.addItem(self.tr_text("thick"), 6)
        current_width = int(getattr(self, "pen_width", 3))
        if current_width <= 2:
            pen_width_combo.setCurrentIndex(0)
        elif current_width >= 6:
            pen_width_combo.setCurrentIndex(2)
        else:
            pen_width_combo.setCurrentIndex(1)
        add_combo_row(self.tr_text("pen_width"), pen_width_combo)

        layout.addWidget(form_card)

        button_row = QHBoxLayout()
        button_row.setSpacing(10)
        default_button = QPushButton(self.tr_text("defaults"))
        cancel_button = QPushButton(self.tr_text("cancel"))
        save_button = QPushButton(self.tr_text("save"))
        save_button.setObjectName("saveSettingsButton")

        button_row.addWidget(default_button)
        button_row.addStretch()
        button_row.addWidget(cancel_button)
        button_row.addWidget(save_button)
        layout.addLayout(button_row)

        def reset_defaults_in_dialog():
            nonlocal selected_color
            language_combo.setCurrentIndex(0)
            theme_combo.setCurrentIndex(0)
            hand_combo.setCurrentIndex(0)
            selected_color = QColor("#ef4444")
            update_color_preview()
            pen_width_combo.setCurrentIndex(1)

        def save_settings():
            self.app_language = language_combo.currentData()
            self.app_theme = theme_combo.currentData()
            self.preferred_hand = hand_combo.currentData()
            self.pen_color = QColor(selected_color)
            self.pen_width = int(pen_width_combo.currentData())

            self.apply_modern_style()
            self.update_static_texts()
            self.update_top_status(self.tr_text("settings_saved"))
            self.update_footer_status()
            self.draw_on_pdf()
            dialog.accept()

        default_button.clicked.connect(reset_defaults_in_dialog)
        cancel_button.clicked.connect(dialog.reject)
        save_button.clicked.connect(save_settings)

        dialog.exec()

    def _settings_dialog_style(self):
        if getattr(self, "app_theme", "light") == "dark":
            return """
                QDialog { background-color: #101827; }
                QFrame#settingsCard { background-color: #172033; border: 1px solid #2f3d52; border-radius: 14px; }
                QLabel#settingsDialogTitle { color: #f8fafc; font-size: 21px; font-weight: 800; }
                QLabel#settingsLabel { color: #e5e7eb; font-size: 13px; font-weight: 700; }
                QComboBox { background-color: #1b2638; color: #e5e7eb; border: 1px solid #3b4a63; border-radius: 8px; padding: 7px 10px; }
                QPushButton { background-color: #1b2638; color: #e5e7eb; border: 1px solid #3b4a63; border-radius: 8px; padding: 8px 14px; }
                QPushButton:hover { border: 1px solid #60a5fa; background-color: #20314a; }
                QPushButton#saveSettingsButton { background-color: #2563eb; color: white; border: none; font-weight: 800; }
            """
        return """
            QDialog { background-color: #f4f7fb; }
            QFrame#settingsCard { background-color: #ffffff; border: 1px solid #dbe3ee; border-radius: 14px; }
            QLabel#settingsDialogTitle { color: #0f172a; font-size: 21px; font-weight: 800; }
            QLabel#settingsLabel { color: #334155; font-size: 13px; font-weight: 700; }
            QComboBox { background-color: #ffffff; color: #1f2937; border: 1px solid #cfd8e3; border-radius: 8px; padding: 7px 10px; }
            QPushButton { background-color: #ffffff; color: #1f2937; border: 1px solid #cfd8e3; border-radius: 8px; padding: 8px 14px; }
            QPushButton:hover { border: 1px solid #2563eb; background-color: #eff6ff; }
            QPushButton#saveSettingsButton { background-color: #2563eb; color: white; border: none; font-weight: 800; }
        """

    def select_presentation_type(self, selected_type):
        self.presentation_type = selected_type
        self.refresh_selection_cards()
        self.update_selection_summary()
        self.update_toolbar_for_presentation_type()

    def select_gesture_mode(self, selected_mode):
        self.gesture_mode = selected_mode
        self.refresh_selection_cards()
        self.update_selection_summary()

    def refresh_selection_cards(self):
        if hasattr(self, "pdf_card"):
            self.pdf_card.set_selected(self.presentation_type == "pdf")
            self.ppt_card.set_selected(self.presentation_type == "powerpoint")

        if hasattr(self, "classic_card"):
            self.classic_card.set_selected(self.gesture_mode == "classic")
            self.swipe_card.set_selected(self.gesture_mode == "swipe")

    def update_selection_summary(self):
        type_text = self.tr_text("pdf") if self.presentation_type == "pdf" else self.tr_text("powerpoint")
        mode_text = self.tr_text("classic_mode") if self.gesture_mode == "classic" else self.tr_text("swipe_mode")

        if hasattr(self, "selection_summary_label"):
            self.selection_summary_label.setText(f"{self.tr_text('selected_mode')}: {type_text} + {mode_text}")

    def reset_selection(self):
        self.presentation_type = "pdf"
        self.gesture_mode = "classic"
        self.refresh_selection_cards()
        self.update_selection_summary()
        self.update_toolbar_for_presentation_type()
        self.update_top_status(self.tr_text("selection_reset_done"))
        self.update_footer_status()

        if hasattr(self, "content_container") and self.content_container.isVisible():
            self.configure_work_area_for_presentation_type()

    def open_animation_help(self, animation_type):
        """GIF rehberini küçük ayrı pencerede büyük gösterir."""
        suffix = "_en" if getattr(self, "app_language", "tr") == "en" else ""

        animation_map = {
            "classic": {
                "title": self.tr_text("classic_help_title"),
                "path": f"assets/animations/classic_mode{suffix}.gif",
                "desc": self.tr_text("classic_help_desc")
            },
            "swipe": {
                "title": self.tr_text("swipe_help_title"),
                "path": f"assets/animations/swipe_mode{suffix}.gif",
                "desc": self.tr_text("swipe_help_desc")
            },
            "drawing": {
                "title": self.tr_text("drawing_help_title"),
                "path": f"assets/animations/drawing_mode{suffix}.gif",
                "desc": self.tr_text("drawing_help_desc")
            }
        }

        item = animation_map.get(animation_type, animation_map["classic"])
        dialog = QDialog(self)
        dialog.setWindowTitle(item["title"])
        dialog.setModal(False)
        dialog.resize(760, 520)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)

        title = QLabel(item["title"])
        title.setObjectName("mainTitle")
        title.setAlignment(Qt.AlignCenter)

        desc = QLabel(item["desc"])
        desc.setObjectName("subtitleLabel")
        desc.setWordWrap(True)
        desc.setAlignment(Qt.AlignCenter)

        video_label = QLabel()
        video_label.setAlignment(Qt.AlignCenter)
        video_label.setMinimumSize(700, 394)
        video_label.setStyleSheet("""
            QLabel {
                background-color: #f8fafc;
                border: 1px solid #dbe3ee;
                border-radius: 14px;
                color: #64748b;
            }
        """)

        full_path = resource_path(item["path"])
        if os.path.exists(full_path):
            movie = QMovie(full_path)
            movie.setScaledSize(QSize(700, 394))
            video_label.setMovie(movie)
            dialog._movie_ref = movie
            movie.start()
        else:
            video_label.setText(f"{self.tr_text('animation_missing')}:\n{item['path']}")

        close_button = QPushButton(self.tr_text("close"))
        close_button.setFixedWidth(160)
        close_button.clicked.connect(dialog.close)

        layout.addWidget(title)
        layout.addWidget(desc)
        layout.addWidget(video_label, alignment=Qt.AlignCenter)
        layout.addWidget(close_button, alignment=Qt.AlignCenter)

        dialog.show()

    def apply_selection_start(self):
        self.refresh_selection_cards()
        self.update_selection_summary()
        self.update_top_status(self.tr_text("ready"))
        self.update_footer_status()
        self.update_toolbar_for_presentation_type()

        self.active_tool = None  # PowerPoint/PDF geçişinde çizim modu kapansın
        self.drawing_panel_visible = False
        self.last_detected_gesture = None
        self.gesture_hold_counter = 0
        self.last_gesture_time = 0
        self.last_edge_time = 0

        # İlk ekrandaki seçim alanı kapansın, çalışma alanı açılsın.
        self.selection_area.hide()
        self.selection_card_frame.show()

        if hasattr(self, "toolbar_container"):
            self.toolbar_container.show()

        if hasattr(self, "content_container"):
            self.content_container.show()

        if hasattr(self, "footer_label"):
            self.footer_label.show()

        self.configure_work_area_for_presentation_type()

        # Başlat sonrası, seçilen sunum gerçekten hazır olmadan komutları kilitli tut.
        # PDF için PDF açılana kadar; PowerPoint için slayt gösterisi başlayana kadar.
        if self.presentation_type == "pdf":
            self.stop_powerpoint_readiness_check()
            self.update_command_buttons_state()
            self.status_label.setText(self.tr_text("pdf_selected_open_first"))
        else:
            self.powerpoint_ready = False
            self.powerpoint_app_detected = False
            self.update_command_buttons_state()
            self.status_label.setText(self.tr_text("ppt_selected_wait"))
            if hasattr(self, "camera_info_label"):
                self.camera_info_label.setText(self.tr_text("ppt_open_file_wait"))
            # PowerPoint henüz açık değilken COM ile zorla başlatma yapılmaz.
            # Arka planda kısa aralıklarla sadece açık PowerPoint var mı kontrol edilir.
            self.start_powerpoint_readiness_check()

        type_text = self.tr_text("pdf") if self.presentation_type == "pdf" else self.tr_text("powerpoint")
        mode_text = self.tr_text("classic") if self.gesture_mode == "classic" else self.tr_text("swipe")

        self.selection_toggle_button.setText(f"{self.tr_text('show_selection')}  ({type_text} + {mode_text})")
        self.selection_toggle_button.show()
    def toggle_selection_panel(self):
        # Panel gösterildiğinde çalışma alanını gizliyoruz.
        # Böylece PDF/kamera ile seçim ekranı üst üste binmez.
        if hasattr(self, "selection_area") and self.selection_area.isVisible():
            self.selection_area.hide()

            if hasattr(self, "toolbar_container"):
                self.toolbar_container.show()

            if hasattr(self, "content_container"):
                self.content_container.show()

            if hasattr(self, "footer_label"):
                self.footer_label.show()

            self.update_toolbar_for_presentation_type()
            self.configure_work_area_for_presentation_type()

            type_text = self.tr_text("pdf") if self.presentation_type == "pdf" else self.tr_text("powerpoint")
            mode_text = self.tr_text("classic") if self.gesture_mode == "classic" else self.tr_text("swipe")

            self.selection_toggle_button.setText(f"{self.tr_text('show_selection')}  ({type_text} + {mode_text})")
        else:
            self.selection_card_frame.show()
            if hasattr(self, "selection_area"):
                self.selection_area.show()

            if hasattr(self, "toolbar_container"):
                self.toolbar_container.hide()

            if hasattr(self, "content_container"):
                self.content_container.hide()

            if hasattr(self, "footer_label"):
                self.footer_label.hide()

            self.selection_toggle_button.setText(self.tr_text("hide_selection"))

    def update_toolbar_for_presentation_type(self):
        if not hasattr(self, "open_pdf_button"):
            return

        is_pdf = self.presentation_type == "pdf"

        self.open_pdf_button.setVisible(is_pdf)
        self.presentation_button.setVisible(is_pdf)
        self.clear_drawing_button.setVisible(is_pdf)
        if hasattr(self, "drawing_guide_card"):
            self.drawing_guide_card.setVisible(is_pdf)

        if is_pdf:
            self.prev_button.setText(self.tr_text("prev_page"))
            self.next_button.setText(self.tr_text("next_page"))
        else:
            self.prev_button.setText(self.tr_text("prev_slide"))
            self.next_button.setText(self.tr_text("next_slide"))

        self.update_command_buttons_state()

    def update_command_buttons_state(self):
        """Sunum hazır olmadan komut butonlarını pasif tutar."""
        if not hasattr(self, "prev_button"):
            return

        if self.presentation_type == "pdf":
            pdf_ready = self.pdf_document is not None

            self.open_pdf_button.setEnabled(True)
            self.camera_button.setEnabled(pdf_ready)
            self.camera_preview_button.setEnabled(pdf_ready)
            self.presentation_button.setEnabled(pdf_ready)
            self.clear_drawing_button.setEnabled(pdf_ready)
            if hasattr(self, "drawing_guide_button"):
                self.drawing_guide_button.setEnabled(True)

            if not pdf_ready:
                self.prev_button.setEnabled(False)
                self.next_button.setEnabled(False)
            else:
                self.update_navigation_buttons()

        else:
            ppt_ready = bool(getattr(self, "powerpoint_ready", False))

            # PowerPoint modunda PDF butonları zaten gizli. Kamera açık kalabilir,
            # ama ileri/geri komutları slayt gösterisi açılmadan aktif olmaz.
            self.camera_button.setEnabled(True)
            self.camera_preview_button.setEnabled(True)
            self.prev_button.setEnabled(ppt_ready)
            self.next_button.setEnabled(ppt_ready)
            if hasattr(self, "drawing_guide_card"):
                self.drawing_guide_card.hide()

    def get_running_powerpoint_app(self):
        """Açık PowerPoint uygulamasını döndürür.

        Dispatch kullanılırsa PowerPoint kapalıyken uygulamayı arkadan başlatmaya çalışabilir
        ve bu da arayüzde donma hissi oluşturabilir. Bu yüzden sadece hâlihazırda
        çalışan PowerPoint nesnesi GetActiveObject ile aranır.
        """
        try:
            import pythoncom
            import win32com.client
            pythoncom.CoInitialize()
            return win32com.client.GetActiveObject("PowerPoint.Application")
        except Exception:
            return None

    def is_powerpoint_app_running(self):
        """PowerPoint uygulaması açık mı kontrol eder."""
        return self.get_running_powerpoint_app() is not None

    def is_powerpoint_slideshow_ready(self):
        """Açık PowerPoint slayt gösterisi var mı kontrol eder."""
        try:
            ppt = self.get_running_powerpoint_app()
            if ppt is None:
                return False
            return ppt.SlideShowWindows.Count > 0
        except Exception:
            return False

    def start_powerpoint_readiness_check(self):
        self.update_powerpoint_command_state()
        if hasattr(self, "powerpoint_check_timer") and not self.powerpoint_check_timer.isActive():
            # Çok sık COM kontrolü yapılmasın; PowerPoint açılırken donma hissini azaltır.
            self.powerpoint_check_timer.start(1500)

    def stop_powerpoint_readiness_check(self):
        self.powerpoint_ready = False
        self.powerpoint_app_detected = False
        if hasattr(self, "powerpoint_check_timer") and self.powerpoint_check_timer.isActive():
            self.powerpoint_check_timer.stop()

    def update_powerpoint_command_state(self):
        if self.presentation_type != "powerpoint":
            self.stop_powerpoint_readiness_check()
            return

        previous_app_state = bool(getattr(self, "powerpoint_app_detected", False))
        previous_ready_state = bool(getattr(self, "powerpoint_ready", False))

        ppt = self.get_running_powerpoint_app()
        self.powerpoint_app_detected = ppt is not None

        if not self.powerpoint_app_detected:
            self.powerpoint_ready = False

            # PowerPoint daha önce açıktı ve şimdi kapandıysa kamera önizleme de kapansın.
            if previous_app_state:
                self.close_camera_preview_window()
                self.stop_camera(show_status=False)
                self.status_label.setText(self.tr_text("ppt_closed_camera_closed"))

            self.update_command_buttons_state()
            if hasattr(self, "camera_info_label"):
                self.camera_info_label.setText(self.tr_text("ppt_open_file_wait"))
            return

        # PowerPoint uygulaması açıldığı anda kamera önizleme otomatik gelsin.
        # Böylece kullanıcı önce PowerPoint dosyasını açabilir, uygulama da beklerken donmaz.
        if not previous_app_state:
            self.status_label.setText(self.tr_text("ppt_detected_opening_camera"))
            self.open_camera_preview_window()
            if self.cap is None:
                self.start_camera()

        try:
            self.powerpoint_ready = ppt.SlideShowWindows.Count > 0
        except Exception:
            self.powerpoint_ready = False

        # PowerPoint uygulaması açık kalsa bile slayt gösterisinden çıkılmış olabilir.
        # Bu durumda kamera ve ayrı kamera önizleme penceresi açık kalmamalı.
        if previous_ready_state and not self.powerpoint_ready:
            self.close_camera_preview_window()
            self.stop_camera(show_status=False)
            self.status_label.setText(self.tr_text("ppt_closed_camera_closed"))

        self.update_command_buttons_state()

        if self.powerpoint_ready:
            # Slayt gösterisi yeniden başlatılırsa kamera tekrar açılsın.
            if self.camera_preview_window is None:
                self.open_camera_preview_window()
            if self.cap is None:
                self.start_camera()

            if hasattr(self, "camera_info_label"):
                self.camera_info_label.setText(self.tr_text("ppt_slideshow_detected_info"))
            if not previous_ready_state:
                self.status_label.setText(self.tr_text("ppt_commands_active"))
        else:
            if hasattr(self, "camera_info_label"):
                self.camera_info_label.setText(self.tr_text("ppt_open_start_slideshow"))

    def configure_work_area_for_presentation_type(self):
        if not hasattr(self, "pdf_panel"):
            return

        if self.presentation_type == "powerpoint":
            self.pdf_panel.hide()
            self.camera_card.setMinimumWidth(520)
            self.camera_card.setMaximumWidth(760)
            self.camera_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.camera_label.setFixedSize(460, 345)
            if hasattr(self, "drawing_guide_card"):
                self.drawing_guide_card.hide()
            if self.cap is None:
                self.camera_info_label.setText(self.tr_text("ppt_open_file_wait"))
            else:
                self.camera_info_label.setText(self.tr_text("camera_info_ppt"))
        else:
            self.pdf_panel.show()
            self.camera_card.setFixedWidth(430)
            self.camera_card.setMaximumWidth(430)
            self.camera_card.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
            self.pdf_label.setMinimumSize(900, 480)
            # Sağdaki kamera kartının dışına taşmaması için gömülü kamera sabit ve güvenli boyutta.
            # Altına çizim rehberi kartı geldiği için kamera yüksekliği biraz düşürüldü.
            self.camera_label.setFixedSize(390, 235)
            if hasattr(self, "drawing_guide_card"):
                self.drawing_guide_card.show()
            if self.cap is None:
                self.camera_info_label.setText(self.tr_text("camera_info_start"))

    def update_top_status(self, message=None):
        if message is None:
            message = self.tr_text("ready")
        mode_text = self.tr_text("classic") if self.gesture_mode == "classic" else self.tr_text("swipe")
        type_text = self.tr_text("pdf") if self.presentation_type == "pdf" else self.tr_text("powerpoint")

        self.status_label.setText(
            f"● {message}  |  {self.tr_text('presentation_type')}: {type_text}  |  {self.tr_text('control_mode')}: {mode_text}"
        )

    def update_footer_status(self):
        if not hasattr(self, "footer_label"):
            return

        camera_text = self.tr_text("camera_open") if self.cap is not None else self.tr_text("camera_closed")
        mode_text = self.tr_text("classic") if self.gesture_mode == "classic" else self.tr_text("swipe")
        type_text = self.tr_text("pdf") if self.presentation_type == "pdf" else self.tr_text("powerpoint")

        self.footer_label.setText(
            f"● {self.tr_text('camera')}: {camera_text}   |   {self.tr_text('mode')}: {mode_text}   |   {self.tr_text('presentation_type')}: {type_text}   |   {self.tr_text('system_ready')}"
        )

    def open_pdf(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "PDF Dosyası Seç",
            "",
            "PDF Files (*.pdf)"
        )

        if not file_path:
            return

        try:
            self.pdf_document = fitz.open(file_path)
            self.current_pdf_path = file_path
            self.current_page_index = 0
            self.drawing_points_by_page = {}
            self.drawing_points = []
            self.show_page(self.current_page_index)
            self.update_navigation_buttons()
            self.update_command_buttons_state()

        except Exception as e:
            QMessageBox.critical(self, "Hata", f"PDF açılırken hata oluştu:\n{str(e)}")

    def show_page(self, page_index):
        if not self.pdf_document:
            return

        page = self.pdf_document.load_page(page_index)
        pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False)

        q_image = QImage(
            pix.samples,
            pix.width,
            pix.height,
            pix.stride,
            QImage.Format_RGB888
        )

        pixmap = QPixmap.fromImage(q_image)
        self.original_pdf_pixmap = pixmap.copy()

        scaled_pixmap = pixmap.scaled(
            self.pdf_label.width() - 20,
            self.pdf_label.height() - 20,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.pdf_base_pixmap = scaled_pixmap.copy()
        self.current_pdf_pixmap = scaled_pixmap.copy()
        self.current_pen_point = None
        self.draw_start_time = None
        self.drawing_active = False
        self.draw_delay = 0.8
        self.min_draw_distance = 20
        self.load_current_page_drawing()
        self.last_draw_point = None
        self.active_tool = None

        # Sayfada daha önce çizim varsa tekrar PDF üzerine bindir.
        self.draw_on_pdf()
        self.status_label.setText(
             f"{self.tr_text('pdf_loaded')}: {self.current_pdf_path} | {self.tr_text('page')} {page_index + 1} / {len(self.pdf_document)}"
        )
        self.update_presentation_view()

    def show_previous_page(self):
        if self.pdf_document and self.current_page_index > 0:
            self.save_current_page_drawing()
            self.current_page_index -= 1
            self.show_page(self.current_page_index)
            self.update_navigation_buttons()
            self.update_command_buttons_state()

    def show_next_page(self):
        if self.pdf_document and self.current_page_index < len(self.pdf_document) - 1:
            self.save_current_page_drawing()
            self.current_page_index += 1
            self.show_page(self.current_page_index)
            self.update_navigation_buttons()
            self.update_command_buttons_state()

    def powerpoint_next(self):
        try:
           ppt = self.get_running_powerpoint_app()

           if ppt is not None and ppt.SlideShowWindows.Count > 0:
               self.powerpoint_ready = True
               self.update_command_buttons_state()
               ppt.SlideShowWindows(1).View.Next()
               self.status_label.setText(self.tr_text("ppt_next_done"))
           else:
               self.powerpoint_ready = False
               self.update_command_buttons_state()
               self.status_label.setText(self.tr_text("ppt_not_ready"))
        except Exception as e:
           self.powerpoint_ready = False
           self.update_command_buttons_state()
           self.status_label.setText(f"{self.tr_text('ppt_connection_error')}: {str(e)}")


    def powerpoint_previous(self):
        try:
           ppt = self.get_running_powerpoint_app()

           if ppt is not None and ppt.SlideShowWindows.Count > 0:
              self.powerpoint_ready = True
              self.update_command_buttons_state()
              ppt.SlideShowWindows(1).View.Previous()
              self.status_label.setText(self.tr_text("ppt_prev_done"))
           else:
              self.powerpoint_ready = False
              self.update_command_buttons_state()
              self.status_label.setText(self.tr_text("ppt_not_ready"))
        except Exception as e:
            self.powerpoint_ready = False
            self.update_command_buttons_state()
            self.status_label.setText(f"{self.tr_text('ppt_connection_error')}: {str(e)}")

    def go_next(self):
        if self.presentation_type == "pdf":
           if self.pdf_document is None:
              self.status_label.setText(self.tr_text("open_pdf_first"))
              self.update_command_buttons_state()
              return
           self.show_next_page()
        elif self.presentation_type == "powerpoint":
           if not self.powerpoint_ready:
              self.update_powerpoint_command_state()
              if not self.powerpoint_ready:
                 self.status_label.setText(self.tr_text("start_ppt_slideshow_first"))
                 return
           self.powerpoint_next()


    def go_previous(self):
        if self.presentation_type == "pdf":
           if self.pdf_document is None:
              self.status_label.setText(self.tr_text("open_pdf_first"))
              self.update_command_buttons_state()
              return
           self.show_previous_page()
        elif self.presentation_type == "powerpoint":
           if not self.powerpoint_ready:
              self.update_powerpoint_command_state()
              if not self.powerpoint_ready:
                 self.status_label.setText(self.tr_text("start_ppt_slideshow_first"))
                 return
           self.powerpoint_previous()


    def open_presentation_window(self):
        if self.pdf_document is None:
            QMessageBox.warning(self, self.tr_text("warning"), self.tr_text("open_pdf_before_presentation"))
            return

        self.presentation_window = QWidget()
        self.presentation_window.setWindowTitle("Sunum Ekranı")
        self.presentation_window.setFocusPolicy(Qt.StrongFocus)

        # Sunum ekranı tam ekrandayken ESC ile çıkış
        self.presentation_esc_shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self.presentation_window)
        self.presentation_esc_shortcut.activated.connect(self.presentation_window.close)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)

        self.presentation_label = QLabel()
        self.presentation_label.setAlignment(Qt.AlignCenter)
        self.presentation_label.setStyleSheet("background-color: black;")

        layout.addWidget(self.presentation_label)
        self.presentation_window.setLayout(layout)

        screens = QApplication.screens()

        if len(screens) > 1:
           second_screen = screens[1]
           self.presentation_window.setGeometry(second_screen.geometry())
        else:
           self.presentation_window.setGeometry(screens[0].geometry())
 
        self.presentation_window.showFullScreen()
        self.presentation_window.raise_()
        self.presentation_window.activateWindow()
        self.presentation_window.setFocus()
        self.update_presentation_view()

    def open_camera_preview_window(self):
       if self.camera_preview_window is not None:
          self.camera_preview_window.show()
          self.camera_preview_window.raise_()
          self.camera_preview_window.activateWindow()
          return

       self.camera_preview_window = QWidget()
       self.camera_preview_window.setWindowTitle("Kamera Önizleme")

        # Hep üstte kalsın
       self.camera_preview_window.setWindowFlags(
            Qt.Window | Qt.WindowStaysOnTopHint
        )

       layout = QVBoxLayout()
       layout.setContentsMargins(5, 5, 5, 5)

       self.camera_preview_label = QLabel("Kamera önizleme")
       self.camera_preview_label.setAlignment(Qt.AlignCenter)
       self.camera_preview_label.setStyleSheet("""
            background-color: black;
            color: white;
            border: 2px solid gray;
         """)

       self.camera_preview_label.setFixedSize(300, 190)

       layout.addWidget(self.camera_preview_label)
       self.camera_preview_window.setLayout(layout)

       # Kamera önizleme penceresi odaktayken ESC tuşu PowerPoint'e gitmeyebilir.
       # Bu yüzden önizleme penceresine de ESC kısayolu eklenir.
       # PowerPoint modunda ESC: slayt gösterisinden çık + kamerayı kapat.
       self.camera_preview_window.setFocusPolicy(Qt.StrongFocus)
       self.camera_preview_esc_shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self.camera_preview_window)
       self.camera_preview_esc_shortcut.activated.connect(self.handle_camera_preview_escape)

       self.camera_preview_window.resize(320, 220)
       self.camera_preview_window.show()

    def close_camera_preview_window(self):
       """Ayrı kamera önizleme penceresini güvenli şekilde kapatır."""
       if self.camera_preview_window is not None:
          try:
             self.camera_preview_window.close()
          except Exception:
             pass
       self.camera_preview_window = None
       self.camera_preview_label = None
       self.camera_preview_esc_shortcut = None

    def handle_camera_preview_escape(self):
       """Kamera önizleme odaktayken ESC davranışı."""
       if self.presentation_type == "powerpoint":
          self.close_powerpoint_slideshow_and_camera()
       else:
          self.close_camera_preview_window()

    def close_powerpoint_slideshow_and_camera(self):
       """PowerPoint slayt gösterisini kapatır, kamera ve önizleme penceresini durdurur."""
       try:
          ppt = self.get_running_powerpoint_app()
          if ppt is not None and ppt.SlideShowWindows.Count > 0:
             ppt.SlideShowWindows(1).View.Exit()
       except Exception:
          pass

       self.powerpoint_ready = False
       self.update_command_buttons_state()
       self.close_camera_preview_window()
       self.stop_camera(show_status=False)

       if hasattr(self, "status_label"):
          self.status_label.setText(self.tr_text("ppt_closed_camera_closed"))
       if hasattr(self, "camera_info_label"):
          self.camera_info_label.setText(self.tr_text("ppt_open_start_slideshow"))

    def stop_camera(self, show_status=True):
       """Kamerayı güvenli şekilde durdurur ve önizleme alanlarını sıfırlar."""
       if self.cap is not None:
          try:
             self.timer.stop()
          except Exception:
             pass
          try:
             self.cap.release()
          except Exception:
             pass
          self.cap = None

       if hasattr(self, "camera_label"):
          self.camera_label.clear()
          self.camera_label.setText(self.tr_text("camera_placeholder"))

       if self.camera_preview_label is not None:
          self.camera_preview_label.clear()
          self.camera_preview_label.setText(self.tr_text("camera_preview_wait"))

       if hasattr(self, "camera_status_badge"):
          self.camera_status_badge.setText(self.tr_text("camera_passive"))
          self.camera_status_badge.setObjectName("cameraStatusPassive")
          self.camera_status_badge.style().unpolish(self.camera_status_badge)
          self.camera_status_badge.style().polish(self.camera_status_badge)

       if hasattr(self, "camera_info_label"):
          if self.presentation_type == "powerpoint":
             self.camera_info_label.setText(self.tr_text("ppt_open_file_wait"))
          else:
             self.camera_info_label.setText(self.tr_text("camera_info_start"))

       if show_status and hasattr(self, "status_label"):
          self.status_label.setText(self.tr_text("camera_stopped"))

       self.update_footer_status()
       self.update_command_buttons_state()

    def update_presentation_view(self):
         if self.presentation_label is None:
            return

         if self.current_pdf_pixmap is None:
            return

         scaled_pixmap = self.current_pdf_pixmap.scaled(
            self.presentation_label.width(),
            self.presentation_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
         )

         self.presentation_label.setPixmap(scaled_pixmap)

    def update_navigation_buttons(self):
        if self.presentation_type == "powerpoint":
            ready = bool(getattr(self, "powerpoint_ready", False))
            self.prev_button.setEnabled(ready)
            self.next_button.setEnabled(ready)
            return

        if not self.pdf_document:
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
            return

        self.prev_button.setEnabled(self.current_page_index > 0)
        self.next_button.setEnabled(self.current_page_index < len(self.pdf_document) - 1)

    def start_camera(self):
        if self.cap is not None:
           self.timer.stop()
           self.cap.release()
           self.cap = None

        if self.hands is None:
           prepare_mediapipe_for_exe()
           self.hands = self.mp_hands.Hands(
              max_num_hands=1,
              min_detection_confidence=0.5,
              min_tracking_confidence=0.5
           )

        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
           QMessageBox.critical(self, "Hata", "Kamera açılamadı.")
           return

        self.timer.start(30)
        self.status_label.setText(self.tr_text("camera_started"))
        self.update_footer_status()
        self.update_command_buttons_state()
    
    # def update_camera_frame(self):
    #     if self.cap is None:
    #        return

    #     ret, frame = self.cap.read()
    #     if not ret:
    #        return

    #     frame = cv2.flip(frame, 1)
    #     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    #     results = self.hands.process(rgb)
    #     hand_label = "Yok"
    #     finger_count = 0

    #     if results.multi_hand_landmarks and results.multi_handedness:
    #        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):

    #            hand_label = handedness.classification[0].label

    #            if self.hand_mode == "single":
    #               if self.preferred_hand != "auto" and hand_label != self.preferred_hand:
    #                  continue
                
    #            self.mp_draw.draw_landmarks(
    #            frame,
    #            hand_landmarks,
    #            self.mp_hands.HAND_CONNECTIONS
    #            )  
    #            finger_count = self.count_fingers(hand_landmarks, hand_label)
    #           # işaret parmağı ile çizim
    #            if finger_count == 1 and self.pdf_base_pixmap is not None:
    #               index_finger = hand_landmarks.landmark[8]

    #               w = self.pdf_label.width()
    #               h = self.pdf_label.height()
    #               cx, cy = int(index_finger.x * w), int(index_finger.y * h)

    #               current_point = (cx, cy)

    #           # NOKTA HEMEN GÖRÜNSÜN
    #               self.current_pen_point = current_point

    #               current_time = time.time()

    #           # Çizim henüz aktif değilse sadece zaman say
    #            if not self.drawing_active:
    #              if self.draw_start_time is None:
    #                 self.draw_start_time = current_time
    #              elif current_time - self.draw_start_time >= self.draw_delay:
    #                 self.drawing_active = True
    #                 self.last_draw_point = current_point
    #           # Çizim aktifse nokta ekle
    #              if self.drawing_active:
    #                if self.last_draw_point is None:
    #                    self.last_draw_point = current_point
    #                else:
    #                      if self.distance_between_points(self.last_draw_point, current_point) >= self.min_draw_distance:
    #                       self.drawing_points.append((self.last_draw_point, current_point))
    #                       self.last_draw_point = current_point

    #     # HER DURUMDA PDF'Yİ GÜNCELLE
    #              self.draw_on_pdf()

    #     else:
    #             self.current_pen_point = None
    #             self.draw_start_time = None
    #             self.drawing_active = False
    #             self.draw_on_pdf()
           
    #     cv2.putText(
    #               frame,
    #               f"{hand_label} | Parmak: {finger_count}",
    #               (10, 40),
    #               cv2.FONT_HERSHEY_SIMPLEX,
    #               1,
    #               (0, 255, 0),
    #               2
    #             )
    #     #self.draw_on_frame(frame)
    #     display_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    #     h, w, ch = display_rgb.shape
    #     bytes_per_line = ch * w

    #     qt_image = QImage(display_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    #     pixmap = QPixmap.fromImage(qt_image)

    #     scaled_pixmap = pixmap.scaled(
    #        self.camera_label.size(),
    #        Qt.KeepAspectRatio
    #     )

    #     self.camera_label.setPixmap(scaled_pixmap)  

    def update_camera_frame(self):
        if self.cap is None:
           return

        if self.hands is None:
           return

        ret, frame = self.cap.read()
        if not ret:
          return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb)

        if results.multi_hand_landmarks and results.multi_handedness:
           for hand_landmarks, handedness in zip(
               results.multi_hand_landmarks,
               results.multi_handedness
            ):
               hand_label = handedness.classification[0].label

               if self.hand_mode == "single":
                  if self.preferred_hand != "auto" and hand_label != self.preferred_hand:
                      continue

                  self.mp_draw.draw_landmarks(
                   frame,
                   hand_landmarks,
                   self.mp_hands.HAND_CONNECTIONS
                   )

                  finger_count = self.count_fingers(hand_landmarks, hand_label)

                  # Çizim modu kapalıysa sayfa geçişleri çalışsın
                  if self.active_tool != "pen":
                    if self.gesture_mode == "classic":
                       self.handle_page_gesture(finger_count)
                    elif self.gesture_mode == "swipe":
                        self.handle_swipe_gesture(hand_landmarks, finger_count)

                  # PDF çizim modu kontrolü
                  # PDF çizim modu kontrolü
                  if self.presentation_type == "pdf":
                     self.handle_drawing_panel_toggle(hand_landmarks)

                     if self.active_tool == "pen":
                        self.handle_drawing_close_gesture(finger_count)
                        self.handle_drawing_clear_gesture(finger_count)

                        if self.active_tool == "pen":
                           self.handle_panel_drawing(hand_landmarks, finger_count)
                  cv2.putText(
                    frame,
                    f"{hand_label} | Parmak: {finger_count}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                   (0, 255, 0),
                    2
                )
        if self.gesture_mode == "swipe" and self.active_tool != "pen":
           self.draw_gesture_boxes(frame)
       # if self.presentation_type == "pdf":
       #    self.draw_drawing_box(frame)

        display_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h, w, ch = display_rgb.shape
        bytes_per_line = ch * w

        qt_image = QImage(
           display_rgb.data,
           w,
           h,
           bytes_per_line,
           QImage.Format_RGB888
        )

        pixmap = QPixmap.fromImage(qt_image)

        # Görüntüyü bozmayalım: oran korunur, kamera sadece başlatıldıktan sonra büyüyen kutuya sığdırılır.
        scaled_pixmap = pixmap.scaled(
           self.camera_label.size(),
           Qt.KeepAspectRatio,
           Qt.SmoothTransformation
        )

        self.camera_label.setPixmap(scaled_pixmap)

        if self.camera_preview_label is not None:
           preview_pixmap = pixmap.scaled(
              self.camera_preview_label.size(),
               Qt.KeepAspectRatio,
               Qt.SmoothTransformation
            )
           self.camera_preview_label.setPixmap(preview_pixmap)

    def count_fingers(self, hand_landmarks, hand_label):
        finger_tips = [4, 8, 12, 16, 20]
        fingers = []

        # Başparmak (sağ/sol farklı!)
        if hand_label == "Right":
           if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
              fingers.append(1)
           else:
              fingers.append(0)
        else:  # Left hand
           if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x:
              fingers.append(1)
           else:
              fingers.append(0)

        # Diğer parmaklar
        for tip in finger_tips[1:]:
           if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
              fingers.append(1)
           else:
              fingers.append(0)

        return sum(fingers)
    
    def choose_gesture_mode(self):
       modes = [
          "Klasik Mod - Açık el: Sonraki / Yumruk: Önceki",
          "Sihirli Mod - Sağa kaydır: Sonraki / Sola kaydır: Önceki"
        ]

       selected_mode, ok = QInputDialog.getItem(
           self,
           "Kontrol Modu Seç",
           "Sunumu nasıl kontrol etmek istiyorsunuz?",
            modes,
            0,
            False
        )

       if ok:
           if selected_mode.startswith("Klasik"):
              self.gesture_mode = "classic"
              self.status_label.setText(self.tr_text("classic_mode_selected_status"))
              self.update_top_status(self.tr_text("control_mode_selected"))             
              self.update_footer_status()              
           elif selected_mode.startswith("Sihirli"):
              self.gesture_mode = "swipe"
              self.status_label.setText(self.tr_text("swipe_mode_selected_status"))
              self.update_top_status(self.tr_text("control_mode_selected"))
              self.update_footer_status()       
       else:
            self.gesture_mode = "classic"
            self.update_top_status(self.tr_text("ready"))
            self.update_footer_status()

    def choose_presentation_type(self):
        types = [
           "PDF - Uygulama içindeki PDF kontrol edilsin",
           "PowerPoint - Açık PowerPoint sunumu kontrol edilsin"
        ]

        selected_type, ok = QInputDialog.getItem(
           self,
          "Sunum Türü Seç",
          "Hangi sunumu kontrol etmek istiyorsunuz?",
           types,
           0,
           False
        )

        if ok:
          if selected_type.startswith("PDF"):
            self.presentation_type = "pdf"
            self.update_top_status(self.tr_text("ready"))
            self.update_top_status(self.tr_text("presentation_type"))
            self.update_footer_status()         
          elif selected_type.startswith("PowerPoint"):
            self.presentation_type = "powerpoint"
            self.update_top_status(self.tr_text("ready"))
            self.update_top_status(self.tr_text("presentation_type"))
            self.update_footer_status()          
            self.open_camera_preview_window()
            self.start_camera()
        else:
            self.presentation_type = "pdf"
            self.update_top_status(self.tr_text("ready"))
            self.update_footer_status()

    def handle_page_gesture(self, finger_count):
        if self.presentation_type == "pdf" and not self.pdf_document:
           return

        if self.presentation_type == "powerpoint" and not getattr(self, "powerpoint_ready", False):
           return

        # Çizimden yumrukla çıkıldıktan sonra aynı yumruk önceki sayfa komutu olmasın.
        if time.time() < getattr(self, "page_gesture_block_until", 0):
           self.last_detected_gesture = None
           self.gesture_hold_counter = 0
           return

        gesture = None

        if finger_count == 5:
           gesture = "next"
        elif finger_count == 0:
           gesture = "prev"
        else:
           self.last_detected_gesture = None
           self.gesture_hold_counter = 0
           return

        if gesture == self.last_detected_gesture:
            self.gesture_hold_counter += 1
        else:
            self.last_detected_gesture = gesture
            self.gesture_hold_counter = 1

        if self.gesture_hold_counter < self.gesture_hold_frames:
           return

        current_time = time.time()

        if current_time - self.last_gesture_time < self.gesture_cooldown:
           return

        if gesture == "next":
            self.go_next()
            if self.presentation_type == "pdf":
                self.status_label.setText(self.tr_text("gesture_open_hand_next"))
        elif gesture == "prev":
            self.go_previous()
            if self.presentation_type == "pdf":
                self.status_label.setText(self.tr_text("gesture_fist_previous"))

        self.last_gesture_time = current_time
        self.gesture_hold_counter = 0
    
    def handle_swipe_gesture(self, hand_landmarks, finger_count):
        if self.presentation_type == "pdf" and not self.pdf_document:
          return

        if self.presentation_type == "powerpoint" and not getattr(self, "powerpoint_ready", False):
          return

        current_time = time.time()

        # Çizimden çıkıştan hemen sonra sayfa kutuları da kısa süre pasif kalsın.
        if current_time < getattr(self, "page_gesture_block_until", 0):
          return

        if current_time - self.last_edge_time < self.edge_cooldown:
          return

        # Sihirli modda parmak sayısına bakmıyoruz.
        # Sadece bilek noktasının kutuya girip girmediğini kontrol ediyoruz.
        wrist = hand_landmarks.landmark[0]
        hand_x = wrist.x
        hand_y = wrist.y

        # Sol kutu kontrolü
        if (
           self.left_box["x1"] <= hand_x <= self.left_box["x2"]
           and self.left_box["y1"] <= hand_y <= self.left_box["y2"]
        ):
           self.go_previous()
           if self.presentation_type == "pdf":
               self.status_label.setText(self.tr_text("gesture_swipe_left"))
           self.last_edge_time = current_time

        # Sağ kutu kontrolü
        elif (
           self.right_box["x1"] <= hand_x <= self.right_box["x2"]
           and self.right_box["y1"] <= hand_y <= self.right_box["y2"]
        ):
           self.go_next()
           if self.presentation_type == "pdf":
               self.status_label.setText(self.tr_text("gesture_swipe_right"))
           self.last_edge_time = current_time

    def handle_drawing_clear_gesture(self, finger_count):
      if self.presentation_type != "pdf":
        return

      if self.active_tool != "pen":
        return

     # Çizim modu açıkken 5 parmak açık tutulursa temizle
      if finger_count == 5:
        self.clear_hold_counter += 1
        self.status_label.setText(self.tr_text("drawing_clear_hold"))

        if self.clear_hold_counter >= self.clear_hold_frames:
            self.clear_drawing()
            self.active_tool = "pen"
            self.clear_hold_counter = 0
            self.status_label.setText(self.tr_text("drawing_cleared_touchless"))
      else:
        self.clear_hold_counter = 0
    def handle_drawing_close_gesture(self, finger_count):
     if self.presentation_type != "pdf":
        return

     if self.active_tool != "pen":
        return

    # Çizim modu açıkken yumruk algılanırsa direkt çizim modundan çık
     if finger_count == 0:
        self.active_tool = None
        self.drawing_panel_visible = False
        self.current_pen_point = None
        self.last_draw_point = None
        self.one_finger_hold_counter = 0
        self.drawing_started = False
        self.drawing_ready_confirmed = False
        self.drawing_ready_hold_counter = 0
        self.clear_hold_counter = 0
        self.close_hold_counter = 0

        # Sayfa geçişlerine temiz dönüş.
        # Yumruk aynı zamanda "önceki" komutu olduğu için çizimden çıkınca
        # kısa süre sayfa geçişlerini blokluyoruz.
        current_time = time.time()
        self.last_detected_gesture = None
        self.gesture_hold_counter = 0
        self.last_gesture_time = current_time
        self.last_edge_time = current_time
        self.page_gesture_block_until = current_time + self.page_gesture_block_delay

        # L ile hemen tekrar çizim açılmasın
        self.drawing_reopen_block_time = current_time + self.drawing_reopen_delay

        self.draw_on_pdf()
        self.status_label.setText(self.tr_text("drawing_closed_page_active"))

    def handle_panel_drawing(self, hand_landmarks, finger_count):
     if self.presentation_type != "pdf":
        return

     if self.active_tool != "pen":
        return

     if self.pdf_document is None or self.current_pdf_pixmap is None:
        return
     
      # Çizim modu yeni açıldıysa hemen çizme
     if time.time() - self.drawing_activation_time < self.drawing_start_delay:
        self.current_pen_point = None
        self.last_draw_point = None
        self.one_finger_hold_counter = 0
        self.drawing_started = False
        self.drawing_ready_confirmed = False
        self.drawing_ready_hold_counter = 0
        self.status_label.setText(self.tr_text("drawing_ready_two_finger"))
        return
     
     # Parmak noktaları
     index_tip = hand_landmarks.landmark[8]
     index_pip = hand_landmarks.landmark[6]

     middle_tip = hand_landmarks.landmark[12]
     middle_pip = hand_landmarks.landmark[10]

     ring_tip = hand_landmarks.landmark[16]
     ring_pip = hand_landmarks.landmark[14]

     pinky_tip = hand_landmarks.landmark[20]
     pinky_pip = hand_landmarks.landmark[18]

     # Parmak durumları
     index_is_up = index_tip.y < index_pip.y
     middle_is_up = middle_tip.y < middle_pip.y
     ring_is_down = ring_tip.y > ring_pip.y
     pinky_is_down = pinky_tip.y > pinky_pip.y

     # 2 parmak: işaret + orta açık, diğerleri kapalı
     two_finger_mode = (
        index_is_up
        and middle_is_up
        and ring_is_down
        and pinky_is_down
      )

     # 1 parmak: sadece işaret parmağı açık
     one_finger_draw_mode = (
        index_is_up
        and not middle_is_up
        and ring_is_down
        and pinky_is_down
      )

     pdf_w = self.current_pdf_pixmap.width()
     pdf_h = self.current_pdf_pixmap.height()

     px = int(index_tip.x * pdf_w)
     py = int(index_tip.y * pdf_h)

     current_point = (px, py)
     self.current_pen_point = current_point

   #   # Eğer panel açıksa ve el sağdaki panel seçim alanındaysa çizim yapma
   #   if hasattr(self, "panel_control_x1"):
   #      if self.drawing_panel_visible:
   #          if self.panel_control_x1 <= index_tip.x <= self.panel_control_x2:
   #              self.current_pen_point = None
   #              self.last_draw_point = None
   #              self.one_finger_hold_counter = 0
   #              self.drawing_started = False
   #              self.draw_on_pdf()
   #              return

      # 2 parmak: çizime başlamadan önce güvenli hazır onayı.
      # Böylece L hareketi tek parmak gibi algılansa bile hemen çizim başlamaz.
     if two_finger_mode:
        self.drawing_ready_hold_counter += 1
        if self.drawing_ready_hold_counter >= self.drawing_ready_hold_frames:
            self.drawing_ready_confirmed = True

        self.last_draw_point = None
        self.one_finger_hold_counter = 0
        self.drawing_started = False
        self.draw_on_pdf()
        self.status_label.setText(self.tr_text("drawing_position_mode"))
        return

     if not self.drawing_ready_confirmed:
        self.current_pen_point = None
        self.last_draw_point = None
        self.one_finger_hold_counter = 0
        self.drawing_started = False
        self.draw_on_pdf()
        self.status_label.setText(self.tr_text("drawing_ready_two_finger"))
        return

     # 1 parmak: çizim
     if one_finger_draw_mode:
        self.one_finger_hold_counter += 1

        if self.one_finger_hold_counter < self.one_finger_hold_frames:
            self.last_draw_point = None
            self.drawing_started = False
            self.draw_on_pdf()
            self.status_label.setText(self.tr_text("drawing_preparing"))
            return

        if not self.drawing_started:
            self.drawing_started = True
            self.last_draw_point = current_point
            self.draw_on_pdf()
            self.status_label.setText(self.tr_text("drawing_started"))
            return

        distance = self.distance_between_points(self.last_draw_point, current_point)

        if distance >= self.draw_min_distance:
            self.drawing_points.append((self.last_draw_point, current_point))
            self.last_draw_point = current_point

        self.draw_on_pdf()
        self.status_label.setText(self.tr_text("drawing_in_progress"))
        return

      # Yumruk / kararsız algılama / diğer parmak durumlarında çizimi durdur
     self.current_pen_point = None
     self.last_draw_point = None
     self.one_finger_hold_counter = 0
     self.drawing_ready_hold_counter = 0
     self.drawing_started = False
     self.draw_on_pdf()
     self.status_label.setText(self.tr_text("drawing_stopped"))

    def handle_pdf_drawing(self, hand_landmarks):
         if self.presentation_type != "pdf":
            return

         if self.pdf_document is None or self.pdf_base_pixmap is None:
            return

         # İşaret parmağı ucu ve orta eklemi
         index_tip = hand_landmarks.landmark[8]
         index_pip = hand_landmarks.landmark[6]

         # İşaret parmağı açık mı?
         index_is_up = index_tip.y < index_pip.y

         if not index_is_up:
           self.drawing_mode_enabled = False
           self.current_pen_point = None
           self.last_draw_point = None
           self.draw_on_pdf()
           return

         finger_x = index_tip.x
         finger_y = index_tip.y

         # İşaret parmağı ÇİZİM kutusunun içinde mi?
         in_draw_box = (
            self.draw_box["x1"] <= finger_x <= self.draw_box["x2"]
            and self.draw_box["y1"] <= finger_y <= self.draw_box["y2"]
         )

         if in_draw_box and not self.drawing_mode_enabled:
            self.drawing_mode_enabled = True
            self.last_draw_point = None
            self.current_pen_point = None
            self.status_label.setText(self.tr_text("drawing_mode_activated"))
            return

         if not self.drawing_mode_enabled:
           return

         # Kamera koordinatını PDF koordinatına çeviriyoruz
         pdf_w = self.current_pdf_pixmap.width()
         pdf_h = self.current_pdf_pixmap.height()

         px = int(finger_x * pdf_w)
         py = int(finger_y * pdf_h)

         current_point = (px, py)
         self.current_pen_point = current_point

         if self.last_draw_point is None:
           self.last_draw_point = current_point
           self.draw_on_pdf()
           return

         distance = self.distance_between_points(self.last_draw_point, current_point)

         if distance >= self.draw_min_distance:
            self.drawing_points.append((self.last_draw_point, current_point))
            self.last_draw_point = current_point

         self.draw_on_pdf()

    def draw_gesture_boxes(self, frame):
        h, w, _ = frame.shape

        # Sol kutu koordinatları
        lx1 = int(self.left_box["x1"] * w)
        ly1 = int(self.left_box["y1"] * h)
        lx2 = int(self.left_box["x2"] * w)
        ly2 = int(self.left_box["y2"] * h)

        # Sağ kutu koordinatları
        rx1 = int(self.right_box["x1"] * w)
        ry1 = int(self.right_box["y1"] * h)
        rx2 = int(self.right_box["x2"] * w)
        ry2 = int(self.right_box["y2"] * h)

        # Sol kutu
        cv2.rectangle(
           frame,
          (lx1, ly1),
          (lx2, ly2),
          (255, 0, 0),
           2
        )

        cv2.putText(
           frame,
           "GERI",
           (lx1 + 15, ly1 + 45),
           cv2.FONT_HERSHEY_SIMPLEX,
           1,
           (255, 0, 0),
           2
        )

        # Sağ kutu
        cv2.rectangle(
           frame,
          (rx1, ry1),
          (rx2, ry2),
          (0, 255, 0),
           2
        )

        cv2.putText(
           frame,
          "ILERI",
          (rx1 + 15, ry1 + 45),
          cv2.FONT_HERSHEY_SIMPLEX,
           1,
          (0, 255, 0),
           2
        )

    def draw_drawing_box(self, frame):
         h, w, _ = frame.shape

         x1 = int(self.draw_box["x1"] * w)
         y1 = int(self.draw_box["y1"] * h)
         x2 = int(self.draw_box["x2"] * w)
         y2 = int(self.draw_box["y2"] * h)

         cv2.rectangle(
            frame,
           (x1, y1),
           (x2, y2),
           (0, 0, 255),
            2
         )

         cv2.putText(
           frame,
           "CIZIM",
           (x1 + 10, y1 + 35),
           cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
           (0, 0, 255),
            2
         )

    def draw_on_frame(self, frame):
        for i in range(1, len(self.drawing_points)):
            cv2.line(
                frame,
                self.drawing_points[i - 1],
                self.drawing_points[i],
                (0, 0, 255),
                 3
            )

    def select_pen_tool(self):
        self.active_tool = "pen"
        self.last_draw_point = None
        self.current_pen_point = None
        self.status_label.setText(self.tr_text("pen_selected"))


    def close_drawing_panel(self):
        self.drawing_panel_visible = False
        self.drawing_panel.hide()
        self.active_tool = None
        self.last_draw_point = None
        self.panel_hold_counter = 0
        self.last_panel_item = None
        self.current_pen_point = None
        self.draw_on_pdf()
        self.status_label.setText(self.tr_text("drawing_panel_closed"))    

    def handle_drawing_panel_toggle(self, hand_landmarks):
        if self.presentation_type != "pdf":
           return

        current_time = time.time()

        # Çizim modundan yeni çıktıysak 2 saniye boyunca tekrar açma
        if current_time < self.drawing_reopen_block_time:
          return

        if current_time - self.last_console_time < self.console_cooldown:
           return

        thumb_tip = hand_landmarks.landmark[4]
        thumb_ip = hand_landmarks.landmark[3]

        index_tip = hand_landmarks.landmark[8]
        index_pip = hand_landmarks.landmark[6]

        middle_tip = hand_landmarks.landmark[12]
        middle_pip = hand_landmarks.landmark[10]

        ring_tip = hand_landmarks.landmark[16]
        ring_pip = hand_landmarks.landmark[14]

        pinky_tip = hand_landmarks.landmark[20]
        pinky_pip = hand_landmarks.landmark[18]

        index_is_up = index_tip.y < index_pip.y
        middle_is_down = middle_tip.y > middle_pip.y
        ring_is_down = ring_tip.y > ring_pip.y
        pinky_is_down = pinky_tip.y > pinky_pip.y

        thumb_is_open = abs(thumb_tip.x - thumb_ip.x) > 0.025

        is_l_gesture = (
           thumb_is_open
           and index_is_up
           and middle_is_down
           and ring_is_down
           and pinky_is_down
         )

        if is_l_gesture:
          if self.active_tool == "pen":
             return
             # Çizim modu yeni açıldıysa hemen kapanmasın
             if time.time() - self.drawing_activation_time < self.drawing_close_delay:
               self.status_label.setText(self.tr_text("drawing_close_locked"))
               return
             # Çizim modunu kapat
             self.active_tool = None
             self.drawing_panel_visible = False
             self.current_pen_point = None
             self.last_draw_point = None
             self.one_finger_hold_counter = 0
             self.drawing_started = False
             self.clear_hold_counter = 0
             # Elini indirebilmen için 2 saniye tekrar açmayı engelle
             self.drawing_reopen_block_time = time.time() + self.drawing_reopen_delay
             self.draw_on_pdf()
             self.status_label.setText(self.tr_text("drawing_closed_controls_active"))
          else:
             # Çizim modunu aç
             self.active_tool = "pen"
             self.drawing_panel_visible = False
             self.current_pen_point = None
             self.last_draw_point = None
             self.one_finger_hold_counter = 0
             self.drawing_started = False
             self.drawing_ready_confirmed = False
             self.drawing_ready_hold_counter = 0
             self.clear_hold_counter = 0
             self.status_label.setText(self.tr_text("drawing_mode_opened"))
             # L hareketinden sonra hemen çizmesin diye kısa bekleme
             self.drawing_activation_time = time.time()

             self.status_label.setText(self.tr_text("drawing_mode_opened_prepare"))

          self.last_console_time = current_time

    def handle_panel_gesture_selection(self, hand_landmarks):
     if self.presentation_type != "pdf":
        return

     if not self.drawing_panel_visible:
        return

     current_time = time.time()

     if current_time - self.last_console_time < self.console_cooldown:
        return

     index_tip = hand_landmarks.landmark[8]
     index_pip = hand_landmarks.landmark[6]

     middle_tip = hand_landmarks.landmark[12]
     middle_pip = hand_landmarks.landmark[10]

     ring_tip = hand_landmarks.landmark[16]
     ring_pip = hand_landmarks.landmark[14]

     pinky_tip = hand_landmarks.landmark[20]
     pinky_pip = hand_landmarks.landmark[18]

     index_is_up = index_tip.y < index_pip.y
     middle_is_up = middle_tip.y < middle_pip.y
     ring_is_down = ring_tip.y > ring_pip.y
     pinky_is_down = pinky_tip.y > pinky_pip.y

     two_finger_mode = (
        index_is_up
        and middle_is_up
        and ring_is_down
        and pinky_is_down
      )

     if not two_finger_mode:
        self.panel_hold_counter = 0
        self.last_panel_item = None
        return

      # Kamera koordinatını uygulama içindeki sanal imleç koordinatına çeviriyoruz
     virtual_x = int(index_tip.x * self.width())
     virtual_y = int(index_tip.y * self.height())

     virtual_point = QPoint(virtual_x, virtual_y)

     selected_item = None

      # Gerçek panel butonlarının alanlarını kontrol ediyoruz
     pen_rect = self.pen_button.geometry()
     clear_rect = self.clear_panel_button.geometry()
     close_rect = self.close_panel_button.geometry()

      # Buton koordinatları drawing_panel içine göre olduğu için,
      # sanal noktayı drawing_panel koordinatına çeviriyoruz
     panel_point = self.drawing_panel.mapFrom(self, virtual_point)

     if pen_rect.contains(panel_point):
        selected_item = "pen"
     elif clear_rect.contains(panel_point):
        selected_item = "clear"
     elif close_rect.contains(panel_point):
        selected_item = "close"
     else:
        self.panel_hold_counter = 0
        self.last_panel_item = None
        return

     if selected_item == self.last_panel_item:
        self.panel_hold_counter += 1
     else:
        self.last_panel_item = selected_item
        self.panel_hold_counter = 1

     if self.panel_hold_counter < self.panel_hold_frames:
        self.status_label.setText(f"{selected_item.upper()} seçiliyor...")
        return

     if selected_item == "pen":
        self.select_pen_tool()
     elif selected_item == "clear":
        self.clear_drawing()
     elif selected_item == "close":
        self.close_drawing_panel()

     self.last_console_time = current_time
     self.panel_hold_counter = 0
     self.last_panel_item = None

    def save_current_page_drawing(self):
        """Aktif sayfadaki çizimi geçici hafızaya kaydeder."""
        if self.presentation_type != "pdf":
            return
        if self.pdf_document is None:
            return
        if not hasattr(self, "drawing_points_by_page"):
            self.drawing_points_by_page = {}

        self.drawing_points_by_page[self.current_page_index] = list(self.drawing_points)

    def load_current_page_drawing(self):
        """Aktif sayfanın daha önce yapılmış çizimini yükler."""
        if not hasattr(self, "drawing_points_by_page"):
            self.drawing_points_by_page = {}

        self.drawing_points = list(
            self.drawing_points_by_page.get(self.current_page_index, [])
        )

    def clear_drawing(self):
        if self.presentation_type != "pdf":
           return

        self.drawing_points = []
        if hasattr(self, "drawing_points_by_page"):
            self.drawing_points_by_page[self.current_page_index] = []
        self.current_pen_point = None
        self.last_draw_point = None
        self.panel_hold_counter = 0
        self.last_panel_item = None
        self.drawing_mode_enabled = False
        self.one_finger_hold_counter = 0
        self.drawing_started = False
 
        if self.pdf_base_pixmap is not None:
          self.current_pdf_pixmap = self.pdf_base_pixmap.copy()
          self.pdf_label.setPixmap(self.current_pdf_pixmap)
          self.update_presentation_view()

        self.status_label.setText(self.tr_text("drawing_cleared"))
              
    def draw_on_pdf(self):
        if self.pdf_base_pixmap is None:
            return

        self.current_pdf_pixmap = self.pdf_base_pixmap.copy()

        painter = QPainter(self.current_pdf_pixmap)

       # çizgi
        pen = QPen(getattr(self, "pen_color", QColor("#ef4444")), getattr(self, "pen_width", 3))
        painter.setPen(pen)

        for start_point, end_point in self.drawing_points:
            painter.drawLine(
                   start_point[0],
                   start_point[1],
                   end_point[0],
                   end_point[1]
                )

    # kalem ucu noktası
        if self.current_pen_point is not None:
           pen_dot = QPen(getattr(self, "pen_color", QColor("#ef4444")), max(6, getattr(self, "pen_width", 3) + 5))
           painter.setPen(pen_dot)
           painter.drawPoint(
                self.current_pen_point[0],
                self.current_pen_point[1]
            )

        painter.end()

        # Çizimi her güncellemede aktif sayfa için hafızada tut.
        if self.pdf_document is not None:
            self.save_current_page_drawing()

        self.pdf_label.setPixmap(self.current_pdf_pixmap)  
        self.update_presentation_view()

    def distance_between_points(self, p1, p2):
        if p1 is None or p2 is None:
           return 9999

        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]
        return (dx * dx + dy * dy) ** 0.5      