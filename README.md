# Gesture-Based Smart Presentation and Drawing System

This project is a desktop application that allows users to control PDF and PowerPoint presentations using hand gestures detected through a camera. The system provides touchless presentation control, PDF viewing, gesture-based page navigation, and drawing support on PDF slides.

## Features

- PDF presentation viewing and control
- PowerPoint presentation control through an active slideshow
- Gesture-based page navigation
- Classic mode: open hand for next page, fist for previous page
- Magic mode: hand movement to the right or left control areas for navigation
- Touchless drawing on PDF pages
- Camera preview panel
- Presentation screen support
- Settings section for language, camera, hand preference, gesture sensitivity, and drawing options
- User-friendly desktop interface

## Technologies Used

- Python
- PySide6
- OpenCV
- MediaPipe
- PyMuPDF
- pywin32

## Project Structure

```text
gesture_presentation_system/
├── app/
│   └── ui/
│       └── main_window.py
├── assets/
│   └── icons/
├── data/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore