# Personal AI Desktop Assistant

An offline-aware, Python-based conversational AI assistant
designed for Windows desktops.

## Project Status

Under active development — Phase 3.2 prototype.

This repository currently showcases the main application
controller. Supporting modules and downloaded AI models
are not included.

## Features

- Voice and text-based interaction
- Local LLM inference using Ollama and Llama 3.2
- Internet-aware local and cloud AI routing
- Groq cloud API integration
- Offline speech recognition using Vosk
- Speech synthesis using Piper and pyttsx3
- Conversation memory and knowledge retrieval integration
- Windows application launching
- Conversation logging and query usage tracking

## Technology Stack

- Python
- Llama 3.2
- Ollama
- Groq
- Vosk
- Piper
- pyttsx3
- SQLite
- NumPy
- Requests
- SoundDevice

## Architecture

Voice/Text Input
        |
Main Assistant Controller
        |
Query Router
        |
Local LLM / Cloud AI
        |
Text and Speech Output

## Current Limitations

- Speech recognition accuracy requires improvement.
- Local inference performance depends on hardware.
- Supporting modules are required for complete execution.
- Cloud fallback and context privacy need further refinement.

## Future Improvements

- Improve speech recognition accuracy.
- Refine local and cloud routing logic.
- Improve modular architecture.
- Add automated testing.
- Improve documentation and installation.

## Author

Pandharinath Vijay Sidankar

B.E. Computer Engineering Student
