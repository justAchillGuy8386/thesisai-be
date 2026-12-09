"""
Process-wide worker lock shared between Mode A (AnswerProcessingPipeline) and
Mode B (PresentationProcessingPipeline) so heavy local AI tasks (Whisper STT / Ollama)
never execute concurrently and exceed the 16 GB RAM budget.
"""
import threading

AI_WORKER_LOCK = threading.Lock()

