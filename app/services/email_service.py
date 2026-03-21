from __future__ import annotations

from pathlib import Path
from typing import Any
from app.data.email_parser import parse_eml_file
from app.models.inference_pipeline import InferencePipeline


PIPELINE = InferencePipeline()


def analyze_email_file(eml_path: Path) -> dict[str, Any]:
    parsed = parse_eml_file(eml_path)
    image_path = None
    result = PIPELINE.predict(text=parsed['text_combined'], image_path=image_path)
    return {
        'subject': parsed['subject'],
        'from': parsed['from'],
        'to': parsed['to'],
        'text_preview': parsed['text'][:300],
        'attachments': parsed['attachments'],
        'images': parsed['images'],
        **result,
    }
