"""
Clinical & Educational Document Parser.
Extracts medical text from:
1. Digital PDFs (pypdf)
2. PowerPoint Presentations / Lecture Slides (.pptx via python-pptx)
3. Medical photos / scan images (Gemini Vision OCR)
4. Plain text documents (.txt)
"""

from typing import Dict, Any, Optional
import io
import re
from pypdf import PdfReader
from google import genai
from google.genai import types
from config import GEMINI_API_KEY, GEMINI_MODEL
from utils.logger import setup_logger

logger = setup_logger("DocumentParser")

class PatientDocumentParser:
    @staticmethod
    def extract_pptx_text(file_bytes: bytes) -> str:
        """Extracts text from PowerPoint slides (.pptx)."""
        try:
            from pptx import Presentation
            prs = Presentation(io.BytesIO(file_bytes))
            slide_texts = []
            for slide_idx, slide in enumerate(prs.slides, start=1):
                cur_slide = []
                for shape in slide.shapes:
                    if shape.has_text_frame and shape.text.strip():
                        cur_slide.append(shape.text.strip())
                if cur_slide:
                    slide_texts.append(f"\n--- Slide {slide_idx} ---\n" + "\n".join(cur_slide))
            return "\n".join(slide_texts)
        except Exception as e:
            logger.error(f"Error parsing PPTX presentation: {e}")
            return ""

    @classmethod
    def process_uploaded_file(cls, uploaded_file) -> Optional[Dict[str, Any]]:
        """Parses PDF, PPTX, TXT, or Image (PNG/JPG/JPEG)."""
        if uploaded_file is None:
            return None

        file_name = uploaded_file.name.lower()
        file_bytes = uploaded_file.getvalue()
        extracted_text = ""
        is_image = False
        doc_type = "Document"

        try:
            # 1. PowerPoint Slides (.pptx) for Students/Specialists
            if file_name.endswith((".pptx", ".ppt")):
                doc_type = "Medical Presentation Slides (.pptx)"
                logger.info(f"Extracting slides from PowerPoint: {uploaded_file.name}")
                extracted_text = cls.extract_pptx_text(file_bytes)

            # 2. PDF Documents (Research papers, guidelines, lab reports)
            elif file_name.endswith(".pdf"):
                doc_type = "Medical Document / PDF"
                pdf_reader = PdfReader(io.BytesIO(file_bytes))
                for page_idx, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text:
                        extracted_text += f"\n--- Page {page_idx + 1} ---\n" + text

            # 3. Medical Images (PNG, JPG, JPEG, WEBP) via Gemini Vision
            elif any(file_name.endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".webp"]):
                is_image = True
                doc_type = "Medical Image / Scan"
                logger.info(f"Transcribing image with Gemini Vision: {uploaded_file.name}")
                
                client = genai.Client(api_key=GEMINI_API_KEY)
                mime = uploaded_file.type or "image/jpeg"
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=[
                        types.Part.from_bytes(data=file_bytes, mime_type=mime),
                        (
                            "Extract and transcribe all clinical text, diagrams, lab values, tables, "
                            "and medical notes from this image into clean, structured text."
                        )
                    ]
                )
                extracted_text = response.text or ""

            # 4. Plain Text
            elif file_name.endswith(".txt"):
                doc_type = "Text Document"
                extracted_text = file_bytes.decode("utf-8", errors="ignore")

            cleaned = re.sub(r"\s+", " ", extracted_text).strip()
            truncated = cleaned[:7500]
            
            logger.info(f"Extracted {len(truncated)} chars from {uploaded_file.name} [{doc_type}]")
            
            return {
                "text": truncated,
                "file_name": uploaded_file.name,
                "is_image": is_image,
                "file_bytes": file_bytes,
                "doc_type": doc_type
            }

        except Exception as e:
            logger.error(f"Error processing {uploaded_file.name}: {e}")
            return None