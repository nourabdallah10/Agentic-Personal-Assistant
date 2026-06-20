import json
import os
import tempfile

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from rag.agent_service import run_agent
from rag.ingest_service import ingest_data


def _json_body(request):
    try:
        return json.loads(request.body.decode() or "{}")
    except json.JSONDecodeError:
        return None


@csrf_exempt
@require_http_methods(["POST"])
def chat(request):
    data = _json_body(request)
    if data is None:
        return JsonResponse({"error": "Invalid JSON"}, status=400)

    message = data.get("message")
    session_id = data.get("sessionId") or "default"
    if not message:
        return JsonResponse({"error": "Message required"}, status=400)

    try:
        output = run_agent(message=message, session_id=session_id)
    except Exception as err:
        print(err)
        return JsonResponse({"error": str(err)}, status=500)

    text = (output or "").strip()
    if not text:
        return JsonResponse(
            {
                "answer": (
                    "I apologize, but I couldn't generate a proper response. "
                    "Could you please rephrase your question?"
                )
            }
        )

    return JsonResponse({"answer": text})


@csrf_exempt
@require_http_methods(["POST"])
def ingest(request):
    upload = request.FILES.get("file")
    if not upload:
        return JsonResponse({"error": "Missing PDF file"}, status=400)

    name = (upload.name or "").lower()
    ctype = (upload.content_type or "").lower()
    is_pdf = name.endswith(".pdf") or ctype == "application/pdf"
    if not is_pdf:
        return JsonResponse({"error": "Only PDF files are allowed"}, status=400)

    max_bytes = 25 * 1024 * 1024
    if upload.size is not None and upload.size > max_bytes:
        return JsonResponse({"error": "File too large (max 25MB)"}, status=400)

    suffix = ".pdf" if not name.endswith(".pdf") else ""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".pdf") as tmp:
            for chunk in upload.chunks():
                tmp.write(chunk)
            tmp_path = tmp.name

        ingest_data(tmp_path)
        return JsonResponse({"ok": True})
    except Exception as err:
        return JsonResponse({"error": str(err)}, status=500)
    finally:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
