"""Machine-readable contract for the authenticated HTTP endpoints in a CosyVoice 2 kit."""
import json


FORMATS = ["mulaw", "alaw", "pcm_s16le", "opus"]
VOICE = {"type": "string", "minLength": 1, "pattern": r"\S", "description": "Registered speaker ID."}
STREAM_ID = {"type": "string", "pattern": "^[0-9a-f]{64}$"}


def _object(fields, required=None):
    return {"type": "object", "additionalProperties": False, "properties": fields,
            "required": list(fields) if required is None else required}


def _speech(incremental):
    fields = dict(
        text={"type": "string", "pattern": r"\S", "maxLength": 4096},
        voice=VOICE,
        mode={"type": "string", "enum": ["zero_shot", "cross_lingual", "instruct2", "sft"], "default": "zero_shot"},
        instruct_text={"type": "string", "maxLength": 1024, "pattern": r"\S"},
        seed={"type": ["integer", "null"], "minimum": 0, "maximum": 2**63 - 1,
              "description": "Use an integer JSON literal. JavaScript clients should stay within safe integers."},
        stream={"type": "boolean", "default": incremental},
        speed={"type": "number", "minimum": 0.5, "maximum": 2, "default": 1},
        text_language={"type": "string", "enum": ["auto", "en", "zh", "en-GH", "en-NG"], "default": "auto",
                       "description": "Reading conventions for dates, digits and amounts. en-GH and en-NG read local dates day first."})
    if incremental:
        for key, value in (("stream", True), ("speed", 1)):
            fields[key]["const"] = value
    result = _object(fields, ["text", "voice"])
    result["allOf"] = [
        {"if": {"properties": {"mode": {"const": "instruct2"}}, "required": ["mode"]},
         "then": {"required": ["instruct_text"]}, "else": {"not": {"required": ["instruct_text"]}}},
        {"if": {"properties": {"stream": {"const": True}}, "required": ["stream"]},
         "then": {"properties": {"speed": {"const": 1}}}}]
    return result


def _ref(section, key):
    return {"$ref": f"#/components/{section}/{key}"}


def _json(schema):
    return {"application/json": {"schema": _ref("schemas", schema)}}


def _operation(name, summary, output, *, params=(), request=None, example=None, status="200", detail=""):
    result = {"operationId": name, "summary": summary}
    if detail:
        result["description"] = detail
    if params:
        result["parameters"] = [_ref("parameters", k) for k in params]
    if request:
        body = _json(request)
        body["application/json"]["example"] = example
        result["requestBody"] = {"required": True, "content": body}
    success = (_ref("responses", "Audio") if output == "Audio" else
               {"description": summary, "content": _json(output)})
    result["responses"] = {status: success, "default": _ref("responses", "Error")}
    return result


def _form(mode):
    text = {"type": "string", "minLength": 1, "maxLength": 4096}
    fields = {} if mode == "vc" else dict(tts_text=text)
    if mode == "sft":
        media = "application/x-www-form-urlencoded"
        fields["spk_id"] = VOICE
    else:
        media = "multipart/form-data"
        fields["prompt_wav"] = {"type": "string", "format": "binary",
                                "description": "One authorized WAV file, up to 4 MiB and 30 seconds."}
        if mode == "vc":
            fields["source_wav"] = dict(fields["prompt_wav"], description="Authorized source speech, up to 4 MiB and 30 seconds.")
            fields["prompt_wav"]["description"] = "Authorized target voice, up to 4 MiB and 30 seconds."
        elif mode == "zero_shot":
            fields["prompt_text"] = text
        elif mode == "instruct2":
            fields["instruct_text"] = dict(text, maxLength=1024)
    required = list(fields)
    fields.update(stream={"type": "boolean", "default": False},
                  seed={"type": "integer", "minimum": 0, "maximum": 2**63 - 1},
                  speed={"type": "number", "minimum": .5, "maximum": 2, "default": 1,
                         "description": "Use 1 when streaming."},
                  text_language={"type": "string", "enum": ["auto", "en", "zh", "en-GH", "en-NG"], "default": "auto"},
                  temperature={"type": "number", "const": 1})
    if mode == "vc":
        del fields["text_language"], fields["temperature"]
    return {"post": {
        "operationId": "inference_" + mode, "summary": "Optional CosyVoice form for " + mode,
        "description": ("Requires --cosyvoice-api. The service also accepts GET with a form body "
                        "for older local clients. Uploaded audio is used only for the current request."),
        "requestBody": {"required": True, "content": {media: {"schema": _object(fields, required)}}},
        "parameters": [_ref("parameters", "Format")],
        "responses": {"200": _ref("responses", "FormAudio"),
                      "default": _ref("responses", "Error")}}}


def document(version):
    fragment = _object(dict(seq={"type": "integer", "minimum": 1},
                            text={"type": "string", "maxLength": 4096}, final={"type": "boolean"}))
    fragment.update({"if": {"properties": {"final": {"const": False}}},
                     "then": {"properties": {"text": {"minLength": 1}}}})
    speech = _speech(False)
    preview = _object({k: speech["properties"][k] for k in ("text", "text_language")}, ["text"])
    segment = _object(dict(text={"type": "string"}, tokens={"type": "integer", "minimum": 1}))
    schemas = dict(
        Health=_object(dict(status={"type": "string", "const": "ready"},
                            sample_rate={"type": "integer", "const": 24000})),
        Voices=_object(dict(voices={"type": "array", "items": VOICE})),
        Speech=speech, Begin=_speech(True), Fragment=fragment, Preview=preview,
        Reading=_object(dict(text_language=speech["properties"]["text_language"], lexicon={"type": "boolean"},
                             segments={"type": "array", "minItems": 1, "items": segment})),
        Session=_object({"stream_id": STREAM_ID}),
        Accepted=_object(dict(accepted={"type": "boolean", "const": True})),
        Cancelled=_object(dict(cancelled={"type": "boolean", "const": True})),
        Failure=_object(dict(error={"type": "string"})))
    parameters = {
        "Stream": {"in": "header", "name": "X-Stream-ID", "required": True, "schema": STREAM_ID,
                   "description": "Private ID returned when opening this session. Keep it out of URLs and logs."},
        "Format": {"in": "header", "name": "X-Audio-Format", "schema": {"type": "string", "enum": FORMATS},
                   "description": "Omit for 24 kHz PCM16LE. Use opus for 24 kHz input in an Ogg stream, or 8 kHz for telephony."}}
    responses = {
        "Audio": {
            "description": ("Mono audio. audio/ogg is Ogg Opus, audio/pcm is PCM16LE, audio/basic is μ-law, "
                            "audio/pcma is A-law. Only a complete chunked response signifies success."),
            "headers": {
                "X-Sample-Rate": {"required": True, "schema": {"type": "integer", "enum": [8000, 24000]}},
                "X-Audio-Format": {"schema": {"type": "string", "enum": FORMATS}}},
            "content": {mime: {"schema": {"type": "string", "format": "binary"}}
                        for mime in ("audio/pcm", "audio/basic", "audio/pcma", "audio/ogg")}},
        "Error": {"description": ("Request rejected before audio. 401 authentication, 404 unknown session, "
                                  "409 sequence or reader conflict, 429 capacity, 503 unavailable, 504 timeout. "
                                  "A transport failure or overload may provide no body."),
                  "content": _json("Failure")}}
    audio = responses["Audio"]
    responses["FormAudio"] = {
        "description": ("The default audio/raw stream is 24 kHz mono PCM16LE with X-Format pcm-int16. "
                        "Set X-Audio-Format for 8 kHz or Ogg Opus. " + audio["description"]),
        "headers": {**audio["headers"], "X-Format": {"schema": {"type": "string", "const": "pcm-int16"}}},
        "content": {**audio["content"], "audio/raw": {"schema": {"type": "string", "format": "binary"}}}}
    paths = {
        "/health": {"get": _operation("health", "Check readiness without running inference", "Health")},
        "/v1/voices": {"get": _operation("voices", "List registered speaker IDs", "Voices")},
        "/v1/tts/preview": {"post": _operation(
            "previewText", "Show the active model's target text and segment lengths", "Reading", request="Preview",
            detail="Complete input only. Includes the pronunciation dictionary. No voice or audio required.",
            example=dict(text="Collect GHc 20.05 on 02/03/2027.", text_language="en-GH"))},
        "/v1/tts": {"post": _operation(
            "synthesize", "Synthesize one complete text", "Audio", params=("Format",), request="Speech",
            example=dict(text="Ama, your refund is GH₵35.50.", voice="demo", text_language="en",
                         mode="cross_lingual", stream=True, seed=1111))},
        "/v1/tts/stream": {
            "post": _operation(
                "begin", "Start a sentence with a nonempty first fragment", "Session", request="Begin", status="201",
                detail=("Use one session per sentence, up to 4096 characters, 256 text tokens and 256 nonempty "
                        "fragments in total. Choose en or zh to normalize split amounts and dates. "
                        "The default auto passes through the original fragments."),
                example=dict(text="Your order ", voice="demo", mode="cross_lingual", seed=1111)),
            "get": _operation(
                "receive", "Receive one audio stream", "Audio", params=("Stream", "Format"),
                detail="One reader. Append text on a second connection while this response is in progress."),
            "delete": _operation("cancel", "Cancel the sentence", "Cancelled", params=("Stream",))},
        "/v1/tts/stream/text": {"post": _operation(
            "append", "Append in order and finish with final set to true", "Accepted",
            params=("Stream",), request="Fragment", example=dict(seq=1, text="is ready in Accra.", final=True),
            detail="Sequence numbers start at 1. Only a final fragment may be empty. Do not retry uncertain delivery.")}}
    for mode in ("sft", "zero_shot", "cross_lingual", "instruct2", "vc"):
        paths["/inference_" + mode] = _form(mode)
    return {
        "openapi": "3.1.0", "info": {
            "title": "AscendVox CosyVoice 2", "version": version,
            "description": ("The kit authenticates all API requests. Use HTTP/1.1, one connection per request "
                            "and a Content-Length for POST. UTF-8 JSON bodies are limited to 65536 bytes by default. "
                            "No query strings, request compression, chunked uploads, NUL characters or duplicate keys. "
                            "Use HTTPS at a trusted gateway for remote access. Disable response buffering.")},
        "servers": [{"url": "http://127.0.0.1:8787"}], "security": [{"Bearer": []}], "paths": paths,
        "components": {"securitySchemes": {"Bearer": {"type": "http", "scheme": "bearer"}},
                       "schemas": schemas, "parameters": parameters, "responses": responses}}


def render(version):
    return (json.dumps(document(version), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
