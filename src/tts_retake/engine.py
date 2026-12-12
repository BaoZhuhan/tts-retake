"""Engine process: loads the synthesis and check models once and runs the tasks its worker sends as JSON lines (a request with
"folders" runs several dialogues at once through run_many, or one by one when the class has none; synthesis also makes the
turn-fix draws of those dialogues); cached GPU memory
is handed back after each task so the synth and check engines of one GPU worker fit side by side."""
import importlib
import json
import os
import sys
import traceback

from tts_retake import turnfix


def main():
    reply = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    cfg = json.loads(os.environ["TTS_RETAKE_CONFIG"])
    loaded = {}
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["type"] not in loaded:
                module, name = cfg[req["type"]]["class"].split(":")
                loaded[req["type"]] = getattr(importlib.import_module(module), name)(cfg)
            obj = loaded[req["type"]]
            many = getattr(obj, "run_many", None) or (lambda folders: [obj.run(f) for f in folders])
            folders = req.get("folders") or [req["folder"]]
            if req["type"] == "synth":
                results = many(folders + [d for f in folders for d in turnfix.pending(f)])[:len(folders)]
            else:
                results = many(folders)
            result = {"ok": True, "results": results} if "folders" in req else {"ok": True, **results[0]}
        except Exception:
            result = {"ok": False, "error": traceback.format_exc()[-3000:]}
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            sys.modules["torch"].cuda.empty_cache()
        reply.write(json.dumps(result) + "\n")
        reply.flush()


if __name__ == "__main__":
    main()
