"""Stand-in engines for tests: synthesis writes placeholder chunks, checks fail chunks by a fixed script."""
from tts_retake.dialogue import Folder, key, read_json, write_json


class FakeSynth:
    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, folder):
        f = Folder(folder)
        counts = read_json(f.path("synth_counts.json"), {})
        made = []
        for k, chunk in enumerate(f.plan["chunks"]):
            if not f.chunk(k).exists():
                counts[key(chunk)] = counts.get(key(chunk), 0) + 1
                f.chunk(k).write_bytes(f"{key(chunk)} take {counts[key(chunk)]}".encode())
                made.append(k)
        write_json(f.path("synth_counts.json"), counts)
        return {"made": made}


class FakeCheck:
    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, folder):
        f = Folder(folder)
        plan, counts = f.plan, read_json(f.path("synth_counts.json"), {})
        chunks = []
        for k, chunk in enumerate(plan["chunks"]):
            take = counts.get(key(chunk), 1)
            status = "fail" if chunk[0] == 2 and take < 4 and chunk[1] - chunk[0] > 1 else "suspect" if chunk[0] == 0 and take == 1 else "pass"
            chunks.append({"k": k, "turns": chunk, "status": status, "fail": [], "suspect": []})
        write_json(f.path("verdict.json"), {"sig": [f.sig(k) for k in range(len(plan["chunks"]))], "chunks": chunks})
        return {"status": [c["status"] for c in chunks]}


class FakeSlow:
    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, folder):
        import time
        time.sleep(300)
        return {}


class FakeTurnCheck:
    """Chunks 0-2 and 2-4 start suspect with one drifting turn. A ready turn fix is 'spliced' (old take held); the splice
    passes for 0-2 and is worse for 2-4, whose later full retake passes."""
    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, folder):
        from tts_retake import turnfix

        f = Folder(folder)
        plan, names = f.plan, [key(c) for c in f.plan["chunks"]]
        for job in turnfix.ready(folder):
            k = names.index(job.name)
            held = f.path("previous") / job.name
            old = next(c for c in read_json(f.path("verdict.json"))["chunks"] if c["k"] == k)
            f.drop(k, keep=held)
            write_json(held / "verdict_chunk.json", old)
            f.chunk(k).write_bytes(f"{job.name} spliced".encode())
            write_json(job / "result.json", {"spliced": 1})
        chunks = []
        for k, chunk in enumerate(plan["chunks"]):
            body, name = f.chunk(k).read_bytes().decode(), key(chunk)
            status, missing = "pass", 0.0
            if body.endswith("spliced"):
                status, missing = ("pass", 0.0) if name == "0-2" else ("suspect", 0.2)
            elif body.endswith("take 1") and name in ("0-2", "2-4"):
                status, missing = "suspect", 0.05
            reason = f"possible drift turns {chunk[0]}"
            write_json(f.chunk(k, "check.json"), {"metrics": {"missing": missing, "added": 0.0}})
            chunks.append({"k": k, "turns": chunk, "status": status, "fail": [], "suspect": [reason] if status == "suspect" else [],
                           "turns_by_reason": {reason: [chunk[0]]}})
        write_json(f.path("verdict.json"), {"sig": [f.sig(k) for k in range(len(plan["chunks"]))], "chunks": chunks})
        return {"status": [c["status"] for c in chunks]}
