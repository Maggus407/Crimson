"""Transactional reference deduplication for deterministic, pre-event correctness arms."""

import hashlib
import struct
from pathlib import Path

from pr25_evidence import Probe, parity
from pr25_io import append, canonical, digest, private, publish, read, stream, write
from pr25_profiles import require

VERSION = 3
GROUPS = {
    "software": ("build", "features", "model", "shaders"),
    "physical": ("adapter", "driver", "mode", "target", "profile_version", "kernels"),
    "layout": (
        "layers",
        "weights",
        "ctx",
        "kv",
        "hot",
        "slots",
        "chunk",
        "batch",
        "prefill",
        "precision",
        "mtp",
        "verify",
        "bridge",
        "policy",
        "limits",
        "staging",
        "quota",
        "checkpoint",
    ),
    "input": ("rendered", "images", "history", "append", "seed", "sampling", "stops", "length", "criterion"),
}


def proof_key(run, arm, spec):
    require(arm in ("cold", "live"), "arm cannot be shared")
    require(
        spec["deterministic"] is True and spec["independent"] is True and spec["loaded"] is True,
        "not a deterministic, independent loaded reference",
    )
    for group, names in GROUPS.items():
        for name in names:
            v = spec[group][name]
            require(v is not None and v != "", f"incomplete {group}.{name}")
    require(
        isinstance(spec["input"]["rendered"], bytes) and spec["input"]["rendered"], "rendered tokens required"
    )
    require(spec["input"]["criterion"] == "f32bits+ids", "only exact parity references")
    return b"Crimson/reference\x03" + canonical({"run": run, "arm": arm, "profile": spec})


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()


def equivalent(a, b):
    return parity(a, b) and all(
        name in a.meta and a.meta[name] == b.meta.get(name)
        for name in ("adapter_sha256", "rounds", "eog", "reused", "verify")
    )


class References:
    """One serialized writer under the GPU lock. Index entries point to original proofs only."""

    def __init__(self, root, run, enabled):
        self.root = private(root)
        self.index = private(self.root / "refs")
        self.run = run
        self.enabled = enabled
        self.pending = []
        self.shared = set()

    def path(self, name):
        p = self.root / name
        require(not p.is_symlink() and p.resolve().is_relative_to(self.root), "untrusted proof path")
        return p

    def relative(self, p):
        return str(Path(p).resolve().relative_to(self.root))

    def committed(self, receipt):
        require(
            receipt.name == "result.json"
            and receipt.parent.parent == self.root / "cases"
            and not (receipt.parent / "invalid.json").exists()
            and not (receipt.parent / "failure.json").exists(),
            "invalidated receipt",
        )
        record = read(receipt)
        if (self.root / "session.json").exists():
            # A crash can leave an index without the final journal commit.
            found = [
                v
                for v in stream(self.root / "results.jsonl")
                if (v["id"], v["attempt"]) == (record["id"], record["attempt"])
            ]
            require(
                found == [record] and self.path(record["path"]) == receipt.parent, "not uniquely committed"
            )
        return record

    def original(self, path, raw, case, arm):
        require(not path.is_symlink() and path.is_file(), "invalid source index")
        src = read(path)
        require(
            src["run"] == self.run
            and src["version"] == VERSION
            and src["arm"] == arm
            and src["case"] != case
            and src["reason"] == "first_original"
            and src["action"] == "EXECUTED"
            and src["source"] == src["case"],
            "foreign or indirect source",
        )
        claim = self.path(src["claim"])
        require(claim.read_bytes() == raw and src["key"] == fingerprint(raw), "different canonical input")
        terminal = self.path(src["receipt"])
        r = self.committed(terminal)
        require(
            r["disk_hit"] is True
            and r["status"] == "PASS"
            and r["id"] == src["case"]
            and r["run"] == self.run
            and r["stable"] is True
            and r["arms"][arm] == src,
            "missing or conflicting source",
        )
        file = self.path(src["path"])
        require(digest(file) == src["sha256"] and claim.parent == terminal.parent, "reference proof changed")
        return src, Probe.load(file)

    def dispute(self, case, reason):
        """A disagreement with a shared proof makes every dependent result suspect."""
        for group in sorted(self.shared):
            self.invalidate(group, case, reason)
        self.pending.clear()

    def invalidate(self, group, case, reason):
        mark = self.index / (group + ".blocked")
        if not mark.exists():
            write(mark, {"group": group, "case": case, "reason": reason})
        # Never silently retain passes depending on a now-disputed source.
        for r in self.root.glob("cases/*/result.json"):
            try:
                v = read(r)
                require(isinstance(v, dict) and isinstance(v.get("arms", {}), dict), "invalid receipt")
            except (OSError, ValueError):
                write(
                    r.parent / "invalid.json", {"group": group, "reason": "unreadable receipt"}, replace=True
                )
                continue
            if any(not isinstance(a, dict) or a.get("key") == group for a in v.get("arms", {}).values()):
                append(self.root / "replay-needed.jsonl", {"id": v["id"], "group": group, "reason": reason})
                write(r.parent / "invalid.json", {"group": group, "reason": reason}, replace=True)

    def confirm(self, checked, src, probe, raw, case, arm, group):
        require(not checked.is_symlink() and checked.is_file(), "invalid control index")
        proof = read(checked)
        require(proof["source_sha"] == src["sha256"], "wrong proof")
        record = self.path(proof["receipt"])
        rec = self.committed(record)
        ctrl = rec["arms"][arm]
        require(
            rec["status"] == "PASS"
            and rec["disk_hit"]
            and rec["stable"]
            and rec["run"] == self.run
            and rec["id"] == proof["case"] != src["case"]
            and case != rec["id"]
            and ctrl["action"] == "EXECUTED"
            and ctrl["key"] == group
            and ctrl["case"] == ctrl["source"] == rec["id"]
            and ctrl["arm"] == arm
            and ctrl["version"] == VERSION
            and ctrl["run"] == self.run
            and self.path(ctrl["claim"]).read_bytes() == raw
            and ctrl["reason"] == "first_control",
            "invalid control",
        )
        path = self.path(ctrl["path"])
        require(
            ctrl["sha256"] == digest(path) and equivalent(Probe.load(path), probe), "changed control proof"
        )
        return probe, {
            "case": case,
            "version": VERSION,
            "arm": arm,
            "key": group,
            "run": self.run,
            "action": "REFERENCE_REUSED",
            "source": src["case"],
            "path": src["path"],
            "sha256": src["sha256"],
            "reason": "verified_original",
            "receipt": src["receipt"],
        }

    def measure(self, case, folder, arm, spec, execute):
        """Callback always executes RAM, timing, fault, capacity and Disk arms."""
        raw = None
        reason = "disabled"
        if self.enabled and arm in ("live", "cold"):
            try:
                raw = proof_key(self.run, arm, spec)
            except (TypeError, KeyError, ValueError, OverflowError, struct.error):
                reason = "unverifiable"
        group = fingerprint(raw) if raw else None
        src = None
        check = False
        if raw:
            idx = self.index / (group + ".json")
            checked = self.index / (group + ".checked")
            if (self.index / (group + ".blocked")).exists():
                reason = "locked"
            elif idx.exists():
                try:
                    src, probe = self.original(idx, raw, case, arm)
                    require(probe.prompt == spec["input"]["rendered"], "mismatched source input")
                    if checked.exists() or checked.is_symlink():
                        result = self.confirm(checked, src, probe, raw, case, arm, group)
                        self.shared.add(group)
                        return result
                    check = True
                    reason = "first_control"
                except (OSError, ValueError, TypeError, KeyError, struct.error):
                    reason = "invalid_source"
                    self.invalidate(group, case, reason)
            else:
                reason = "first_original"
        measured = execute()
        if raw:
            require(measured.prompt == spec["input"]["rendered"], "actual render drift")
            publish(folder / (arm + ".key"), raw)
        entry = {
            "case": case,
            "arm": arm,
            "key": group,
            "source": case,
            "version": VERSION,
            "run": self.run,
            "action": "EXECUTED",
            "reason": reason,
            "path": self.relative(measured.path),
            "claim": self.relative(folder / (arm + ".key")) if raw else None,
            "receipt": self.relative(folder / "result.json"),
            "sha256": digest(measured.path),
        }
        if check:
            if not equivalent(measured, probe):
                self.invalidate(group, case, "control_divergence")
                entry["reason"] = "control_divergence"
            else:
                self.pending.append(
                    (checked, {"source_sha": src["sha256"], "case": case, "receipt": entry["receipt"]})
                )
        elif raw and reason == "first_original":
            self.pending.append((idx, entry))
        return measured, entry

    def commit(self, result, folder):
        """Publications require a complete local lifecycle and stable reload profile."""
        require(
            result["id"]
            and result["run"] == self.run
            and result["status"] == "PASS"
            and result["disk_hit"]
            and result["stable"],
            "no partial reference publication",
        )
        write(folder / "result.json", result)
        if any(a.get("reason") == "control_divergence" for a in result["arms"].values()):
            write(folder / "invalid.json", {"reason": "independent rerun required"})
            append(self.root / "replay-needed.jsonl", {"id": result["id"], "reason": "control_divergence"})
            self.pending.clear()
            return
        for path, row in self.pending:
            if not path.exists():
                write(path, row)
        self.pending.clear()
