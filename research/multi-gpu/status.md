# c110 · Qwen4 auf mehreren Karten

Stand 2026-12-21 UTC, Codex, separat vom Supervisor freigegebener Lauf c110. Basis 3f89e798e5f6dcb3ecc63314925f6df8e1c2b6df.
Versuchszweig feature/crimson-multi-gpu. Der normale Server bleibt unverändert.
Der R9700-Lauf ist beendet. Die globale Sperre bleibt bestehen.

Phase 2 ergänzt den experimentellen Server, getrennte Replikate und die
Übergabe des Zustands vor dem Decode. [Phase 1](2026-12-20-c110-01.md),
[Servermessungen](2026-12-20-c110-02.md) und [Kurzanleitung](README.md)
enthalten die Eingaben, Konfigurationen und Grenzen. Die Arbeitskopie
liegt unter `target/c110-20261220/tree` des Haupt-Repositories.
Der Parallelbetrieb braucht das Feature `multi-gpu` und explizite Einstellungen.

[Phase 3](2026-12-21-c110-03.md) verallgemeinert die Ausführung auf
mehrere Geräte. Der Stand ist CPU-geprüft. Die bisherigen Dual-Messungen
gelten für Phase 2. Die erneute Hardwareprüfung ist offen.

## Wiederaufnahme

Lokale Belege liegen unter `target/mg-evidence/c110-20261220` im Worktree.
Die Rohdaten bleiben privat. Pro Lauf enthält `logs/<ID>` Eingabe, Antwort,
Kommando, Kit-Prüfsummen, Telemetrie und die Ereignisspur. Auf dem Testgerät
sind neue IDs nötig. Nach einem Fehler alle Worker schließen, den Prozess
neu starten und den Prompt kalt wiederholen. Keine automatische Wiederholung
einer Ausgabe oder eines Tool-Aufrufs.

| ID | Stand | Beleg und nächste Prüfung |
| --- | --- | --- |
| MG00 | Basis gesichert | A in `a/SHA256SUMS`, keine Änderungen im Hauptbaum |
| MG01 | Qwen-Text | decode/build, prefill/run, step, weights/plan und budget. Experimenteller Server 89cc68c |
| MG02 | generischer Planer | N Worker, CPU-Referenz bis 39 Stufen. Hardwareprüfung offen |
| MG03 | explizite UUIDs | s1, p1, ce1, ps2. Kein Index als Geräteidentität |
| MG04 | getrennte Budgets | pe2 mit 20480/16384 MiB. KV konservativ wie bei kompletter Karte budgetiert |
| MG05 | Hostkopie | ps2 mit 220 ms Leser-Verzug. Keine Peer-Kopie |
| MG06 | Laufzeitspuren | ca2–cf2 und link, gleichzeitiger Gegenverkehr offen |
| MG07 | seriell | ce1 und cc2. HC, FFN und Injektion gemeinsam übertragen |
| MG08 | Pipeline | cd2–cf2, nun maximal ein laufendes Paket pro Stufe |
| MG09 | Warmstart und Abbruch | se2, pe2, park1–3. RAM-Restore getestet, persistenter Restore offen |
| MG10 | CPU-Referenz | oracle.py für dichte FFN und Head-Zuordnung, GPU-Operatoren offen |
| MG11 | CPU-Referenz | oracle.py für Slot-Reihenfolge und Eigentümer, GPU-Experten bleiben beim jeweiligen Layer |
| MG12 | offen | Spec 0 mit Tool- und Budgettest. MTP offen |
| MG13 | Replikate | N getrennte Worker, gemeinsame Queue. Kontextaufteilung offen |
| MG14 | Teiltests | se2/pe2, ss2/ps2, sv2/pv2. 30 Minuten Handoff bestanden. Qualitätssuiten offen |
| MG15 | gepaarte Messung | ca2–cf2, refa/refb, paired, confirm und 5 HTTP-Runden. Manuelle Auswahl |
| MG16 | explizites Beispiel | CLI, guard.py, fixtures.py, analyze.py. Kein Netzwerk im Decoder |
| MG17 | R9700 | experimentell, keine Aussage zur XTX |
| MG18 | nicht freigegeben | lokale und Dual-XTX-Abnahme ausstehend |
| MG19 | Teilbericht | Rückweg über das unveränderte Serverbinary |

## Offline wiederholen

```bash
export CARGO_TARGET_DIR="$PWD/target/mg-dev" E="$PWD/target/mg-evidence/c110-20261220"
python3 -B tools/multi-gpu/run.py selftest --offline
python3 -B tools/multi-gpu/validate.py "$E/logs" --out "$E/replay-$(date -u +%s).json"
python3 -B tools/multi-gpu/http_analysis.py "$E" > "$E/server/replay-$(date -u +%s).json"
```

Der nächste Schritt vor einer Freigabe ist die Prüfung auf XTX mit
eigener Freigabe und unverändertem Referenzserver. Die globale
HOLD-Sperre und der Supervisor blieben unverändert. Kein Push oder Merge.
