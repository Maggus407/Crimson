# Mehrere Radeon-Karten für Qwen4

[Variable Kartenzahl, automatische Schnitte und Offline-Speicherprüfung](2026-12-21-c110-03.md)

Die folgenden Beispiele zeigen den Spezialfall mit zwei Karten.

Der Versuch in `crates/engine/examples/multi.rs` unterstützt mehrere physische
Vulkan-Geräte. Jeder Worker besitzt seine eigenen Gewichte, Queues, KV-Caches,
GDN-Zustände und Command-Buffer. Die Geräte müssen über verschiedene,
eindeutige UUIDs erreichbar sein. Das Beispiel ist vom Server getrennt und
öffnet keinen Port. Zurück zum Standard geht es über den normalen Server
ohne das Beispiel. Keine Einstellung im Benutzerprofil ändert sich.

## Lokal prüfen

Im separaten Worktree mit eigenem Build-Verzeichnis ausführen. Die folgenden
drei Befehle brauchen weder GPU noch Netzwerk. Die Abhängigkeiten müssen im
Cargo-Cache liegen.

```bash
export CARGO_TARGET_DIR="$PWD/target/mg-dev" CARGO_BUILD_JOBS=4
python3 -B tools/multi-gpu/run.py selftest --offline
cargo build --offline --locked --release -p engine --example multi --features multi-gpu
```

Der Selbsttest kombiniert eine CPU-Simulation für 1, 2 und 4 Slots mit dem
tatsächlichen Rust-Coordinator und simulierten Workern. Er prüft Abbruch,
fehlende und alte Antworten, fehlgeschlagenen Restore und verzögerte Leser.
Die Messungen stehen im [Versuchsbericht](2026-12-20-c110-01.md).
Die [Statusliste](status.md) nennt die offenen Tests.

## Auf einem freigegebenen Gerät

Vorher die lokalen GPU-Regeln anwenden und die tatsächlichen Geräte, das
Speicherbudget und beide Modellteile prüfen. Die Variablen `UUID_A` und
`UUID_B` sind die beiden deviceUUID-Werte von Vulkan. `AMD_ENGINE_MODEL`
verweist auf den ersten GGUF-Shard. Kein zusätzliches AMD_ENGINE_DEVICE
setzen. Nur RADV, F16-Prefill, Q8-KV ohne Tiering und greedy Spec 0.
Die Cursorpositionen sind global. Die letzte Eingabe wird als Decode-Schritt
ausgeführt. Die Ausgabe enthält das zuletzt gezogene Token, das noch
nicht im KV-Cache steht.

```bash
export PF_F16=1 PF_MAX_TOK=1024 RAYON_NUM_THREADS=6
bin="$CARGO_TARGET_DIR/release/examples/multi"
MG_PROBE=1 MG_CAPS_MIB=20480,16384 "$bin" pipeline "$UUID_A,$UUID_B" 20 131072
printf '%s\n' '{"text":"Was ist 4 + 7?","max_tokens":128}' |
  "$bin" pipeline "$UUID_A,$UUID_B" 20 131072
```

- `single UUID 40 CTX` führt alle Schichten auf einer Karte aus.
- `serial A,B K CTX` wartet nach jedem Block auf beide Karten.
- `pipeline A,B K CTX` erlaubt A, während B den vorigen Block liest und
  verarbeitet, den nächsten Block zu berechnen. K liegt zwischen 2 und 39.
  CTX ist ein Vielfaches von 1024 zwischen 4096 und 131072 oder genau 262144.
- `link A,B 20 131072` misst den synchronen Kopierweg in beide Richtungen.
  Die letzten zwei Argumente sind hier Platzhalter. Kein Modell wird geladen.
- `MG_PROBE=1` prüft die Aufnahme auf allen Karten vor dem Upload.
  `MG_CAPS_MIB` setzt je Rank eine positive Obergrenze.
  `MG_AUDIT=1` aktiviert extra Readbacks, `MG_DELAY_MS` verzögert nur im
  Diagnosemodus alle nachfolgenden Leser. Variablen zum Abschalten entfernen.
- JSONL akzeptiert pro Zeile `text` oder echte Token-IDs in `ids`.
  `warm:true` hängt IDs an den vorigen Verlauf inklusive letztem Ausgabetoken.
  `park:true` sichert den Zustand nach der Antwort in einem freien RAM-Slot.
  `resume:true` zusammen mit `warm:true` holt den Slot in derselben Gruppe
  zurück. `cancel_ms` wirkt an Paketgrenzen. Kein Streaming oder Tool-Aufruf.
  Bei abgebrochener Anfrage werden keine teilweise erzeugten IDs ausgegeben.
  Einen Workerfehler überlebt die Gruppe nicht. Der äußere Watchdog des
  Labor-Runners begrenzt auch das Warten auf Treiberaufrufe.

## Übergabe und Speicher

Das Paket enthält je realer Zeile 8192 FP32-Werte des HC-Residuums, 2048
FP32-Werte des ausstehenden FFN-Ergebnisses und 4 FP32-Koeffizienten.
Der nächste Mixer auf B führt das Combine einmal aus. PLE bleibt auf A.
Padding wird auf B neu erzeugt. Alle Zeiger bleiben lokal. Nach der
Compute- und Transferbarriere kopiert A in einen kohärenten Hostpuffer.
Hostbarriere und Fence liegen vor dem Lesen. Ein Rust-Vektor wandert mit
Generation, Position und Länge zu B und kehrt erst nach dessen Abschluss in
den Pool zurück. Pro Stufe steht ein Vektor bereit. Der Decoder publiziert nur den
gemeinsam bestätigten Präfix. Ein Fehler bei Restore sperrt alle Worker.

Die nicht geteilten Deskriptoren für PLE, Embedding und Head bleiben auf
allen Karten. Im Pipeline-Modus werden nur die jeweiligen Blockgewichte geladen. Die Prüfung
belastet jede Karte konservativ mit einem ganzen Decoder, den eigenen
Gewichten und einer Reserve. Host-Staging, ein Parkslot und PLE gehen vorab
in das gemeinsame RAM-Budget ein. Der konservative Ansatz kann einen sonst
passenden Split ablehnen. Es gibt keinen automatischen Wechsel des Geräts,
keine Peer-Memory-Annahme und keine Änderung expliziter Schnitte.

## Messungen reproduzieren

`tools/multi-gpu/run.py prepare --offline --binary BIN --reference SERVER --out DIR`
erzeugt ein neues lokales Kit. Keine Gewichte oder Anmeldedaten enthalten.
Der mitgelieferte `guard.py` ist absichtlich auf die zwei geprüften
R9700-Busse und Modellgrößen eingeschränkt. Er erwartet ein privates
Kit-Verzeichnis, daneben ein leeres Verzeichnis `logs` und ein gemeinsames
Zeitlimit in `deadline` als Unix-Sekunden. Ohne Datei initialisiert er es
einmalig auf zwei Stunden. Keine automatische Reservierung oder Verlängerung.
`reference` startet ausschließlich den unveränderten Server auf Loopback.
Vor jedem Lauf die SHA256SUMS prüfen und eine frische Run-ID wählen.

```bash
sha256sum --quiet -c SHA256SUMS
python3 -IB guard.py test-a verify.jsonl single b 40 1024 131072 1
python3 -IB guard.py test-b verify.jsonl pipeline ba 20 1024 131072 1
```

Die letzten vier Parameter sind Schnitt, Chunkgröße, Kontext und Audit-Flag.
Optional folgen Verzögerung in ms und Caps in MiB. `probe` prüft ohne
Gewichtsupload, `reject` erwartet einen Budgetfehler. `analyze.py` vergleicht
die angegebenen Log-Verzeichnisse. `paired.py` erwartet abwechselnd B/D und
D/B mit jeweils zwei Aufwärmanfragen. `validate.py` prüft den archivierten
Versuch mit seinen ursprünglichen IDs. Rohdaten enthalten rekonstruierbaren
Text und bleiben lokal.

## Experimenteller HTTP-Server

Ab 89cc68c aktiviert erst das Cargo-Feature die zusätzlichen Optionen.
Ohne Angabe einer Paralleleinstellung bleibt der bisherige Worker aktiv.
Die Messungen und die unterstützten Kombinationen stehen im
[Serverbericht](2026-12-20-c110-02.md).

```bash
cargo build --offline --locked --release -p server --bin crimson-server --features multi-gpu
export PF_MAX_TOK=1024 RAYON_NUM_THREADS=6
bin="${CARGO_TARGET_DIR:-target}/release/crimson-server"
opts=(--offline --host 127.0.0.1 --port 8090 --ctx 131072 --seqs 1
      --spec 0 --kv q8 --prefill f16 --no-suffix --park 0
      --devices "$UUID_A,$UUID_B" --parallel-mode handoff --layer-cut 20)
"$bin" "${opts[@]}" --print-plan
"$bin" "${opts[@]}" --preload
```

Auch die Planprüfung benötigt Zugriff auf die freigegebenen Geräte. Sie
prüft die Speicherbudgets vor dem Hochladen. Für getrennte Anfragen
`--parallel-mode replica` wählen und `--layer-cut 20` weglassen.
Jede Karte muss dann alleine den vollständigen Checkpoint tragen können.
Für die Verteilung der Gewichte `pipeline` mit einem Schnitt zwischen 2
und 39 verwenden. `layer` deaktiviert die Überlappung. Beim Modus
`handoff` trägt die erste Karte das komplette Modell, die zweite den
hinteren Teil. Er unterstützt bis zu 131072 Kontextplätze. Jeder Wechsel
des Modus erfordert einen Neustart. Die Auswahl ist manuell.

Die HTTP-Tests verwenden ausschließlich lokale Testtexte. Die
Token-Protokolle erlauben eine Rekonstruktion des Inhalts. Sie gehören
weder in das Repository noch an einen produktiven Server. Die
Prüfskripte für einen laufenden Versuch setzen dessen private Umgebung,
Gerätepaar, Testverzeichnis und Abschaltzeit voraus. Die Auswertung
funktioniert lokal ohne Geräte.

```bash
python3 -B -m unittest discover -s tools/multi-gpu -p 'test_http*.py'
logs="$PWD/target/mg-evidence/c110-20261220/server/logs"
python3 -B tools/multi-gpu/http_report.py "$logs/"httpf{a,h,d,s,r,c} \
    "$logs/"http{a,h,p}{1..5} "$logs/httpsoak" "$logs/httpctrl" "$logs/httpagents" \
    > "$logs/../replay-$(date -u +%s).json"
```

Für den Rückweg den experimentellen Prozess beenden und den bisherigen
Server mit den alten Optionen starten. Server und Standardprofil benötigen
keine Konfigurationsmigration. Ein laufender KV-Zustand bleibt pro Prozess
und Gerät lokal.
