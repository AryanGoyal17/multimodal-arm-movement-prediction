# Full-run commands (EEG 250 Hz cache)

Run these in your own **Windows PowerShell 5.1** window, one after the other (not in parallel: both
stream the same archive and share `data\tmp`). Each script writes its own UTF-8 log
(`logs\convert_<timestamp>.log`, `logs\verify_<timestamp>.log`). The `Tee-Object` copy also captures
Python tracebacks (stderr) and shows progress live.

Before starting: plug in the laptop and disable sleep for the duration (for example
`powercfg /change standby-timeout-ac 0`; restore your usual value afterwards). Close memory-heavy apps.
Free space on D: before the run is about 41.6 GB.

## 1. Convert (Phase 1)

```powershell
cd D:\Projects\multimodal-arm-movement-prediction
$ts = Get-Date -Format yyyyMMdd_HHmmss
.\.venv\Scripts\python.exe -I -u tools\convert_eeg.py --workers 3 2>&1 | Tee-Object -FilePath "logs\convert_console_$ts.txt"
"convert exit code: $LASTEXITCODE"
```

- **Estimated time: about 3.5 h** (range 3-4.5 h). That is ~965,000 s of EEG at about 0.04 s of CPU per EEG-second per
  worker with 3 workers, measured on the 3-recording test. Reading the archive alone takes ~22 min.
- The 3 recordings converted in the test are skipped: their member bytes are hashed again and compared.
- Expected disk use: about 29 GB of cache plus 3.46 GB of `reference_raw`, so roughly **9-10 GB free on D:
  at the end**. Up to ~4.8 GB of temporary members are on disk at any time (cleaned automatically).
- Exit codes: `0` all 450 OK. `1` some FAILED (listed at the end of the log, with reasons in
  `data\cache\eeg_250hz\index.csv`). `3` stopped cleanly because D: dropped below 5 GB free (free space, then
  re-run the same command; it resumes). `130` interrupted (re-run to resume).
- Check after the run: the last lines of the log show `index: {'OK': 450, 'FAILED': 0, 'PENDING': 0}`.

## 2. Verify (Phase 2), only after convert exits with code 0

```powershell
cd D:\Projects\multimodal-arm-movement-prediction
$ts = Get-Date -Format yyyyMMdd_HHmmss
.\.venv\Scripts\python.exe -I -u tools\verify_eeg_cache.py --workers 3 2>&1 | Tee-Object -FilePath "logs\verify_console_$ts.txt"
"verify exit code: $LASTEXITCODE"
```

- **Estimated time: about 2.5 h** (range 2-3.5 h). That is about 0.028 s per EEG-second per worker with 3 workers, measured.
- The final line is `VERIFY PASSED 450/450` (exit 0) or `VERIFY FAILED n/450 <ids>` (exit 1).
  Details: `reports\verify_eeg_cache_summary.md`, `reports\verify_eeg_cache.csv`,
  `reports\verify_eeg_cache_channels.csv`. These overwrite the outputs of the 3-recording test.
- Do not delete the archive unless the final line is exactly `VERIFY PASSED 450/450`.

## 3. Marker audit (Phase 3), after both finish

Tell me, and I'll run it:

```powershell
.\.venv\Scripts\python.exe -I -u tools\audit_markers.py
```

It reads the cache only (a few minutes) and overwrites the 3-recording smoke-test outputs in `reports\marker_*`.

# Full-run commands (EMG/EOG lossless 2500 Hz caches)

Run in your own Windows PowerShell 5.1 window, one command at a time (convert, then verify; not in parallel).
Each script also writes its own log in `logs\` (`convert_{emg,eog}_<ts>.log`, `verify_{emg,eog}_<ts>.log`).
EOG: the archive GigaDB serves fails its published MD5 and gzip CRC; it is accepted only under the documented
exception EOG-GIGADB-SERVED-2026-12-14 (exact served MD5 and CRC pair, exactly two damaged variables; see
`reports/eog_damage_assessment.md`). Both scripts log `ARCHIVE ACCEPTED UNDER THE DOCUMENTED EXCEPTION` and exit 0 then.

## E1 convert (EMG)

```powershell
cd D:\Projects\multimodal-arm-movement-prediction
$ts = Get-Date -Format yyyyMMdd_HHmmss
.\.venv\Scripts\python.exe -I -u tools\convert_lossless.py --modality emg --workers 4 2>&1 | Tee-Object -FilePath "logs\convert_emg_console_$ts.txt"
"convert exit code: $LASTEXITCODE"
```

- Estimated time about 15 min (range 12-25): ~1 s CPU per million samples per recording, 2.36e9 samples, streaming ~10 min.
- Disk: ~33 GB of cache (EOG later ~19 GB). The run stops cleanly (exit 3) if D: drops below 10 GB free.
- The 3 recordings converted in the test are skipped (their member bytes are hashed again and compared).
- Exit codes: 0 = 450 OK, archive MD5 matches GigaDB and gzip CRC OK; 1 = FAILED rows or archive problem
  (see the end of the log and `data\cache\emg_2500hz\index.csv`); 3 = free space; 130 = interrupted (re-run resumes).

## E2 verify (EMG), only after convert exits with 0

```powershell
cd D:\Projects\multimodal-arm-movement-prediction
$ts = Get-Date -Format yyyyMMdd_HHmmss
.\.venv\Scripts\python.exe -I -u tools\verify_lossless.py --modality emg --workers 4 2>&1 | Tee-Object -FilePath "logs\verify_emg_console_$ts.txt"
"verify exit code: $LASTEXITCODE"
```

- Estimated time about 15 min (range 12-25). Last line `EMG VERIFY PASSED 450/450` (exit 0) or `EMG VERIFY FAILED n/450 ...`.
- Outputs: `reports\verify_emg_cache.csv`, `reports\verify_emg_cache_summary.md` (overwrite the 3-recording test).

For EOG, the same two commands with `--modality eog` (and `eog` in the log file names).
