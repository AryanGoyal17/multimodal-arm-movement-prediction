# int16 peak scan of the EMG/EOG caches (2026-12-21)

- Data: `reports/int16_peak_scan.csv`, one row per recording and channel (450 EMG x 7 + 450 EOG x 4): number of stored samples equal to -32768 and to +32767 outside the masked regions (`tools/test_load_data.py --scan`, mask from `tools/load_data.py`).
- Totals: EMG -32768 0, +32767 3,246 (443/450 recordings); EOG -32768 0, +32767 1,600 (439/450 recordings).
- **+32767 marks the channel's peak, not amplifier saturation.** The authors' converter stores every channel scaled so that its peak is exactly +/-32767: `Data_Convert.m` saves with `eegfile_saveMatlab(..., 'format','int16', 'resolution', NaN)`, and a NaN resolution makes the BBCI toolbox use `1.000001*max|x|/32767` per channel (`reports/gigadb_docs_summary.md`, section 4.1). A channel whose peak is negative has no +32767 sample (it has -32767), which is why counts are mostly 0-2 per channel. Counts above 1 are ties at the peak; they could be real clipping, but this scaling cannot tell.
- Our caches store these int16 values unchanged, so the same holds in `data/cache/{emg,eog}_2500hz`.
- Saturation can only be checked on RawData (the amplifier's own int16 values). The one raw recording available (`Scripts.tar.gz`, `SampleData_ERSP`, sub04 ses1 twist_MI) has no sample at +32767 or -32768 on any of its 71 channels.
