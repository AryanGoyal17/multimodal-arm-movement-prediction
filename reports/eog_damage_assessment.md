# EOG archive damage assessment

Run 2026-12-14T23:25:50 (112.5 min), tools/assess_eog_damage.py, read-only on the archive.

## Archive

- data\archive\EOG_ConvertedData.tar.gz: 15053448074 bytes, read 15053448074; MD5 e9f39854a968dbb96723c731fc4ff3ee (published 5bfeec2eac0ecb66c342318a11d62f11); SHA-256 a9177a87dcd57bd13e5c959adb751645e87b7ce2752b8b1fb1ee1327f50d7b31.
- gzip: 1 member(s); CRC32 stored 0x8155fba5 vs computed 0x138b71c0 (MISMATCH); ISIZE OK; structural errors: none.
- File members: 450; SHA-256 differing from the E0 inventory: none.

## Every MAT element of every member

- Elements checked: 3600 (full zlib decompression with Adler-32, exact stream end, inner miMATRIX length); failed: 2.
- Members with a failing element: ['EOG_ConvertedData/EOG_session1_sub3_reaching_MI.mat', 'EOG_ConvertedData/EOG_session2_sub3_reaching_MI.mat'].

- EOG_ConvertedData/EOG_session1_sub3_reaching_MI.mat: element 0 mrk OK; element 1 mnt OK; element 2 nfo OK; element 3 ? FAIL: zlib error: Error -3 while decompressing data: invalid literal/lengths set; element 4 ch2 OK; element 5 ch3 OK; element 6 ch4 OK; element 7 dat OK
- EOG_ConvertedData/EOG_session2_sub3_reaching_MI.mat: element 0 mrk OK; element 1 mnt OK; element 2 nfo OK; element 3 ch1 OK; element 4 ch2 OK; element 5 ? FAIL: zlib error: Error -3 while decompressing data: invalid distance code; element 6 ch4 OK; element 7 dat OK

Per-element table: inventory/eog_element_check.csv.

## Damaged variables

### sub03_ses2_reaching_MI (EOG_ConvertedData/EOG_session2_sub3_reaching_MI.mat), element 5 = ch3 (vEOG_U)

- Variable: class 10 (int16), dims [8427900, 1], data 16855800 bytes; expected decompressed size 16855856 bytes; compressed 14394575 bytes.
- zlib: 'Error -3 while decompressing data: invalid distance code' at compressed byte 1044972 of 14394575 (7.26 %); 3581594 bytes decompressed before the error.
- Samples zlib decompresses before the error (upper bound, not a valid count): 1790769 of 8427900 (21.25 %).
- Deflate block map (independent pure-Python inflater; its output equals zlib's prefix: True over 3581594 bytes; its error: 'invalid distance code'): 2 blocks started, block types [1, 2], median block output 3581481 bytes. The error occurs in block 1 (type 1), which starts at output byte 3581481.
- Upper bound, not a valid count (see Localization): samples from blocks that decoded without a structural error up to the error block: 1790712 of 8427900 (21.25 %; cut at 716.285 s of 3371.2 s). Samples between that block start and the error: 57.
- Plausibility (descriptive): 99.99th percentile of |first difference| before the block 0.0; max in the last 1 s before the block 50519; max between block start and error 63670; max |sample| before the block 31749, between block start and error 32558.
- Trials of this recording: 300; window [cue - 2 s, cue + 8 s) reaching the missing part: 237 (first: trial 64 in cue order); cue inside the missing part: 236 (counts for the upper bound above).

#### Localization, valid prefix, recoverable tail

- First implausible sample of the zlib prefix: 34 (rule: constant run >= 2500 samples).
  Produced by the deflate symbol at bits 1529-1537 (deflate byte 191), output bytes 124-124.
- Zero run in the compressed data: 1044480 bytes (= 255 x 4096) from deflate byte 193 = .mat file offset 28856320 (offset mod 4096 = 0). In the .gz these zeros are compressed (deflate symbols) (1677 .gz bytes from .gz offset 581810058): they were already in the .mat file when the archive was compressed.
- First damaged byte (start of the zero run): deflate byte 193 (tar offset 581731840).
- **Valid prefix: 34 samples** (0-33; 0.014 s): every byte of them comes from deflate symbols that end before the first damaged byte (125 output bytes incl. the 56-byte variable header). zlib decodes further, but that output comes from damaged bytes. This is the count the converter stores (documented exception).
- Resync scan from deflate byte 1044673: first cluster of block-boundary candidates (bits) [8396425, 8396426, 8396427, 8396428, 8396429, 8396464]; full decodes: 8396425: 3814 blocks, exact end, 15618864 bytes, 0 unknown; 8396426: 3814 blocks, exact end, 15618864 bytes, 0 unknown; 8396427: 3814 blocks, exact end, 15618864 bytes, 0 unknown; 8396428: 3814 blocks, exact end, 15618864 bytes, 0 unknown; 8396429: 3814 blocks, exact end, 15618864 bytes, 0 unknown; 8396464: 3813 blocks, exact end, 15618864 bytes, 0 unknown (5886.4 s).
- Common suffix of the exact candidates: 15618864 bytes (agree: True), placed by the known total length at variable byte 1236992: samples 618468-8427899 (7809432 samples, 3123.8 s; known 7809432); max |first difference| 892; implausible by the fixed rules: none. Resync at deflate byte 1049553.
- **Recoverable after the damage: yes.** With the recovered tail, missing would be samples 34-618467 (618434 samples, 247.37 s) instead of 34-8427899 (8427866 samples). Not stored (decision 2026-12-15, see Conclusions).
- Trials whose [cue - 2 s, cue + 8 s) window touches missing samples: 300 with the valid prefix only; 21 if the recovered tail were added.

### sub03_ses1_reaching_MI (EOG_ConvertedData/EOG_session1_sub3_reaching_MI.mat), element 3 = ch1 (hEOG_L)

- Variable: class 10 (int16), dims [10022500, 1], data 20045000 bytes; expected decompressed size 20045056 bytes; compressed 15171715 bytes.
- zlib: 'Error -3 while decompressing data: invalid literal/lengths set' at compressed byte 14029711 of 15171715 (92.47 %); 18554939 bytes decompressed before the error.
- Samples zlib decompresses before the error (upper bound, not a valid count): 9277441 of 10022500 (92.57 %).
- Deflate block map (independent pure-Python inflater; its output equals zlib's prefix: True over 18554939 bytes; its error: 'invalid literal/lengths set'): 4531 blocks started, block types [0, 2], median block output 4096 bytes. The error occurs in block 4530 (type 2), which starts at output byte 18554939.
- Upper bound, not a valid count (see Localization): samples from blocks that decoded without a structural error up to the error block: 9277441 of 10022500 (92.57 %; cut at 3710.976 s of 4009.0 s). Samples between that block start and the error: 0.
- Plausibility (descriptive): 99.99th percentile of |first difference| before the block 205.0; max in the last 1 s before the block 61952; max between block start and error None; max |sample| before the block 32767, between block start and error None.
- Trials of this recording: 300; window [cue - 2 s, cue + 8 s) reaching the missing part: 27 (first: trial 274 in cue order); cue inside the missing part: 27 (counts for the upper bound above).

#### Localization, valid prefix, recoverable tail

- First implausible sample of the zlib prefix: 9276808 (rule: jump > 8192).
  Produced by the deflate symbol at bits 112229573-112229581 (deflate byte 14028696), output bytes 18553672-18553672.
- In the .gz: the first byte of that symbol is .gz offset 15005749248, 0 bytes after the 4 KiB page start 15005749248 (mod 4096 = 0), inside stored (1:1) gzip data: damage to the .gz file after it was made; the gzip CRC mismatch is consistent with it (the only damage found that postdates the archive).
- First damaged byte (start of the 4 KiB .gz page holding the first byte of the symbol that produced the first implausible sample): deflate byte 14028696 (tar offset 15004874944).
- **Valid prefix: 9276807 samples** (0-9276806; 3710.723 s): every byte of them comes from deflate symbols that end before the first damaged byte (18553671 output bytes incl. the 56-byte variable header). zlib decodes further, but that output comes from damaged bytes. This is the count the converter stores (documented exception).
- Resync scan from deflate byte 14028696: first cluster of block-boundary candidates (bits) [112284729, 112284745, 112284766, 112284767, 112284768, 112284769, 112284770, 112284771, 112284772, 112284773, 112284808]; full decodes: 112284729: 363 blocks, exact end, 1481988 bytes, 0 unknown; 112284745: 363 blocks, exact end, 1481986 bytes, 0 unknown; 112284766: 362 blocks, exact end, 1481984 bytes, 0 unknown; 112284767: 362 blocks, exact end, 1481984 bytes, 0 unknown; 112284768: 362 blocks, exact end, 1481984 bytes, 0 unknown; 112284769: 362 blocks, exact end, 1481984 bytes, 0 unknown; 112284770: 362 blocks, exact end, 1481984 bytes, 0 unknown; 112284771: 362 blocks, exact end, 1481984 bytes, 0 unknown; 112284772: 362 blocks, exact end, 1481984 bytes, 0 unknown; 112284773: 362 blocks, exact end, 1481984 bytes, 0 unknown; 112284808: 361 blocks, exact end, 1481984 bytes, 0 unknown (38.9 s).
- Common suffix of the exact candidates: 1481984 bytes (agree: True), placed by the known total length at variable byte 18563072: samples 9281508-10022499 (740992 samples, 296.4 s; known 740992); max |first difference| 229; implausible by the fixed rules: none. Resync at deflate byte 14035595.
- **Recoverable after the damage: yes.** With the recovered tail, missing would be samples 9276807-9281507 (4701 samples, 1.88 s) instead of 9276807-10022499 (745693 samples). Not stored (decision 2026-12-15, see Conclusions).
- Trials whose [cue - 2 s, cue + 8 s) window touches missing samples: 27 with the valid prefix only; 1 if the recovered tail were added.

## Conclusions

- sub03_ses2_reaching_MI vEOG_U (ch3): zero bytes already in the .mat file when the archive was made (not a download or storage error of the .gz); valid prefix 34 of 8427900 samples; recoverable tail: samples 618468-8427899.
- sub03_ses1_reaching_MI hEOG_L (ch1): a damaged 4 KiB page of the .gz file, inside stored gzip data (consistent with the gzip CRC mismatch); valid prefix 9276807 of 10022500 samples; recoverable tail: samples 9281508-10022499.
- Every other variable of these two files and every variable of the other 448 files decompresses with a valid Adler-32 (section 'Every MAT element').
- **Recovered tails: deliberately not stored (user decision 2026-12-15).** Both tails can be recovered by restart decoding (sub03_ses1_reaching_MI hEOG_L samples 9281508-10022499, 740992 samples; sub03_ses2_reaching_MI vEOG_U samples 618468-8427899, 7809432 samples), but the cache stores only checksum-verified data, so both channels keep only their verified prefixes and the rest stays marked missing. Why: no checksum covers the tails (each variable's zlib Adler-32 also covers the lost bytes), so the recovered part can be checked only structurally (block-by-block decode to the exact stream end, agreement of all restart candidates, placement by the known length, plausibility), not bit for bit; a back-reference that copied wrong bytes would not be caught by the plausibility rules. (The restart decode tracked back-references into the lost region and found none in either tail.) To be revisited with RawData (decision after 2026-12-21), which would allow both channels to be restored from the original recordings.

