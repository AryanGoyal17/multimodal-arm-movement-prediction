# DRAFT (not sent): damaged file in GigaDB dataset 100788 (EOG_ConvertedData.tar.gz)

To: GigaDB curators (contact address: take it from gigadb.org; not verified here), dataset DOI 10.5524/100788
Subject: EOG_ConvertedData.tar.gz in dataset 100788 does not match its published MD5 and contains two damaged variables

Dear GigaDB team,

The file EOG_ConvertedData.tar.gz in dataset 100788 (Supporting data for "Multimodal signal dataset for 11 intuitive
movement tasks from single upper extremity during multiple recording sessions", Lee et al. 2020, GigaScience
Database) appears to be damaged at the source.

- **File:** ./EOG_ConvertedData.tar.gz, 15,053,448,074 bytes (the size matches your listing).
- **Published MD5** (100788.md5): 5bfeec2eac0ecb66c342318a11d62f11.
- **MD5 of the file actually served:** e9f39854a968dbb96723c731fc4ff3ee.
  - We downloaded it twice, independently, on 2026-12-14; both downloads have this MD5.
  - SHA-256 of the served file: a9177a87dcd57bd13e5c959adb751645e87b7ce2752b8b1fb1ee1327f50d7b31.
- **gzip integrity:** the single gzip member decompresses without a structural error and its length (ISIZE) is
  correct, but the CRC-32 in the gzip trailer (0x8155fba5) does not match the CRC-32 of the decompressed data
  (0x138b71c0).
- **Damaged members:** 448 of the 450 .mat members are intact (every compressed variable decompresses with a valid
  zlib checksum). Two members contain one damaged variable each; all their other variables are intact.
  1. **EOG_ConvertedData/EOG_session1_sub3_reaching_MI.mat, variable ch1 (hEOG_L):** zlib fails with "invalid
     literal/lengths set".
     - The damage starts exactly at a 4 KiB boundary of the .gz file: offset 15,005,749,248 = 3,663,513 × 4096.
       This is inside stored (uncompressed) gzip data and corresponds to offset 14,032,576 of the .mat file.
     - Valid compressed data resumes at most 6,899 bytes later (.gz offset 15,005,756,147).
     - The .mat file is consistent up to the damage, so this looks like damage to the stored .gz after it was
       created, and it would explain the CRC mismatch. An intact copy of the archive should fix it.
  2. **EOG_ConvertedData/EOG_session2_sub3_reaching_MI.mat, variable ch3 (vEOG_U):** zlib fails with "invalid
     distance code".
     - The variable's compressed data contains 1,044,480 zero bytes (exactly 255 × 4 KiB), at .mat file offsets
       28,856,320 (= 7045 × 4096) to 29,900,799.
     - In the .gz, these zeros are encoded as compressed data (1,677 bytes from .gz offset 581,810,058). So they were
       already in the .mat file when the archive was created.
     - An intact copy of the archive (MD5 5bfeec2e…) would therefore most likely still contain them. Only the
       authors' original file could restore this part: about 247 s of vEOG_U (samples 34–618,467 at 2500 Hz)
       near the start of that recording.

The other files we use from this dataset match their published MD5s: EMG_ConvertedData.tar.gz,
EEG_ConvertedData.tar.gz, Readme.txt, Tabular_data/Table1.csv, Scripts.tar.gz and Revision_code.tar.gz.

Could you:
1. check the stored EOG_ConvertedData.tar.gz against your original and, if possible, replace it with an intact copy
   (MD5 5bfeec2eac0ecb66c342318a11d62f11); and
2. ask the authors whether an intact EOG_session2_sub3_reaching_MI.mat exists (variable ch3)?

We can provide the exact offsets and our check scripts if useful.

Kind regards,
[name, affiliation]
