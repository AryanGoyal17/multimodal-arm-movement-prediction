# EOG archive member inventory, integrity and grid check

- Generated: 2026-12-14T18:11:33
- Archive: `D:\Projects\multimodal-arm-movement-prediction\data\archive\EOG_ConvertedData.tar.gz` (15,053,448,074 bytes = 14.02 GiB)
- Integrity: {'archive_bytes': 15053448074, 'archive_sha256': 'a9177a87dcd57bd13e5c959adb751645e87b7ce2752b8b1fb1ee1327f50d7b31', 'archive_md5': 'e9f39854a968dbb96723c731fc4ff3ee', 'compressed_bytes_read': 15053448074, 'raw_eof_reached': True, 'gzip_members': [{'member': 0, 'start_offset': 0, 'end_offset': 15053448074, 'mtime': 1598029992, 'crc_stored': '0x8155fba5', 'crc_computed': '0x138b71c0', 'isize_stored': 2167672832, 'isize_computed_mod_2_32': 2167672832, 'uncompressed_bytes': 15052574720, 'crc_ok': False, 'isize_ok': True}], 'gzip_errors': [], 'bytes_after_last_gzip_member': 0, 'nonzero_bytes_after_last_gzip_member': 0, 'tar_error': '', 'decompressed_total': 15052574720, 'decompressed_bytes_read_by_tar': 15052574720, 'decompressed_tail_after_tar_eoa_bytes': 0, 'nonzero_bytes_in_tail': 0, 'stream_minutes': 14.56, 'gzip_ok': False, 'integrity_ok': False}
- Members: 451 total, 450 regular files, 1 non-file
- Uncompressed size of regular files: 15,052,214,977 bytes (14.02 GiB)
- Deep MAT check (all miCOMPRESSED elements inflated, Adler-32 verified, structure ends at EOF): 448/450 OK; failures: [('EOG_ConvertedData/EOG_session2_sub3_reaching_MI.mat', 'FAIL: element 5 at 28856117: zlib error Error -3 while decompressing data: invalid distance code'), ('EOG_ConvertedData/EOG_session1_sub3_reaching_MI.mat', 'FAIL: element 3 at 3870: zlib error Error -3 while decompressing data: invalid literal/lengths set')]
- Variable sets (count): {'mrk|mnt|nfo|ch1|ch2|ch3|ch4|dat': 448}
- Parsed recordings: 450 (unique 450); expected grid 450
- Typo-mapped: [('EOG_ConvertedData/EOG_session2_sub2_twist_reaMove.mat', "typo 'reaMove' mapped to realMove: same typo as the EEG member; only missing grid cell; mrk and nfo.T identical to EEG sub02_ses2_twist_realMove")]
- Missing recordings: 0 
- Recordings outside the grid: 0 
- Duplicate recordings: 0 
- Unparsed file members: 0 
- Non-file members: ['EOG_ConvertedData (dir)']
- Extracted for inspection: []

**INTEGRITY not re-measured; MAT CHECK FAILED; GRID COMPLETE: 450/450, no duplicates**
